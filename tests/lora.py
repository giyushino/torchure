"""
LoRA unit, optimizer, distributed training, checkpoint resharding, and export tests.

run (CPU / gloo, no network):
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 uv run --no-sync tests/lora.py
"""

import argparse
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from torchure.checkpoint.checkpointer import Checkpointer
from torchure.config import load_config
from torchure.inference.common import load_model_and_tokenizer
from torchure.inference.hf_export import export_hf
from torchure.models.hf_import import from_hf
from torchure.models.lora import (
    LoRALinear,
    apply_lora,
    has_lora,
    is_lora_param,
    merge_lora,
    save_adapter_only,
)
from torchure.models.qwen3.qwen3 import Qwen3
from torchure.optimizer.builder import build_optimizer

VOCAB = 64
TINY_CFG = {
    "num_layers": 2,
    "num_heads": 4,
    "num_kv_heads": 2,
    "emb_dim": 32,
    "head_dim": 8,
    "ffn_dim": 64,
    "vocab_size": VOCAB,
}
STEP_LINE = re.compile(r"^step=(\d+) \|\| loss=([\d.]+)")
TOL = 2e-3


def _tiny_qwen3(seed: int = 0) -> Qwen3:
    torch.manual_seed(seed)
    model = Qwen3(**TINY_CFG)
    model.init_weights()
    return model


def _make_tokenizer(path: Path) -> str:
    vocab = {"<|endoftext|>": 0, "<|fim_pad|>": 1, **{f"t{i}": i for i in range(2, VOCAB)}}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<|fim_pad|>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    out = path / "tokenizer.json"
    tok.save(str(out))
    return str(out)


def _make_jsonl(path: Path, docs: int = 64, tokens: int = 24) -> str:
    out = path / "data.jsonl"
    with open(out, "w") as f:
        for d in range(docs):
            text = " ".join(f"t{2 + ((d * 7 + i * 3) % (VOCAB - 2))}" for i in range(tokens))
            f.write(json.dumps({"text": text}) + "\n")
    return str(out)


def test_wrap_step0_and_targets() -> None:
    base = _tiny_qwen3(1)
    base_keys = set(base.state_dict())
    ids = torch.randint(2, VOCAB, (2, 12))
    with torch.no_grad():
        ref_logits = base(ids)

    lora = copy.deepcopy(base)
    wrapped = apply_lora(lora, r=4, alpha=8.0)
    assert wrapped == 2 * 7, f"expected 14 wrapped linears, got {wrapped}"
    assert has_lora(lora)
    # every base weight key stays at its original path
    assert base_keys < set(lora.state_dict())
    extra = set(lora.state_dict()) - base_keys
    assert extra and all(is_lora_param(k) for k in extra)
    for name, p in lora.named_parameters():
        assert p.requires_grad == is_lora_param(name), name

    # lora_b is zero-initialized: step-0 forward is bit-identical to base
    with torch.no_grad():
        assert torch.equal(lora(ids), ref_logits)

    # unknown targets fail loudly
    try:
        apply_lora(_tiny_qwen3(2), r=4, alpha=8.0, targets=["nonexistent_proj"])
    except ValueError:
        pass
    else:
        raise AssertionError("apply_lora accepted unmatched targets")


def test_train_merge_ckpt_and_optimizers() -> None:
    ids = torch.randint(2, VOCAB, (2, 10))
    targets = torch.randint(2, VOCAB, (2, 10))

    for base_dtype, tol in ((None, 1e-5), ("bfloat16", 2e-2)):
        model = _tiny_qwen3(3)
        apply_lora(model, r=4, alpha=8.0, base_dtype=base_dtype)
        frozen_before = {
            name: p.detach().clone()
            for name, p in model.named_parameters()
            if not p.requires_grad
        }
        opt = build_optimizer(model, "adamw", {"lr": 1e-2, "weight_decay": 0.01})
        for _ in range(3):
            opt.zero_grad()
            logits = model(ids)
            loss = torch.nn.functional.cross_entropy(logits.float().reshape(-1, VOCAB), targets.reshape(-1))
            loss.backward()
            for name, p in model.named_parameters():
                if not p.requires_grad:
                    assert p.grad is None, f"frozen param {name} got a grad"
            opt.step()

        for name, before in frozen_before.items():
            assert torch.equal(dict(model.named_parameters())[name], before), f"frozen {name} changed"

        model.eval()
        with torch.no_grad():
            unmerged = model(ids).float()
        merged_model = merge_lora(copy.deepcopy(model)).eval()
        assert not has_lora(merged_model)
        assert not any(isinstance(m, LoRALinear) for m in merged_model.modules())
        with torch.no_grad():
            merged = merged_model(ids).float()
        diff = (unmerged - merged).abs().max().item()
        assert diff < tol, f"base_dtype={base_dtype}: merged vs unmerged diff {diff} >= {tol}"

    # activation checkpointing with frozen token_emb input into block 0
    m_plain = _tiny_qwen3(4)
    apply_lora(m_plain, r=4, alpha=8.0)
    m_ckpt = copy.deepcopy(m_plain)
    m_ckpt.activation_checkpointing = True
    for m in (m_plain, m_ckpt):
        logits = m(ids)
        torch.nn.functional.cross_entropy(logits.reshape(-1, VOCAB), targets.reshape(-1)).backward()
    for (n1, p1), (n2, p2) in zip(m_plain.named_parameters(), m_ckpt.named_parameters(), strict=True):
        assert n1 == n2
        if p1.requires_grad:
            assert p1.grad is not None and p2.grad is not None
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-5), n1

    # Muon and HyperBall build and step cleanly on LoRA params
    for opt_name, opt_cfg in (
        ("muon", {"lr": 1e-2, "weight_decay": 0.01}),
        ("hyperball", {"lr": 1e-2, "base": "muon"}),
        ("hyperball", {"lr": 1e-2, "base": "adam"}),
    ):
        m = _tiny_qwen3(5)
        apply_lora(m, r=4, alpha=8.0)
        opt = build_optimizer(m, opt_name, opt_cfg)
        opt.zero_grad()
        torch.nn.functional.cross_entropy(m(ids).reshape(-1, VOCAB), targets.reshape(-1)).backward()
        opt.step()


def _run_torchrun(config_path: Path, nproc: int, port: int, extra: list[str] | None = None) -> str:
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    cmd = [
        sys.executable, "-m", "torch.distributed.run",
        "--standalone", "--nproc-per-node", str(nproc),
        "--master-port", str(port),
        "-m", "torchure.train.train",
        "--config", str(config_path),
        *(extra or []),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=180)
    if proc.returncode != 0:
        raise AssertionError(
            f"torchrun failed (rc={proc.returncode}) for {config_path.name}:\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.stdout


def _parse_losses(stdout: str) -> dict[int, float]:
    out = {}
    for line in stdout.splitlines():
        m = STEP_LINE.match(line.strip())
        if m:
            out[int(m[1])] = float(m[2])
    return out


def _base_config(
    *,
    run_name: str,
    ckpt_dir: Path,
    data_path: str,
    tokenizer_path: str,
    mesh: dict,
    parallelism: str = "ddp",
    init_hf: str | None = None,
    init_ckpt: str | None = None,
    lora: dict | None = None,
    steps: int = 6,
    save_steps: int = 3,
    resume=None,
    global_batch: int = 4,
    micro_batch: int = 1,
) -> dict:
    cfg = {
        "run_name": run_name,
        "seed": 17,
        "model": {"name": "qwen3_dense", "config": dict(TINY_CFG)},
        "init_from": {"checkpoint": init_ckpt, "step": None, "hf": init_hf},
        "lora": lora or {"enabled": True, "r": 3, "alpha": 6.0, "dropout": 0.0},
        "mesh": mesh,
        "parallelism": parallelism,
        "fsdp": {"param_dtype": "float32", "reduce_dtype": "float32"},
        "compile": False,
        "triton_kernels": False,
        "log_every": 1,
        "optimizer": {
            "name": "adamw",
            "config": {"lr": 1e-2, "weight_decay": 0.0},
            "max_norm": 1.0,
            "scheduler": {"type": "wsd", "warmup_ratio": 0.1, "decay_ratio": 0.2, "total_steps": steps},
        },
        "objective": {"name": "AR", "config": {"ignore_index": -100, "fused_linear_ce": False}},
        "data": {
            "source": data_path,
            "tokenizer": tokenizer_path,
            "eos_token": "<|endoftext|>",
            "pad_token": "<|fim_pad|>",
            "seed": 42,
            "global_batch_size": global_batch,
            "micro_batch_size": micro_batch,
            "seq_len": 16,
            "window_blocks": 1,
            "fetch_threads": 1,
        },
        "checkpointing": {
            "dir": str(ckpt_dir),
            "save_steps": save_steps,
            "resume": resume,
            "async_save": False,
        },
    }
    return cfg


def _copy_step(src_run: Path, dst_run: Path, step: int) -> None:
    shutil.copytree(src_run / str(step), dst_run / str(step))


def test_distributed_checkpoint_reshard_and_export(port_base: int) -> None:
    port = port_base

    def next_port() -> int:
        nonlocal port
        p = port
        port += 1
        return p

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        tok_path = _make_tokenizer(root)
        data_path = _make_jsonl(root)
        ckpt_dir = root / "ckpts"

        # 1. export a tiny Qwen3 model to local HF dir as pretrained base weights
        hf_base_dir = root / "hf_base"
        base_model = _tiny_qwen3(99)
        base_cfg_dict = load_config_from_dict(
            root, _base_config(
                run_name="base_export", ckpt_dir=ckpt_dir,
                data_path=data_path, tokenizer_path=tok_path,
                mesh={"dp": 1}, lora={"enabled": False},
            )
        )
        export_hf(base_model, base_cfg_dict, Tokenizer.from_file(tok_path), str(hf_base_dir))

        # 2. DDP=2 reference with init_from.hf + LoRA (uneven r=3 exercises FSDP padding)
        ddp_cfg_path = root / "ddp_ref.json"
        ddp_cfg = _base_config(
            run_name="lora_ddp", ckpt_dir=ckpt_dir,
            data_path=data_path, tokenizer_path=tok_path,
            mesh={"dp": 2}, parallelism="ddp", init_hf=str(hf_base_dir),
            steps=6, save_steps=3,
        )
        ddp_cfg_path.write_text(json.dumps(ddp_cfg, indent=1))
        assert save_adapter_only(load_config(str(ddp_cfg_path)))

        # verify --dry-run preflight works on LoRA config
        dry_out = _run_torchrun(ddp_cfg_path, 2, next_port(), ["--dry-run"])
        assert "trainable" in dry_out and "dry run: ok." in dry_out, dry_out

        ddp_out = _run_torchrun(ddp_cfg_path, 2, next_port())
        ddp_losses = _parse_losses(ddp_out)
        assert sorted(ddp_losses) == [1, 2, 3, 4, 5, 6], ddp_losses

        # verify step-3 checkpoint saved adapters ONLY (no base weights!)
        step3_dir = ckpt_dir / "lora_ddp" / "3" / "published"
        saved_trainer = torch.load(step3_dir / "trainer.pt", map_location="cpu", weights_only=True)
        assert saved_trainer["adapter_only"] is True
        saved_model = torch.load(step3_dir / "model.pt", map_location="cpu", weights_only=True)
        assert saved_model and all(is_lora_param(k) for k in saved_model), list(saved_model)
        assert "token_emb.weight" not in saved_model

        # 3. Resume DDP step-3 adapter-only checkpoint onto FSDP=2 (resharded, padded r=3)
        _copy_step(ckpt_dir / "lora_ddp", ckpt_dir / "lora_fsdp_from_ddp", 3)
        fsdp_cfg_path = root / "fsdp_resume.json"
        fsdp_cfg = _base_config(
            run_name="lora_fsdp_from_ddp", ckpt_dir=ckpt_dir,
            data_path=data_path, tokenizer_path=tok_path,
            mesh={"dp_shard": 2}, parallelism="fsdp", init_hf=str(hf_base_dir),
            steps=6, save_steps=3, resume=3,
        )
        fsdp_cfg_path.write_text(json.dumps(fsdp_cfg, indent=1))
        fsdp_losses = _parse_losses(_run_torchrun(fsdp_cfg_path, 2, next_port()))
        assert sorted(fsdp_losses) == [4, 5, 6], fsdp_losses
        for step in (4, 5, 6):
            delta = abs(fsdp_losses[step] - ddp_losses[step])
            assert delta <= TOL, f"FSDP resume step {step}: {fsdp_losses[step]} vs DDP {ddp_losses[step]}"

        # verify FSDP step-6 sharded checkpoint saved adapters only too
        step6_dir = ckpt_dir / "lora_fsdp_from_ddp" / "6" / "published"
        for k in (0, 1):
            shard = torch.load(step6_dir / f"model_shard{k}.pt", map_location="cpu", weights_only=True)
            assert shard and all(is_lora_param(name) for name in shard), list(shard)

        # 4. Export FSDP step-6 adapter-only checkpoint as HF, torch (merged), and lora (adapters)
        hf_merged_dir = root / "hf_merged"
        torch_merged_pt = root / "merged.pt"
        lora_only_pt = root / "adapters.pt"
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
        for fmt, out in (("hf", hf_merged_dir), ("torch", torch_merged_pt), ("lora", lora_only_pt)):
            subprocess.run(
                [sys.executable, "-m", "torchure.inference.export",
                 "--config", str(fsdp_cfg_path), "--step", "6",
                 "--format", fmt, "--out", str(out)],
                check=True, env=env, capture_output=True, text=True,
            )

        reloaded_hf = from_hf(str(hf_merged_dir)).eval()
        loaded_infer, _ = load_model_and_tokenizer(load_config(str(fsdp_cfg_path)), 6, "cpu")
        loaded_torch = _tiny_qwen3(0).eval()
        loaded_torch.load_state_dict(torch.load(torch_merged_pt, map_location="cpu", weights_only=True))
        adapters = torch.load(lora_only_pt, map_location="cpu", weights_only=True)
        assert adapters and all(is_lora_param(k) for k in adapters)

        ids = torch.randint(2, VOCAB, (2, 12))
        with torch.no_grad():
            y_hf = reloaded_hf(ids)
            y_infer = loaded_infer(ids)
            y_torch = loaded_torch(ids)
            y_base = base_model.eval()(ids)
        assert torch.allclose(y_hf, y_infer, atol=1e-5, rtol=1e-5)
        assert torch.allclose(y_hf, y_torch, atol=1e-5, rtol=1e-5)
        assert not torch.allclose(y_hf, y_base, atol=1e-4), "exported model matches unmodified base"

        # 5. Full checkpoint (no init_from -> save_base=True): FSDP=2 save -> DDP=2 resume
        fsdp_full_path = root / "fsdp_full.json"
        fsdp_full = _base_config(
            run_name="lora_full_fsdp", ckpt_dir=ckpt_dir,
            data_path=data_path, tokenizer_path=tok_path,
            mesh={"dp_shard": 2}, parallelism="fsdp",
            steps=4, save_steps=2,
        )
        fsdp_full_path.write_text(json.dumps(fsdp_full, indent=1))
        assert not save_adapter_only(load_config(str(fsdp_full_path)))
        full_losses = _parse_losses(_run_torchrun(fsdp_full_path, 2, next_port()))
        full_shard = torch.load(
            ckpt_dir / "lora_full_fsdp" / "2" / "published" / "model_shard0.pt",
            map_location="cpu", weights_only=True,
        )
        assert "token_emb.weight" in full_shard

        _copy_step(ckpt_dir / "lora_full_fsdp", ckpt_dir / "lora_full_ddp_resume", 2)
        ddp_res_path = root / "ddp_full_resume.json"
        ddp_res = _base_config(
            run_name="lora_full_ddp_resume", ckpt_dir=ckpt_dir,
            data_path=data_path, tokenizer_path=tok_path,
            mesh={"dp": 2}, parallelism="ddp",
            steps=4, save_steps=2, resume=2,
        )
        ddp_res_path.write_text(json.dumps(ddp_res, indent=1))
        ddp_res_losses = _parse_losses(_run_torchrun(ddp_res_path, 2, next_port()))
        for step in (3, 4):
            delta = abs(ddp_res_losses[step] - full_losses[step])
            assert delta <= TOL, f"full resume step {step}: {ddp_res_losses[step]} vs {full_losses[step]}"

        # 6. Pipeline parallel (PP=2) with adapter-only checkpoint -> resume onto DDP=1
        pp_path = root / "pp_lora.json"
        pp_cfg = _base_config(
            run_name="lora_pp", ckpt_dir=ckpt_dir,
            data_path=data_path, tokenizer_path=tok_path,
            mesh={"pp": 2}, parallelism="ddp", init_hf=str(hf_base_dir),
            steps=4, save_steps=2, global_batch=2, micro_batch=1,
        )
        pp_path.write_text(json.dumps(pp_cfg, indent=1))
        pp_losses = _parse_losses(_run_torchrun(pp_path, 2, next_port()))
        assert sorted(pp_losses) == [1, 2, 3, 4], pp_losses

        _copy_step(ckpt_dir / "lora_pp", ckpt_dir / "lora_pp_to_ddp", 2)
        pp_res_path = root / "pp_to_ddp.json"
        pp_res = _base_config(
            run_name="lora_pp_to_ddp", ckpt_dir=ckpt_dir,
            data_path=data_path, tokenizer_path=tok_path,
            mesh={"dp": 1}, parallelism="ddp", init_hf=str(hf_base_dir),
            steps=4, save_steps=2, resume=2, global_batch=2, micro_batch=1,
        )
        pp_res_path.write_text(json.dumps(pp_res, indent=1))
        pp_res_losses = _parse_losses(_run_torchrun(pp_res_path, 1, next_port()))
        for step in (3, 4):
            delta = abs(pp_res_losses[step] - pp_losses[step])
            assert delta <= TOL, f"PP->DDP resume step {step}: {pp_res_losses[step]} vs {pp_losses[step]}"

        # 7. init_from.checkpoint (normal base checkpoint) matches init_from.hf on dp=1
        base_ckpt_dir = ckpt_dir / "base_run"
        base_ckpter = Checkpointer(str(base_ckpt_dir))
        base_ckpter.begin(1)
        base_ckpter.save_model(base_model, 1)
        base_ckpter.commit(1)

        from_hf1_path = root / "lora_from_hf_dp1.json"
        from_hf1_cfg = _base_config(
            run_name="lora_from_hf_dp1", ckpt_dir=ckpt_dir,
            data_path=data_path, tokenizer_path=tok_path,
            mesh={"dp": 1}, parallelism="ddp", init_hf=str(hf_base_dir),
            steps=2, save_steps=2, global_batch=2, micro_batch=1,
        )
        from_hf1_path.write_text(json.dumps(from_hf1_cfg, indent=1))
        from_hf1_losses = _parse_losses(_run_torchrun(from_hf1_path, 1, next_port()))

        from_ckpt_path = root / "lora_from_ckpt.json"
        from_ckpt_cfg = _base_config(
            run_name="lora_from_ckpt", ckpt_dir=ckpt_dir,
            data_path=data_path, tokenizer_path=tok_path,
            mesh={"dp": 1}, parallelism="ddp", init_ckpt=str(base_ckpt_dir),
            steps=2, save_steps=2, global_batch=2, micro_batch=1,
        )
        from_ckpt_path.write_text(json.dumps(from_ckpt_cfg, indent=1))
        from_ckpt_losses = _parse_losses(_run_torchrun(from_ckpt_path, 1, next_port()))
        assert sorted(from_ckpt_losses) == [1, 2], from_ckpt_losses
        for step in (1, 2):
            delta = abs(from_ckpt_losses[step] - from_hf1_losses[step])
            assert delta <= TOL, f"init_from.checkpoint step {step}: {from_ckpt_losses[step]} vs {from_hf1_losses[step]}"


def load_config_from_dict(root: Path, cfg: dict) -> dict:
    p = root / f"_tmp_{cfg['run_name']}.json"
    p.write_text(json.dumps(cfg))
    return load_config(str(p))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port-base", type=int, default=29850)
    args = parser.parse_args()

    test_wrap_step0_and_targets()
    test_train_merge_ckpt_and_optimizers()
    test_distributed_checkpoint_reshard_and_export(args.port_base)
    print("tests/lora.py: all passed")


if __name__ == "__main__":
    main()
