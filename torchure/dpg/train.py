"""
CLI entrypoint for Dataset Policy Gradients:

    uv run torchure dpg --config dpg_configs/dpg_qwen3_sixseven.json
    uv run torchrun --nproc-per-node 2 -m torchure.dpg.train \
        --config dpg_configs/dpg_llama3_1b_l2_norm.json
"""

import argparse
from datetime import timedelta
import json
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist

from torchure.core.mesh import Mesh
from torchure.dpg.grpo import DPGTrainer, GRPOConfig
from torchure.dpg.metagrad import MetagradEngine, extract_params
from torchure.dpg.optim import make_inner_optimizer
from torchure.dpg.prompts import load_prompts, render_prompt_ids
from torchure.dpg.targets import build_target
from torchure.models.builder import build_model
from torchure.models.hf_import import from_hf
from torchure.utils import load_tokenizer


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dataset Policy Gradients (DPG) trainer")
    parser.add_argument("--config", required=True, help="path to a DPG json config")
    parser.add_argument(
        "--steps", type=int, default=None, help="override total GRPO steps"
    )
    parser.add_argument(
        "--output-dir", default=None, help="override output directory for metrics and checkpoints"
    )
    parser.add_argument(
        "--backend", default=None, help="process group backend (default: nccl on cuda, gloo on cpu)"
    )
    return parser.parse_args(argv)


def _load_model(spec: dict, device: torch.device) -> torch.nn.Module:
    if spec.get("hf"):
        model = from_hf(spec["hf"], stream=bool(spec.get("stream", False)))
    else:
        model = build_model(spec["name"], spec["config"])
        model.init_weights()
        if spec.get("checkpoint"):
            state = torch.load(spec["checkpoint"], map_location="cpu", weights_only=True)
            sd = state["model"] if isinstance(state, dict) and "model" in state else state
            model.load_state_dict(sd)
    return model.to(device)


def _token_id(tokenizer, token: str | int | None, fallback: int = 0) -> int:
    if token is None:
        return fallback
    if isinstance(token, int):
        return token
    tid = tokenizer.token_to_id(token)
    assert tid is not None, f"token {token!r} not in tokenizer vocabulary"
    return int(tid)


def _build_chat_format(prompt_cfg: dict, tokenizer):
    if not prompt_cfg.get("chat", False):
        return None
    from torchure.inference.chat import ChatFormat

    template = prompt_cfg.get("chat_template")
    if template is not None:
        return ChatFormat.from_template(template, tokenizer)
    return ChatFormat.chatml(tokenizer)


def run_dpg(cfg: dict, *, steps_override: int | None = None, output_override: str | None = None,
            backend: str | None = None) -> list[dict]:
    """run DPG training from a parsed config dict; returns per-step metric dicts."""
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("NCCL_P2P_LEVEL", "SYS")

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    use_cuda = torch.cuda.is_available() and backend != "gloo"
    if use_cuda:
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")

    own_pg = False
    mesh: Mesh | None = None
    if world_size > 1:
        if not dist.is_initialized():
            pg_backend = backend or ("nccl" if use_cuda else "gloo")
            dist.init_process_group(pg_backend, timeout=timedelta(minutes=30))
            own_pg = True
        mesh = Mesh({"dp": world_size})

    try:
        seed = int(cfg.get("seed", 42))
        torch.manual_seed(seed)

        # tokenizers
        gen_spec = cfg["generator"]
        tgt_spec = cfg.get("target_model", gen_spec)
        gen_tok_name = gen_spec.get("tokenizer") or gen_spec.get("hf", "").removeprefix("hf://")
        tgt_tok_name = tgt_spec.get("tokenizer") or tgt_spec.get("hf", "").removeprefix("hf://")
        gen_tok = load_tokenizer(gen_tok_name) if gen_tok_name else None
        tgt_tok = (
            gen_tok
            if (not tgt_tok_name or tgt_tok_name == gen_tok_name)
            else load_tokenizer(tgt_tok_name)
        )

        # models
        generator = _load_model(gen_spec, device)
        target_model = _load_model(tgt_spec, device)

        # inner optimizer & metagradient engine
        inner_cfg = cfg.get("inner", {})
        inner_dtype = torch.bfloat16 if inner_cfg.get("dtype") == "bf16" else torch.float32
        inner_opt = make_inner_optimizer(
            inner_cfg.get("optimizer", "adamw"),
            lr=float(inner_cfg.get("lr", 1e-6)),
            weight_decay=float(inner_cfg.get("weight_decay", 1e-4)),
            betas=tuple(inner_cfg.get("betas", (0.9, 0.95))),
            eps=float(inner_cfg.get("eps", 1e-8)),
            eps_root=float(inner_cfg.get("eps_root", 1e-9)),
            momentum=float(inner_cfg.get("momentum", 0.0)),
            warmup_steps=inner_cfg.get("warmup_steps"),
        )

        pad_id = _token_id(tgt_tok, inner_cfg.get("pad_token"), 0) if tgt_tok else int(inner_cfg.get("pad_token_id", 0))
        eos_id = (
            _token_id(tgt_tok, inner_cfg.get("eos_token"))
            if (tgt_tok and inner_cfg.get("eos_token") is not None)
            else inner_cfg.get("eos_token_id")
        )
        gen_pad_id = _token_id(gen_tok, gen_spec.get("pad_token"), pad_id) if gen_tok else pad_id

        engine = MetagradEngine(
            target_model,
            inner_opt,
            microbatch_size=int(inner_cfg.get("microbatch_size", 8)),
            grad_accum_steps=int(inner_cfg.get("grad_accum_steps", 1)),
            pad_token_id=pad_id,
            normalize_by_valid=bool(inner_cfg.get("normalize_by_valid", False)),
            dtype=inner_dtype,
            store=inner_cfg.get("store", "cpu"),
            activation_checkpointing=bool(inner_cfg.get("activation_checkpointing", False)),
            mesh=mesh,
            dp_axis="dp",
        )
        init_params = extract_params(target_model, dtype=inner_dtype)
        target_fn, target_batches = build_target(
            cfg["target"], target_model, init_params, tokenizer=tgt_tok, pad_token_id=pad_id
        )

        # prompts
        prompt_cfg = cfg["prompts"]
        raw_prompts = load_prompts(
            prompt_cfg["train_path"],
            prompt_field=prompt_cfg.get("prompt_field", "prompt"),
            max_rows=prompt_cfg.get("max_train_prompts"),
        )
        chat_fmt = _build_chat_format(prompt_cfg, gen_tok) if gen_tok is not None else None
        suffix = prompt_cfg.get("prompt_suffix", "")
        if prompt_cfg.get("prompt_suffix_path"):
            suffix = Path(prompt_cfg["prompt_suffix_path"]).read_text(encoding="utf-8")
        max_prompt_len = int(prompt_cfg.get("max_prompt_len", 1024))
        assert gen_tok is not None, "generator.tokenizer (or generator.hf) is required to tokenize prompts"
        train_prompt_ids = [
            render_prompt_ids(
                p, gen_tok, chat_format=chat_fmt, prompt_suffix=suffix, max_prompt_len=max_prompt_len
            )
            for p in raw_prompts
        ]

        val_prompt_ids = None
        if prompt_cfg.get("val_path"):
            val_raw = load_prompts(
                prompt_cfg["val_path"],
                prompt_field=prompt_cfg.get("prompt_field", "prompt"),
                max_rows=prompt_cfg.get("max_val_prompts"),
            )
            val_prompt_ids = [
                render_prompt_ids(
                    p, gen_tok, chat_format=chat_fmt, prompt_suffix=suffix, max_prompt_len=max_prompt_len
                )
                for p in val_raw
            ]

        # GRPO config
        grpo_raw = cfg.get("grpo", {})
        stop_tokens = grpo_raw.get("stop_tokens", [])
        stop_ids = tuple(_token_id(gen_tok, t) for t in stop_tokens)
        if eos_id is not None and eos_id not in stop_ids and gen_tok is tgt_tok:
            stop_ids = (*stop_ids, eos_id)

        grpo_cfg = GRPOConfig(
            prompts_per_step=int(grpo_raw.get("prompts_per_step", 16)),
            group_size=int(grpo_raw.get("group_size", 4)),
            max_response_len=int(grpo_raw.get("max_response_len", 128)),
            target_seq_len=int(grpo_raw.get("target_seq_len", 128)),
            temperature=float(grpo_raw.get("temperature", 1.0)),
            top_k=int(grpo_raw.get("top_k", 0)),
            top_p=float(grpo_raw.get("top_p", 1.0)),
            rollout_batch_size=int(grpo_raw.get("rollout_batch_size", 32)),
            kv_cache=bool(grpo_raw.get("kv_cache", True)),
            lr=float(grpo_raw.get("lr", 1e-6)),
            weight_decay=float(grpo_raw.get("weight_decay", 0.0)),
            grad_clip=float(grpo_raw.get("grad_clip", 1.0)),
            ppo_epochs=int(grpo_raw.get("ppo_epochs", 1)),
            ppo_microbatch_size=int(grpo_raw.get("ppo_microbatch_size", 4)),
            clip_eps=float(grpo_raw.get("clip_eps", 0.2)),
            kl_coef=float(grpo_raw.get("kl_coef", 0.0)),
            cross_group_batching=bool(grpo_raw.get("cross_group_batching", True)),
            groupless_advantage=bool(grpo_raw.get("groupless_advantage", False)),
            naive_reward=bool(grpo_raw.get("naive_reward", False)),
            normalize_metagrads=bool(grpo_raw.get("normalize_metagrads", False)),
            inner_shuffle=bool(grpo_raw.get("inner_shuffle", True)),
            stop_ids=stop_ids,
            pad_token_id=gen_pad_id,
            eos_token_id=eos_id,
            seed=seed,
        )

        trainer = DPGTrainer(
            generator=generator,
            metagrad_engine=engine,
            target_fn=target_fn,
            cfg=grpo_cfg,
            target_batches=target_batches,
            target_init_params=init_params,
            generator_tokenizer=gen_tok,
            target_tokenizer=tgt_tok,
            mesh=mesh,
            dp_axis="dp",
        )

        # output dir & optional wandb
        run_cfg = cfg.get("run", {})
        total_steps = int(steps_override if steps_override is not None else run_cfg.get("steps", 100))
        eval_every = int(run_cfg.get("eval_every", 0))
        save_every = int(run_cfg.get("save_every", 0))
        out_dir = Path(output_override or run_cfg.get("output_dir", "checkpoints/dpg_run"))
        metrics_path = out_dir / "metrics.jsonl"
        if rank == 0:
            out_dir.mkdir(parents=True, exist_ok=True)

        wb_run = None
        wb_cfg = cfg.get("wandb")
        if rank == 0 and wb_cfg and wb_cfg.get("enabled", False):
            import wandb

            wb_run = wandb.init(
                project=wb_cfg.get("project", "torchure-dpg"),
                entity=wb_cfg.get("entity"),
                name=wb_cfg.get("name"),
                tags=wb_cfg.get("tags"),
                config=cfg,
            )
            if wb_run is not None and getattr(wb_run, "url", None):
                print(f"wandb run: {wb_run.url}", flush=True)

        # prompt cycling with deterministic shuffle across ranks
        order_gen = torch.Generator(device="cpu").manual_seed(seed)
        cursor = 0
        order = torch.randperm(len(train_prompt_ids), generator=order_gen).tolist()

        def next_prompts(n: int) -> list[list[int]]:
            nonlocal cursor, order
            batch: list[list[int]] = []
            while len(batch) < n:
                if cursor >= len(order):
                    order = torch.randperm(len(train_prompt_ids), generator=order_gen).tolist()
                    cursor = 0
                batch.append(train_prompt_ids[order[cursor]])
                cursor += 1
            return batch

        is_val_lm = cfg["target"]["type"] == "val_language_modeling"
        history: list[dict] = []
        for step in range(total_steps):
            batch_prompts = next_prompts(grpo_cfg.prompts_per_step)
            m = trainer.train_step(batch_prompts)
            row = m.to_dict()
            if is_val_lm:
                row["target_metric/lm_loss"] = -m.target_metric
                row["target_metric/ppl"] = math.exp(min(-m.target_metric, 20.0))

            if val_prompt_ids and eval_every > 0 and ((step + 1) % eval_every == 0 or step == 0):
                ev = trainer.eval_prompts(val_prompt_ids, step=step)
                if is_val_lm and "val/target_metric" in ev:
                    ev["val/lm_loss"] = -ev["val/target_metric"]
                    ev["val/ppl"] = math.exp(min(-ev["val/target_metric"], 20.0))
                row.update(ev)

            history.append(row)
            if rank == 0:
                with open(metrics_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                if wb_run is not None:
                    wb_run.log(row, step=step)
                extras = " ".join(f"{k}={v:.4f}" for k, v in m.target_extras.items())
                print(
                    f"step {step + 1:4d}/{total_steps} | "
                    f"target={m.target_metric:+.5f} {extras} | "
                    f"rew_std={m.reward_std:.3e} | pg={m.pg_loss:+.4f} | "
                    f"gnorm={m.grad_norm:.3f} | "
                    f"t={m.rollout_sec:.1f}+{m.metagrad_sec:.1f}+{m.update_sec:.1f}s",
                    flush=True,
                )

            if save_every > 0 and (step + 1) % save_every == 0:
                trainer.save_generator(out_dir)

        if save_every > 0:
            trainer.save_generator(out_dir)
        if wb_run is not None:
            wb_run.finish()
        return history
    finally:
        if own_pg and dist.is_initialized():
            dist.destroy_process_group()


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)
    run_dpg(
        cfg,
        steps_override=args.steps,
        output_override=args.output_dir,
        backend=args.backend,
    )


if __name__ == "__main__":
    main()
