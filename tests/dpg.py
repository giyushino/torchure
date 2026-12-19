"""
tests for torchure/dpg (Dataset Policy Gradients).

run:
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 uv run --no-sync tests/dpg.py

covers:
  - functional AdamW / SGD forward parity with torch.optim and VJP vs finite diffs
  - MetagradEngine exactness vs unrolled autograd and central finite differences
    (M=1 and M=3, SGD and AdamW, activation checkpointing off/on, cpu/gpu/disk
    stores, tied and untied Llama3 + Qwen3, grad accumulation, padding)
  - target metrics (ValLMTarget, L2NormTarget, WeightPatternTarget / sixseven)
    and first-order Taylor improvement check
  - prompt loaders (parquet with DPG chat schema, jsonl, txt), packing, advantages
  - single-rank GRPO trainer end-to-end (cross-group on/off, ppo_epochs=2, KL,
    naive baseline, eval, checkpointing)
  - 2-rank gloo DP parity for MetagradEngine (M=1 and M=2, batched ValLMTarget)
    and 2-rank DP DPGTrainer weight sync
"""

import argparse
import json
import os
from pathlib import Path
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from torchure.core.mesh import Mesh
from torchure.dpg import (
    TARGET_67,
    DPGTrainer,
    FunctionalAdamW,
    FunctionalSGD,
    GRPOConfig,
    L2NormTarget,
    MetagradEngine,
    ValLMTarget,
    WeightPatternTarget,
    compute_advantages,
    compute_metagrads_unrolled,
    extract_params,
    lm_head_param_key,
    load_prompts,
    load_text_lines,
    make_val_batches,
    opt_step_vjp,
    pack_target_sequences,
    partition_inverse_groups,
)
from torchure.models.llama3.llama3 import Llama3
from torchure.models.qwen3.qwen3 import Qwen3


def _tiny_llama(*, tie_embeddings: bool = True, seed: int = 0) -> Llama3:
    torch.manual_seed(seed)
    m = Llama3(
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        emb_dim=32,
        vocab_size=48,
        ffn_dim=64,
        tie_embeddings=tie_embeddings,
    )
    m.init_weights()
    return m


def _tiny_qwen(*, seed: int = 0) -> Qwen3:
    torch.manual_seed(seed)
    m = Qwen3(
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        head_dim=8,
        emb_dim=32,
        vocab_size=48,
        ffn_dim=64,
    )
    m.init_weights()
    return m


def test_functional_optim_parity() -> None:
    torch.manual_seed(123)
    w0 = torch.randn(6, 5)
    b0 = torch.randn(6)

    # 1. FunctionalAdamW (eps_root=0) matches torch.optim.AdamW over 5 steps
    p_ref = [w0.clone().requires_grad_(True), b0.clone().requires_grad_(True)]
    opt_ref = torch.optim.AdamW(p_ref, lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.05)

    fopt = FunctionalAdamW(lr=1e-2, betas=(0.9, 0.95), eps=1e-8, eps_root=0.0, weight_decay=0.05)
    fp = {"w": w0.clone(), "b": b0.clone()}
    fs = fopt.init_state(fp)

    for step in range(5):
        gw = torch.randn_like(w0)
        gb = torch.randn_like(b0)
        p_ref[0].grad, p_ref[1].grad = gw.clone(), gb.clone()
        opt_ref.step()
        fp, fs = fopt.step(fp, fs, {"w": gw, "b": gb})
        assert torch.allclose(fp["w"], p_ref[0].detach(), atol=1e-6, rtol=1e-5), f"step {step}"
        assert torch.allclose(fp["b"], p_ref[1].detach(), atol=1e-6, rtol=1e-5), f"step {step}"

    # 2. FunctionalSGD matches torch.optim.SGD (no momentum and with momentum)
    for mom in (0.0, 0.8):
        p_ref = [w0.clone().requires_grad_(True)]
        opt_ref = torch.optim.SGD(p_ref, lr=2e-2, momentum=mom, weight_decay=0.0)
        fsgd = FunctionalSGD(lr=2e-2, momentum=mom, weight_decay=0.0)
        fp = {"w": w0.clone()}
        fs = fsgd.init_state(fp)
        for _ in range(4):
            gw = torch.randn_like(w0)
            p_ref[0].grad = gw.clone()
            opt_ref.step()
            fp, fs = fsgd.step(fp, fs, {"w": gw})
            assert torch.allclose(fp["w"], p_ref[0].detach(), atol=1e-6, rtol=1e-5)

    # 3. opt_step_vjp matches central finite differences (including zero grad rows)
    fopt_r = FunctionalAdamW(lr=5e-2, betas=(0.9, 0.95), eps=1e-8, eps_root=1e-9, weight_decay=1e-2)
    params = {"w": torch.randn(4, 3, dtype=torch.float64)}
    state = fopt_r.init_state(params)
    # prime state to step=1 so m and v are non-zero, with one zero row in grad
    g0 = torch.randn(4, 3, dtype=torch.float64)
    g0[0].zero_()
    params, state = fopt_r.step(params, state, {"w": g0})

    g1 = torch.randn(4, 3, dtype=torch.float64)
    g1[0].zero_()
    p_cot = {"w": torch.randn(4, 3, dtype=torch.float64)}
    s_cot = state.with_tensors([
        torch.randn(4, 3, dtype=torch.float64),
        torch.randn(4, 3, dtype=torch.float64),
    ])

    g_cot, p_in_cot, s_in_cot = opt_step_vjp(fopt_r, params, state, {"w": g1}, p_cot, s_cot)
    assert torch.isfinite(g_cot["w"]).all()
    assert torch.isfinite(p_in_cot["w"]).all()
    assert all(torch.isfinite(t).all() for t in s_in_cot.tensors())

    def scalar_obj(p_t, g_t, m_t, v_t):
        st = state.with_tensors([m_t, v_t])
        po, so = fopt_r.step({"w": p_t}, st, {"w": g_t})
        return (
            (po["w"] * p_cot["w"]).sum()
            + (so.m["w"] * s_cot.m["w"]).sum()
            + (so.v["w"] * s_cot.v["w"]).sum()
        )

    # eps << sqrt(eps_root) = 3.16e-5 so finite diff stays in the smooth region at g=0
    eps = 1e-7
    fd_g = torch.zeros_like(g1)
    for i in range(4):
        for j in range(3):
            gp, gm = g1.clone(), g1.clone()
            gp[i, j] += eps
            gm[i, j] -= eps
            fd_g[i, j] = (
                scalar_obj(params["w"], gp, state.m["w"], state.v["w"])
                - scalar_obj(params["w"], gm, state.m["w"], state.v["w"])
            ) / (2 * eps)
    assert torch.allclose(g_cot["w"], fd_g, atol=1e-5, rtol=1e-4), (
        f"max diff {(g_cot['w'] - fd_g).abs().max().item()}"
    )


def test_metagrad_exactness_m1_and_multi_step() -> None:
    torch.manual_seed(7)
    n_examples, seq_len, vocab = 12, 10, 48
    pad_id = 0
    ids = torch.randint(1, vocab, (n_examples, seq_len))
    labels = torch.randint(1, vocab, (n_examples, seq_len))
    # include padding tokens and -100 ignore positions
    labels[:, -2:] = pad_id
    labels[0, -3] = -100

    val_batches = [
        {"input_ids": torch.randint(1, vocab, (4, seq_len)),
         "labels": torch.randint(1, vocab, (4, seq_len))},
        {"input_ids": torch.randint(1, vocab, (4, seq_len)),
         "labels": torch.randint(1, vocab, (4, seq_len))},
    ]

    scenarios = [
        # (name, model_fn, opt, mb, accum, act_ckpt, store, target_kind)
        ("m1_adamw_tied_llama", lambda: _tiny_llama(tie_embeddings=True),
         FunctionalAdamW(lr=1e-3, eps_root=1e-9), 6, 2, False, "cpu", "val_lm"),
        ("m3_adamw_tied_llama_cpu", lambda: _tiny_llama(tie_embeddings=True),
         FunctionalAdamW(lr=1e-3, eps_root=1e-9), 2, 2, False, "cpu", "val_lm"),
        ("m3_adamw_tied_llama_actckpt", lambda: _tiny_llama(tie_embeddings=True),
         FunctionalAdamW(lr=1e-3, eps_root=1e-9), 2, 2, True, "gpu", "val_lm"),
        ("m3_sgd_untied_llama_disk", lambda: _tiny_llama(tie_embeddings=False),
         FunctionalSGD(lr=5e-3, momentum=0.5, weight_decay=1e-3), 2, 2, False, "disk", "l2"),
        ("m3_adamw_qwen3_sixseven", lambda: _tiny_qwen(),
         FunctionalAdamW(lr=1e-3, eps_root=1e-9), 2, 2, False, "cpu", "sixseven"),
    ]

    for name, model_fn, opt, mb, accum, act_ckpt, store, target_kind in scenarios:
        model = model_fn()
        init_p = extract_params(model)
        if target_kind == "val_lm":
            target_fn = ValLMTarget(pad_token_id=pad_id)
            t_batches = val_batches
        elif target_kind == "l2":
            target_fn = L2NormTarget()
            t_batches = None
        else:
            key = lm_head_param_key(model, init_p)
            target_fn = WeightPatternTarget(TARGET_67, init_p[key], strength=5.0)
            t_batches = None

        engine = MetagradEngine(
            model,
            opt,
            microbatch_size=mb,
            grad_accum_steps=accum,
            pad_token_id=pad_id,
            store=store,
            activation_checkpointing=act_ckpt,
        )
        res = engine.run(
            ids, labels, target_fn, target_batches=t_batches, init_params=init_p, shuffle=True, seed=19
        )
        ref_mg, ref_val = compute_metagrads_unrolled(
            model,
            opt,
            ids,
            labels,
            target_fn,
            target_batches=t_batches,
            init_params=init_p,
            microbatch_size=mb,
            grad_accum_steps=accum,
            pad_token_id=pad_id,
            shuffle=True,
            seed=19,
        )

        assert abs(res.target_metric - ref_val) < 1e-5, f"{name}: val {res.target_metric} != {ref_val}"
        assert torch.allclose(res.metagrads, ref_mg, atol=2e-5, rtol=5e-3), (
            f"{name}: max diff {(res.metagrads - ref_mg).abs().max().item()}, "
            f"mg={res.metagrads[:4]}, ref={ref_mg[:4]}"
        )

    # central finite-difference check on data_weights in float64 (no fp32 cancellation)
    model64 = _tiny_llama(tie_embeddings=True, seed=3).double()
    opt64 = FunctionalAdamW(lr=2e-3, eps_root=1e-9)
    target_fn = ValLMTarget(pad_token_id=pad_id)
    engine64 = MetagradEngine(
        model64, opt64, microbatch_size=2, grad_accum_steps=2,
        pad_token_id=pad_id, dtype=torch.float64,
    )
    res64 = engine64.run(ids, labels, target_fn, target_batches=val_batches, shuffle=False)

    eps = 1e-5
    for idx in (0, 5, 11):
        wp = torch.ones(n_examples, dtype=torch.float64)
        wm = torch.ones(n_examples, dtype=torch.float64)
        wp[idx] += eps
        wm[idx] -= eps
        vp = engine64.run(
            ids, labels, target_fn, target_batches=val_batches, data_weights=wp, shuffle=False, naive=True
        ).target_metric
        vm = engine64.run(
            ids, labels, target_fn, target_batches=val_batches, data_weights=wm, shuffle=False, naive=True
        ).target_metric
        fd = (vp - vm) / (2 * eps)
        got = float(res64.metagrads[idx].item())
        assert abs(got - fd) < max(1e-6, 1e-4 * abs(fd)), f"fd mismatch at {idx}: got={got}, fd={fd}"


def test_targets_and_directional_improvement() -> None:
    model = _tiny_llama(tie_embeddings=True, seed=5)
    init_p = extract_params(model)
    key = lm_head_param_key(model, init_p)
    assert key == "token_emb.weight"  # tied embeddings deduplicate under token_emb

    torch.manual_seed(9)
    ids = torch.randint(1, 48, (8, 10))
    labels = torch.randint(1, 48, (8, 10))
    opt = FunctionalAdamW(lr=5e-3, eps_root=1e-9)
    engine = MetagradEngine(model, opt, microbatch_size=4, grad_accum_steps=1)

    for target_fn in (
        L2NormTarget(),
        WeightPatternTarget(TARGET_67, init_p[key], strength=10.0),
    ):
        res = engine.run(ids, labels, target_fn, init_params=init_p, shuffle=False)
        mg = res.metagrads
        assert mg.norm().item() > 0, "expected non-zero metagradients"
        # moving data_weights along +metagrads must strictly improve target_metric
        w_up = torch.ones(8) + 0.05 * (mg / (mg.norm() + 1e-12))
        val_up = engine.run(
            ids, labels, target_fn, init_params=init_p, data_weights=w_up, shuffle=False, naive=True
        ).target_metric
        assert val_up > res.target_metric, f"expected improvement: {val_up} <= {res.target_metric}"


def test_prompts_and_packing() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        # parquet matching DPG's wikipedia_train.parquet schema
        pq_path = root / "prompts.parquet"
        table = pa.table({
            "prompt": [
                [{"role": "user", "content": "rephrase A"}],
                [{"role": "user", "content": "rephrase B"}],
            ],
            "extra_info": [{"prompt_id": "p10"}, {"prompt_id": "p20"}],
        })
        pq.write_table(table, pq_path)
        items = load_prompts(pq_path)
        assert [it.prompt_id for it in items] == ["p10", "p20"]
        assert items[0].content == [{"role": "user", "content": "rephrase A"}]

        # jsonl & txt
        jl_path = root / "prompts.jsonl"
        jl_path.write_text(
            json.dumps({"prompt_id": "a", "prompt": "hello"}) + "\n"
            + json.dumps({"text": "world"}) + "\n",
            encoding="utf-8",
        )
        jl_items = load_prompts(jl_path)
        assert [it.content for it in jl_items] == ["hello", "world"]

        txt_path = root / "val.txt"
        txt_path.write_text("line one\n\nline two\n", encoding="utf-8")
        assert load_text_lines(txt_path) == ["line one", "line two"]

    # packing & shifting
    ids, labels = pack_target_sequences([[5, 6, 7], []], seq_len=5, pad_token_id=0, eos_token_id=2)
    assert ids[0].tolist() == [5, 6, 7, 0, 0]
    assert labels[0].tolist() == [6, 7, 2, -100, -100]
    assert labels[1].tolist() == [-100, -100, -100, -100, -100]

    # advantages (grouped vs groupless, plus 1e-11 metagrad-scale rewards)
    rew = torch.tensor([1.0, 3.0, 10.0, 20.0])
    adv_g = compute_advantages(rew, group_size=2, groupless=False)
    assert torch.allclose(adv_g, torch.tensor([-1.0, 1.0, -1.0, 1.0]), atol=1e-5)
    adv_gl = compute_advantages(rew, group_size=2, groupless=True)
    assert abs(adv_gl.mean().item()) < 1e-6 and abs(adv_gl.std(unbiased=False).item() - 1.0) < 1e-5
    tiny_rew = torch.tensor([1e-11, 3e-11, -2e-11, 2e-11])
    adv_tiny = compute_advantages(tiny_rew, group_size=2, groupless=False)
    assert torch.allclose(adv_tiny, torch.tensor([-1.0, 1.0, -1.0, 1.0]), atol=1e-5)

    # inverse groups for cross_group_batching=False
    ig = partition_inverse_groups(12, group_size=4)
    assert [g.tolist() for g in ig] == [[0, 4, 8], [1, 5, 9], [2, 6, 10], [3, 7, 11]]

    # val batches
    vb = make_val_batches([[1, 2, 3, 4], [5, 6]], seq_len=4, microbatch_size=1, pad_token_id=0)
    assert len(vb) == 2 and vb[0]["labels"][0].tolist() == [2, 3, 4, -100]

    # build_target with `source` (torchure streaming source over local jsonl, no network)
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from torchure.dpg import build_target

    vocab = {"<eos>": 0, "hello": 1, "world": 2, "foo": 3, "bar": 4}
    tok = Tokenizer(WordLevel(vocab, unk_token="<eos>"))
    tok.pre_tokenizer = Whitespace()
    with tempfile.TemporaryDirectory() as tmp:
        src_path = Path(tmp) / "dclm_like.jsonl"
        lines = [json.dumps({"text": "hello world foo bar hello world foo bar"}) for _ in range(8)]
        src_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        m = _tiny_llama(tie_embeddings=True, seed=0)
        t_fn, t_batches = build_target(
            {
                "type": "val_language_modeling",
                "source": str(src_path),
                "eos_token": "<eos>",
                "seq_len": 6,
                "microbatch_size": 2,
                "max_examples": 4,
            },
            m,
            extract_params(m),
            tokenizer=tok,
            pad_token_id=0,
        )
        assert isinstance(t_fn, ValLMTarget)
        assert t_batches is not None and len(t_batches) == 2
        assert t_batches[0]["input_ids"].shape == (2, 6)
        assert t_batches[0]["labels"].shape == (2, 6)


def test_grpo_single_rank_end_to_end() -> None:
    prompts = [[1, 2, 3, 4], [5, 6, 7], [8, 9, 10, 11, 12], [13, 14, 15]]

    for cross_group, ppo_epochs, kl_coef, naive in [
        (True, 1, 0.0, False),
        (False, 2, 0.05, False),
        (True, 1, 0.0, True),
    ]:
        gen = _tiny_llama(tie_embeddings=True, seed=10)
        tgt = _tiny_llama(tie_embeddings=True, seed=11)
        init_p = extract_params(tgt)
        key = lm_head_param_key(tgt, init_p)
        target_fn = WeightPatternTarget(TARGET_67, init_p[key], strength=10.0)
        opt = FunctionalAdamW(lr=1e-3, eps_root=1e-9)
        engine = MetagradEngine(tgt, opt, microbatch_size=2, grad_accum_steps=2, pad_token_id=0)
        cfg = GRPOConfig(
            prompts_per_step=4,
            group_size=2,
            max_response_len=6,
            target_seq_len=6,
            temperature=1.0,
            rollout_batch_size=4,
            kv_cache=True,
            lr=1e-3,
            ppo_epochs=ppo_epochs,
            ppo_microbatch_size=4,
            kl_coef=kl_coef,
            cross_group_batching=cross_group,
            groupless_advantage=naive,
            naive_reward=naive,
            pad_token_id=0,
            eos_token_id=2,
            seed=77,
        )
        trainer = DPGTrainer(gen, engine, target_fn, cfg, target_init_params=init_p)
        before = {k: p.detach().clone() for k, p in gen.named_parameters()}
        m = trainer.train_step(prompts)
        assert torch.isfinite(torch.tensor(m.target_metric))
        assert torch.isfinite(torch.tensor(m.grad_norm))
        if not naive:
            assert m.reward_std > 0.0, "expected non-degenerate metagradient spread"
            moved = sum((p.detach() - before[k]).abs().sum().item() for k, p in gen.named_parameters())
            assert moved > 0.0, "generator parameters did not update"
        if kl_coef > 0.0:
            assert m.kl_loss >= -1e-6

        ev = trainer.eval_prompts(prompts[:2])
        assert "val/target_metric" in ev and "val/pixel_accuracy" in ev

    with tempfile.TemporaryDirectory() as tmp:
        ckpt = trainer.save_generator(tmp)
        assert ckpt.exists() and (Path(tmp) / "latest.json").exists()


def _dp_worker(rank: int, world_size: int, port: int, out_dir: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        mesh = Mesh({"dp": world_size})

        # 1. DP MetagradEngine parity (M=1 and M=2) against 1-rank reference
        torch.manual_seed(21)
        ids = torch.randint(1, 48, (8, 8))
        labels = torch.randint(1, 48, (8, 8))
        val_batches = [
            {"input_ids": torch.randint(1, 48, (2, 8)), "labels": torch.randint(1, 48, (2, 8))},
            {"input_ids": torch.randint(1, 48, (2, 8)), "labels": torch.randint(1, 48, (2, 8))},
        ]
        for accum in (2, 1):  # accum=2 -> M=1 (mb=2*2*2=8), accum=1 -> M=2 (mb=2*1*2=4)
            model = _tiny_llama(tie_embeddings=True, seed=33)
            init_p = extract_params(model)
            opt = FunctionalAdamW(lr=2e-3, eps_root=1e-9)
            target_fn = ValLMTarget(pad_token_id=0)
            dp_engine = MetagradEngine(
                model, opt, microbatch_size=2, grad_accum_steps=accum,
                pad_token_id=0, mesh=mesh, dp_axis="dp",
            )
            dp_res = dp_engine.run(
                ids, labels, target_fn, target_batches=val_batches,
                init_params=init_p, shuffle=True, seed=99,
            )
            if rank == 0:
                ref_engine = MetagradEngine(
                    model, opt, microbatch_size=2, grad_accum_steps=accum * world_size,
                    pad_token_id=0,
                )
                ref_res = ref_engine.run(
                    ids, labels, target_fn, target_batches=val_batches,
                    init_params=init_p, shuffle=True, seed=99,
                )
                assert abs(dp_res.target_metric - ref_res.target_metric) < 1e-5
                assert torch.allclose(dp_res.metagrads, ref_res.metagrads, atol=2e-5, rtol=5e-3), (
                    f"dp parity failed (accum={accum}): max diff "
                    f"{(dp_res.metagrads - ref_res.metagrads).abs().max().item()}"
                )

        # 2. DP DPGTrainer runs cleanly and keeps generator weights identical across ranks
        gen = _tiny_llama(tie_embeddings=True, seed=40)
        tgt = _tiny_llama(tie_embeddings=True, seed=41)
        init_p = extract_params(tgt)
        opt = FunctionalAdamW(lr=2e-3, eps_root=1e-9)
        dp_engine = MetagradEngine(
            tgt, opt, microbatch_size=2, grad_accum_steps=2,
            pad_token_id=0, mesh=mesh, dp_axis="dp",
        )
        cfg = GRPOConfig(
            prompts_per_step=4,
            group_size=2,
            max_response_len=6,
            target_seq_len=6,
            rollout_batch_size=4,
            kv_cache=True,
            lr=1e-3,
            ppo_epochs=1,
            ppo_microbatch_size=2,
            pad_token_id=0,
            eos_token_id=2,
            seed=123,
        )
        trainer = DPGTrainer(
            gen, dp_engine, L2NormTarget(), cfg,
            target_init_params=init_p, mesh=mesh, dp_axis="dp",
        )
        prompts = [[1, 2, 3], [4, 5, 6, 7], [8, 9, 10], [11, 12, 13, 14]]
        m = trainer.train_step(prompts)
        assert torch.isfinite(torch.tensor(m.target_metric))
        torch.save({k: p.detach().cpu() for k, p in gen.named_parameters()}, Path(out_dir) / f"r{rank}.pt")
    finally:
        dist.destroy_process_group()


def test_dp_metagrad_and_grpo_parity(port: int) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        mp.spawn(_dp_worker, args=(2, port, tmp), nprocs=2, join=True)
        sd0 = torch.load(Path(tmp) / "r0.pt", weights_only=True)
        sd1 = torch.load(Path(tmp) / "r1.pt", weights_only=True)
        for k in sd0:
            assert torch.allclose(sd0[k], sd1[k], atol=1e-6, rtol=1e-5), f"rank drift on {k}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port-base", type=int, default=29930 + (os.getpid() % 200))
    args = parser.parse_args()

    tests = [
        ("functional_optim_parity", test_functional_optim_parity),
        ("metagrad_exactness_m1_and_multi_step", test_metagrad_exactness_m1_and_multi_step),
        ("targets_and_directional_improvement", test_targets_and_directional_improvement),
        ("prompts_and_packing", test_prompts_and_packing),
        ("grpo_single_rank_end_to_end", test_grpo_single_rank_end_to_end),
        ("dp_metagrad_and_grpo_parity", lambda: test_dp_metagrad_and_grpo_parity(args.port_base)),
    ]
    failed = []
    for name, fn in tests:
        try:
            fn()
            print(f"[{name}] PASS", flush=True)
        except Exception as e:  # noqa: BLE001
            import traceback
            print(f"[{name}] FAIL: {type(e).__name__}: {e}", flush=True)
            traceback.print_exc()
            failed.append(name)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
