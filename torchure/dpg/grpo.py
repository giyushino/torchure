"""
minimal data-parallel GRPO trainer for Dataset Policy Gradients.

replaces the paper's verl + Ray + XML-RPC + JAX-server stack with a single
PyTorch / torchrun loop built directly on torchure:

  1. each DP rank takes its slice of prompts and generates `group_size`
     rollouts per prompt via torchure's KV-cached decoder.
  2. all ranks all-gather the tokenized synthetic sequences and score them
     together through `MetagradEngine` (either all together with
     `cross_group_batching=True`, or split into `group_size` disjoint
     inverse-groups when `cross_group_batching=False`).
  3. each rank computes group-normalized (or batch-normalized for the naive
     baseline) advantages and performs a clipped GRPO / PPO policy update on
     the generator with torchure's DDP.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
import json
from pathlib import Path
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchure.core.collective import MeshLike, all_gather, all_reduce
from torchure.core.grad_helper import clip_grad_norm
from torchure.dpg.metagrad import (
    MetagradEngine,
    MetagradResult,
    TargetBatchFn,
    TargetFn,
    extract_params,
)
from torchure.dpg.optim import OptState, ParamDict
from torchure.inference.chat import generate_ids
from torchure.parallelism.data_parallel import DDP


@dataclass
class GRPOConfig:
    """hyperparameters for the outer GRPO loop."""

    prompts_per_step: int = 16
    group_size: int = 4
    max_response_len: int = 128
    target_seq_len: int = 128
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    rollout_batch_size: int = 32
    kv_cache: bool = True

    lr: float = 1e-6
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    ppo_epochs: int = 1
    ppo_microbatch_size: int = 4
    clip_eps: float = 0.2
    kl_coef: float = 0.0

    cross_group_batching: bool = True
    groupless_advantage: bool = False
    naive_reward: bool = False
    normalize_metagrads: bool = False
    # divide each rollout's reward by its target token count. the inner loss
    # sums tokens as pretraining does, so a raw metagradient grows with
    # length; per token, GRPO can't win by just writing longer (or shorter)
    per_token_reward: bool = False
    inner_shuffle: bool = True
    # control: advantages from seeded gaussian noise, not the metagradient.
    # scoring still runs, so the logged reward and the timing match a real run
    random_reward: bool = False

    stop_ids: tuple[int, ...] = ()
    pad_token_id: int = 0
    eos_token_id: int | None = None
    seed: int = 42


@dataclass
class StepMetrics:
    step: int
    target_metric: float
    reward_mean: float
    reward_std: float
    reward_min: float
    reward_max: float
    pg_loss: float
    kl_loss: float
    grad_norm: float
    mean_response_len: float
    rollout_sec: float
    metagrad_sec: float
    update_sec: float
    target_theta0: float | None = None
    inner_losses: list[float] = field(default_factory=list)
    target_extras: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, float | int]:
        out: dict[str, float | int] = {
            "step": self.step,
            "target_metric/value": self.target_metric,
            "reward/mean": self.reward_mean,
            "reward/std": self.reward_std,
            "reward/min": self.reward_min,
            "reward/max": self.reward_max,
            "policy/pg_loss": self.pg_loss,
            "policy/kl_loss": self.kl_loss,
            "policy/grad_norm": self.grad_norm,
            "rollout/mean_len": self.mean_response_len,
            "time/rollout_sec": self.rollout_sec,
            "time/metagrad_sec": self.metagrad_sec,
            "time/update_sec": self.update_sec,
        }
        if self.target_theta0 is not None:
            out["target_metric/theta0"] = self.target_theta0
            out["target_metric/delta"] = self.target_metric - self.target_theta0
        if self.inner_losses:
            out["inner/loss_start"] = self.inner_losses[0]
            out["inner/loss_end"] = self.inner_losses[-1]
        for k, v in self.target_extras.items():
            out[f"target_metric/{k}"] = v
        return out


def pack_target_sequences(
    sequences: Sequence[Sequence[int]],
    seq_len: int,
    pad_token_id: int,
    eos_token_id: int | None = None,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    turn variable-length synthetic completions into fixed `(N, seq_len)`
    `(input_ids, labels)` pairs for the inner target model.

    follows the paper's `custom_metagrad_reward.py`: labels are shifted left
    by one token, with the final position predicting `eos_token_id` (if given)
    and padded positions masked to `ignore_index`.
    """
    n = len(sequences)
    ids = torch.full((n, seq_len), pad_token_id, dtype=torch.long)
    labels = torch.full((n, seq_len), ignore_index, dtype=torch.long)
    for i, seq in enumerate(sequences):
        toks = list(seq)[:seq_len]
        if not toks:
            continue
        length = len(toks)
        ids[i, :length] = torch.tensor(toks, dtype=torch.long)
        if length > 1:
            labels[i, : length - 1] = torch.tensor(toks[1:], dtype=torch.long)
        if eos_token_id is not None:
            labels[i, length - 1] = eos_token_id
    return ids, labels


def compute_advantages(
    rewards: torch.Tensor,
    group_size: int,
    *,
    groupless: bool = False,
    eps: float = 1e-20,
) -> torch.Tensor:
    """
    GRPO advantages: normalize within each prompt's `group_size` rollouts, or
    globally across the batch when `groupless=True` (the paper's naive baseline).

    computed in float64 with a tiny eps because metagradient rewards can have
    std ~1e-9..1e-12 (especially once AdamW updates saturate); a standard 1e-8
    RL epsilon would zero out valid gradient signal.
    """
    r = rewards.double()
    if groupless:
        std = r.std(unbiased=False)
        if std.item() <= eps:
            return torch.zeros_like(rewards, dtype=torch.float32)
        return ((r - r.mean()) / (std + eps)).float()

    assert r.numel() % group_size == 0, (
        f"rewards length {r.numel()} must be divisible by group_size={group_size}"
    )
    grouped = r.view(-1, group_size)
    mean = grouped.mean(dim=-1, keepdim=True)
    std = grouped.std(dim=-1, unbiased=False, keepdim=True)
    adv = torch.where(std > eps, (grouped - mean) / (std + eps), torch.zeros_like(grouped))
    return adv.reshape_as(rewards).float()


def _response_log_probs(
    model: nn.Module,
    prompt_ids: Sequence[Sequence[int]],
    response_ids: Sequence[Sequence[int]],
    pad_token_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    per-token log-probabilities for generated completions.

    returns `(log_probs, resp_mask)` of shape `(B, T - 1)`, where `resp_mask`
    is True exactly on the next-token predictions corresponding to `response_ids`.
    """
    seqs = [list(p) + list(r) for p, r in zip(prompt_ids, response_ids, strict=True)]
    max_len = max(len(s) for s in seqs)
    # need at least 2 tokens for a next-token prediction
    max_len = max(max_len, 2)
    bsz = len(seqs)

    ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long, device=device)
    attn_mask = torch.zeros((bsz, max_len), dtype=torch.bool, device=device)
    resp_mask = torch.zeros((bsz, max_len - 1), dtype=torch.bool, device=device)

    for i, (p, r, s) in enumerate(zip(prompt_ids, response_ids, seqs, strict=True)):
        n = len(s)
        ids[i, :n] = torch.tensor(s, dtype=torch.long, device=device)
        attn_mask[i, :n] = True
        p_len = len(p)
        r_len = len(r)
        if r_len > 0:
            # position (p_len - 1) predicts r[0], ..., (p_len + r_len - 2) predicts r[-1]
            resp_mask[i, p_len - 1 : p_len + r_len - 1] = True

    use_mask = None if attn_mask.all() else attn_mask
    cuda = device.type == "cuda"
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
        logits = model(ids, attention_mask=use_mask)

    shift_logits = logits[:, :-1, :].float()
    shift_targets = ids[:, 1:]
    # per-token log p(y_t | x_<=t) = -CE
    nll = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        shift_targets.reshape(-1),
        reduction="none",
    ).reshape(bsz, max_len - 1)
    log_probs = -nll
    return log_probs, resp_mask


def partition_inverse_groups(
    global_n: int, group_size: int
) -> list[torch.Tensor]:
    """
    split `[0 .. global_n)` (arranged as `num_prompts` contiguous blocks of
    `group_size`) into `group_size` disjoint inverse-groups, each holding
    exactly one rollout per prompt. matches `cross_group_batching=False`.
    """
    assert global_n % group_size == 0
    return [torch.arange(g, global_n, group_size, dtype=torch.long) for g in range(group_size)]


class DPGTrainer:
    """
    single-process or multi-GPU (DP) Dataset Policy Gradients trainer.

    owns the generator policy (wrapped in torchure DDP if `dp_size > 1`),
    an optional frozen reference copy when `kl_coef > 0`, and delegates reward
    scoring to a `MetagradEngine`.
    """

    def __init__(
        self,
        generator: nn.Module,
        metagrad_engine: MetagradEngine,
        target_fn: TargetFn | TargetBatchFn,
        cfg: GRPOConfig,
        *,
        target_batches: list[dict[str, torch.Tensor]] | None = None,
        target_init_params: ParamDict | None = None,
        target_init_state: OptState | None = None,
        ref_params: ParamDict | None = None,
        generator_tokenizer=None,
        target_tokenizer=None,
        mesh: MeshLike | None = None,
        dp_axis: str = "dp",
    ):
        self.generator = generator
        self.engine = metagrad_engine
        self.target_fn = target_fn
        self.target_batches = target_batches
        self.cfg = cfg
        self.gen_tokenizer = generator_tokenizer
        self.tgt_tokenizer = target_tokenizer
        self.mesh = mesh
        self.dp_axis = dp_axis
        self.dp_size = 1 if mesh is None else mesh.size(dp_axis)
        self.dp_rank = 0 if mesh is None else mesh.coordinate(dp_axis)
        self.device = next(generator.parameters()).device

        assert cfg.prompts_per_step % self.dp_size == 0, (
            f"prompts_per_step={cfg.prompts_per_step} must divide dp_size={self.dp_size}"
        )

        # keep a frozen copy of target initial weights on CPU/device so every
        # GRPO step starts target training from the exact same theta_0
        self.target_init_params = (
            extract_params(metagrad_engine.model, dtype=metagrad_engine.dtype)
            if target_init_params is None
            else target_init_params
        )

        # e.g. a pretraining checkpoint's adamw moments (warm_start.py); None = fresh
        self.target_init_state = target_init_state

        # wrap generator in torchure DDP for multi-rank runs
        self.ddp = DDP(generator, mesh, dp_axis) if (mesh is not None and self.dp_size > 1) else None

        # reference params only needed if KL penalty is active
        self.ref_params: ParamDict | None = None
        if cfg.kl_coef > 0.0:
            self.ref_params = (
                {k: p.detach().clone() for k, p in generator.named_parameters()}
                if ref_params is None
                else {k: v.detach().to(device=self.device).clone() for k, v in ref_params.items()}
            )

        self.optimizer = torch.optim.AdamW(
            generator.parameters(),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
            betas=(0.9, 0.999),
        )
        self.step_count = 0

    def _reencode_for_target(
        self, response_ids: list[list[int]]
    ) -> list[list[int]]:
        """if generator and target use different tokenizers, decode then re-encode."""
        if (
            self.gen_tokenizer is None
            or self.tgt_tokenizer is None
            or self.gen_tokenizer is self.tgt_tokenizer
        ):
            return response_ids
        out: list[list[int]] = []
        for ids in response_ids:
            text = self.gen_tokenizer.decode(ids, skip_special_tokens=True)
            enc = self.tgt_tokenizer.encode(text, add_special_tokens=False)
            out.append(enc.ids if hasattr(enc, "ids") else list(enc))
        return out

    def _generate_rollouts(
        self, local_prompts: Sequence[Sequence[int]], *, seed: int
    ) -> tuple[list[list[int]], list[list[int]]]:
        """generate `group_size` completions for each local prompt."""
        cfg = self.cfg
        expanded_prompts: list[list[int]] = []
        for p in local_prompts:
            p_list = list(p)
            for _ in range(cfg.group_size):
                expanded_prompts.append(p_list)

        was_training = self.generator.training
        prev_ckpt = getattr(self.generator, "activation_checkpointing", False)
        self.generator.eval()
        if hasattr(self.generator, "activation_checkpointing"):
            self.generator.activation_checkpointing = False

        gen = torch.Generator(device=self.device).manual_seed(seed)
        responses: list[list[int]] = []
        try:
            for start in range(0, len(expanded_prompts), cfg.rollout_batch_size):
                chunk = expanded_prompts[start : start + cfg.rollout_batch_size]
                out = generate_ids(
                    self.generator,
                    chunk,
                    cfg.max_response_len,
                    temperature=cfg.temperature,
                    top_k=cfg.top_k,
                    top_p=cfg.top_p,
                    stop_ids=cfg.stop_ids,
                    kv_cache=cfg.kv_cache,
                    pad_id=cfg.pad_token_id,
                    generator=gen,
                )
                responses.extend(out)
        finally:
            if hasattr(self.generator, "activation_checkpointing"):
                self.generator.activation_checkpointing = prev_ckpt
            if was_training:
                self.generator.train()

        return expanded_prompts, responses

    def _score_rollouts(
        self,
        local_responses: list[list[int]],
        *,
        step: int,
        eval_only: bool = False,
        local_suffixes: list[list[int]] | None = None,
    ) -> tuple[torch.Tensor, MetagradResult]:
        """
        all-gather synthetic sequences across DP ranks and score them via the
        inner metagradient engine. returns `(global_rewards, summary_result)`.
        """
        cfg = self.cfg
        # a chat stop token ends the turn, not the document: the target trains
        # on `text <eos>` the way pretraining rows are delimited
        stops = set(cfg.stop_ids)
        trimmed = []
        for r in local_responses:
            r = list(r)
            while r and r[-1] in stops:
                r.pop()
            trimmed.append(r)
        target_seqs = self._reencode_for_target(trimmed)
        if local_suffixes is not None:
            # target-tokenizer ids appended after each rollout, e.g. the source
            # chunk a rephrase is trained next to; the target sees the sequence
            # the student will actually train on
            target_seqs = [list(t) + list(s) for t, s in zip(target_seqs, local_suffixes, strict=True)]
        local_ids, local_labels = pack_target_sequences(
            target_seqs,
            seq_len=cfg.target_seq_len,
            pad_token_id=cfg.pad_token_id,
            eos_token_id=cfg.eos_token_id,
        )
        local_ids = local_ids.to(self.device)
        local_labels = local_labels.to(self.device)

        if self.mesh is not None and self.dp_size > 1:
            global_ids = all_gather(local_ids, self.mesh, self.dp_axis, gather_dim=0)
            global_labels = all_gather(local_labels, self.mesh, self.dp_axis, gather_dim=0)
        else:
            global_ids, global_labels = local_ids, local_labels

        naive = cfg.naive_reward or eval_only

        if cfg.cross_group_batching or naive or cfg.group_size == 1:
            res = self.engine.run(
                global_ids,
                global_labels,
                self.target_fn,
                target_batches=self.target_batches,
                init_params=self.target_init_params,
                init_state=self.target_init_state,
                shuffle=cfg.inner_shuffle,
                seed=cfg.seed + step,
                naive=naive,
                normalize_metagrads=cfg.normalize_metagrads,
            )
            return self._per_token(res.metagrads, global_labels, naive), res

        # cross_group_batching=False: score each inverse-group (1 rollout/prompt) independently
        global_n = int(global_ids.size(0))
        groups = partition_inverse_groups(global_n, cfg.group_size)
        rewards = torch.zeros(global_n, dtype=torch.float32, device=self.device)
        target_vals: list[float] = []
        last_res: MetagradResult | None = None
        for g_idx, idx in enumerate(groups):
            idx_dev = idx.to(self.device)
            res = self.engine.run(
                global_ids[idx_dev],
                global_labels[idx_dev],
                self.target_fn,
                target_batches=self.target_batches,
                init_params=self.target_init_params,
                init_state=self.target_init_state,
                shuffle=cfg.inner_shuffle,
                seed=cfg.seed + step * 1009 + g_idx,
                naive=False,
                normalize_metagrads=cfg.normalize_metagrads,
            )
            rewards[idx_dev] = res.metagrads.to(rewards.dtype)
            target_vals.append(res.target_metric)
            last_res = res

        assert last_res is not None
        summary = MetagradResult(
            metagrads=rewards,
            target_metric=sum(target_vals) / len(target_vals),
            inner_losses=last_res.inner_losses,
            final_params=last_res.final_params,
            metrics=last_res.metrics,
        )
        return self._per_token(rewards, global_labels, False), summary

    def _per_token(self, rewards: torch.Tensor, labels: torch.Tensor, naive: bool) -> torch.Tensor:
        if not self.cfg.per_token_reward or naive:
            return rewards
        valid = (labels != -100) & (labels != self.engine.pad_token_id)
        return rewards / valid.sum(dim=-1).clamp_min(1).to(rewards.dtype)

    def _compute_ref_log_probs(
        self,
        prompts: list[list[int]],
        responses: list[list[int]],
    ) -> list[torch.Tensor]:
        """per-microbatch frozen reference log-probs (called only if kl_coef > 0)."""
        assert self.ref_params is not None
        # swap parameters temporarily without duplicating the module
        saved = {k: p.data for k, p in self.generator.named_parameters()}
        for k, p in self.generator.named_parameters():
            p.data = self.ref_params[k]
        ref_lps: list[torch.Tensor] = []
        was_training = self.generator.training
        self.generator.eval()
        try:
            with torch.no_grad():
                mb = self.cfg.ppo_microbatch_size
                for start in range(0, len(prompts), mb):
                    lp, _ = _response_log_probs(
                        self.generator,
                        prompts[start : start + mb],
                        responses[start : start + mb],
                        self.cfg.pad_token_id,
                        self.device,
                    )
                    ref_lps.append(lp.detach())
        finally:
            for k, p in self.generator.named_parameters():
                p.data = saved[k]
            if was_training:
                self.generator.train()
        return ref_lps

    def _grpo_update(
        self,
        local_prompts: list[list[int]],
        local_responses: list[list[int]],
        local_advantages: torch.Tensor,
    ) -> tuple[float, float, float]:
        """run `ppo_epochs` of clipped GRPO updates on this rank's rollouts."""
        cfg = self.cfg
        n_local = len(local_prompts)
        mb = cfg.ppo_microbatch_size
        slices = [(s, min(s + mb, n_local)) for s in range(0, n_local, mb)]

        # snapshot old log-probs once if running multiple PPO epochs
        old_lps: list[torch.Tensor] | None = None
        if cfg.ppo_epochs > 1:
            was_training = self.generator.training
            self.generator.eval()
            with torch.no_grad():
                old_lps = [
                    _response_log_probs(
                        self.generator,
                        local_prompts[s:e],
                        local_responses[s:e],
                        cfg.pad_token_id,
                        self.device,
                    )[0].detach()
                    for s, e in slices
                ]
            if was_training:
                self.generator.train()

        ref_lps = (
            self._compute_ref_log_probs(local_prompts, local_responses)
            if cfg.kl_coef > 0.0
            else None
        )

        # global count of generated tokens so every DP rank weights tokens identically
        local_tok_count = sum(len(r) for r in local_responses)
        tok_count_t = torch.tensor(
            float(local_tok_count), dtype=torch.float32, device=self.device
        )
        if self.mesh is not None and self.dp_size > 1:
            all_reduce(tok_count_t, self.mesh, self.dp_axis, op="sum")
        global_tok_count = max(float(tok_count_t.item()), 1.0)
        # DDP averages grads by 1/dp_size, so scale local sum by dp_size / global_tok_count
        loss_scale = self.dp_size / global_tok_count

        self.generator.train()
        last_pg = 0.0
        last_kl = 0.0
        last_gnorm = 0.0

        for _epoch in range(cfg.ppo_epochs):
            self.optimizer.zero_grad(set_to_none=True)
            pg_sum = 0.0
            kl_sum = 0.0

            for mb_idx, (s, e) in enumerate(slices):
                is_last = mb_idx == len(slices) - 1
                if self.ddp is not None:
                    self.ddp.requires_sync = is_last

                lp, resp_mask = _response_log_probs(
                    self.generator,
                    local_prompts[s:e],
                    local_responses[s:e],
                    cfg.pad_token_id,
                    self.device,
                )
                old_lp = lp.detach() if old_lps is None else old_lps[mb_idx]
                adv = local_advantages[s:e].to(device=self.device, dtype=torch.float32)[:, None]

                log_ratio = (lp - old_lp).clamp(-20.0, 20.0)
                ratio = torch.exp(log_ratio)
                surr1 = ratio * adv
                surr2 = ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv
                pg_tok = -torch.minimum(surr1, surr2)

                mask_f = resp_mask.to(torch.float32)
                pg_loss_mb = (pg_tok * mask_f).sum() * loss_scale

                if ref_lps is not None:
                    diff = (ref_lps[mb_idx] - lp).clamp(-20.0, 20.0)
                    kl_tok = torch.exp(diff) - diff - 1.0
                    kl_loss_mb = (kl_tok * mask_f).sum() * loss_scale
                    total_loss = pg_loss_mb + cfg.kl_coef * kl_loss_mb
                    kl_sum += float(kl_loss_mb.detach().item()) / self.dp_size
                else:
                    total_loss = pg_loss_mb

                pg_sum += float(pg_loss_mb.detach().item()) / self.dp_size
                total_loss.backward()

            if self.ddp is not None:
                self.ddp.sync()

            gnorm = clip_grad_norm(self.generator.parameters(), self.mesh, cfg.grad_clip)
            self.optimizer.step()
            last_pg = pg_sum
            last_kl = kl_sum
            last_gnorm = float(gnorm.item()) if isinstance(gnorm, torch.Tensor) else float(gnorm)

        return last_pg, last_kl, last_gnorm

    def train_step(
        self,
        batch_prompt_ids: Sequence[Sequence[int]],
        batch_suffix_ids: Sequence[Sequence[int]] | None = None,
    ) -> StepMetrics:
        """
        execute one full GRPO step: rollout -> metagradient -> policy update.
        `batch_suffix_ids` (one per prompt, target tokenizer) is appended to
        every rollout of that prompt before scoring; the policy loss still
        covers only the generated tokens.
        """
        cfg = self.cfg
        assert len(batch_prompt_ids) == cfg.prompts_per_step, (
            f"expected {cfg.prompts_per_step} prompts, got {len(batch_prompt_ids)}"
        )
        step = self.step_count
        per_rank = cfg.prompts_per_step // self.dp_size
        p_start = self.dp_rank * per_rank
        local_prompt_slice = batch_prompt_ids[p_start : p_start + per_rank]

        # 1. rollout generation
        t0 = time.perf_counter()
        local_prompts, local_responses = self._generate_rollouts(
            local_prompt_slice, seed=cfg.seed + step * 997 + self.dp_rank
        )
        rollout_sec = time.perf_counter() - t0

        # 2. inner metagradient scoring
        t1 = time.perf_counter()
        local_suffixes = None
        if batch_suffix_ids is not None:
            local_suffixes = [list(batch_suffix_ids[p_start + i // cfg.group_size])
                              for i in range(len(local_responses))]
        global_rewards, mg_res = self._score_rollouts(local_responses, step=step,
                                                      local_suffixes=local_suffixes)
        # baseline target at theta_0 on the same target_batches so delta cancels
        # resampled-slice variance (one cheap no-grad eval)
        p0 = self.target_init_params
        if next(iter(p0.values())).device != self.engine.device:
            p0 = {k: v.to(device=self.engine.device, dtype=self.engine.dtype) for k, v in p0.items()}
        target_theta0, _, _ = self.engine._eval_target(
            p0, self.target_fn, self.target_batches, need_grad=False
        )
        metagrad_sec = time.perf_counter() - t1

        # 3. advantage computation & GRPO update
        t2 = time.perf_counter()
        adv_rewards = global_rewards
        if cfg.random_reward:
            # same seed on every rank, so ranks agree on the global advantages
            g = torch.Generator().manual_seed(cfg.seed * 100_003 + step)
            adv_rewards = torch.randn(global_rewards.shape, generator=g, dtype=torch.float64).to(global_rewards.device)
        global_adv = compute_advantages(
            adv_rewards, cfg.group_size, groupless=cfg.groupless_advantage
        )
        local_n = len(local_responses)
        r_start = self.dp_rank * local_n
        local_adv = global_adv[r_start : r_start + local_n]

        pg_loss, kl_loss, grad_norm = self._grpo_update(
            local_prompts, local_responses, local_adv
        )
        update_sec = time.perf_counter() - t2
        self.step_count += 1

        mean_len = sum(len(r) for r in local_responses) / max(len(local_responses), 1)
        return StepMetrics(
            step=step,
            target_metric=mg_res.target_metric,
            reward_mean=float(global_rewards.mean().item()),
            reward_std=float(global_rewards.std(unbiased=False).item()),
            reward_min=float(global_rewards.min().item()),
            reward_max=float(global_rewards.max().item()),
            pg_loss=pg_loss,
            kl_loss=kl_loss,
            grad_norm=grad_norm,
            mean_response_len=mean_len,
            rollout_sec=rollout_sec,
            metagrad_sec=metagrad_sec,
            update_sec=update_sec,
            target_theta0=target_theta0,
            inner_losses=mg_res.inner_losses,
            target_extras=mg_res.metrics,
        )

    @torch.no_grad()
    def eval_prompts(
        self, val_prompt_ids: Sequence[Sequence[int]], *, step: int | None = None
    ) -> dict[str, float]:
        """evaluate generator on held-out prompts (primal target metric only, no VJP)."""
        cfg = self.cfg
        n = len(val_prompt_ids)
        assert n % self.dp_size == 0, f"val prompts ({n}) must divide dp_size={self.dp_size}"
        per_rank = n // self.dp_size
        local_slice = val_prompt_ids[self.dp_rank * per_rank : (self.dp_rank + 1) * per_rank]
        step_id = self.step_count if step is None else step
        _, local_responses = self._generate_rollouts(
            local_slice, seed=cfg.seed + 10_000 + step_id * 997 + self.dp_rank
        )
        _, res = self._score_rollouts(local_responses, step=step_id, eval_only=True)
        out = {"val/target_metric": res.target_metric}
        for k, v in res.metrics.items():
            out[f"val/{k}"] = v
        return out

    def save_generator(self, out_dir: str | Path) -> Path:
        """save generator weights on rank 0."""
        out_path = Path(out_dir)
        if self.dp_rank == 0:
            out_path.mkdir(parents=True, exist_ok=True)
            ckpt = out_path / f"generator_step_{self.step_count}.pt"
            torch.save(
                {
                    "step": self.step_count,
                    "model": self.generator.state_dict(),
                    "optimizer": self.optimizer.state_dict(),
                },
                ckpt,
            )
            with open(out_path / "latest.json", "w", encoding="utf-8") as f:
                json.dump({"step": self.step_count, "path": ckpt.name}, f)
            return ckpt
        return out_path / f"generator_step_{self.step_count}.pt"
