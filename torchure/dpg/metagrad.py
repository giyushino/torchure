"""
memory-efficient inner metagradient engine in plain PyTorch.

given a target LM starting at params theta_0, a batch of synthetic sequences
with implicit per-example weights w = 1, and a differentiable target metric
J(theta_M) (higher = better), this computes the exact metagradient:

    r_i = d J(theta_M) / d w_i

without materializing per-example gradients or keeping all M inner steps'
autograd graphs in GPU memory:

  1. forward pass (M inner optimizer steps): run step t = 0 .. M-1, saving
     (theta_t, opt_state_t) to cpu pinned ram (or gpu / disk) when M > 1.
  2. target gradient: evaluate J(theta_M) and compute g_theta_M = dJ/dtheta_M.
  3. reverse pass (t = M-1 down to 0):
       - optimizer VJP: (g_theta, g_s) -> (v_t = dJ/dg_bar_t, g_theta_dir, g_s_dir)
       - per-example metagradients via forward-mode JVP:
           r_i += (1 / N_t) * JVP_{theta_t}(ell_i(theta_t), v_t)
       - HVP (only when t > 0): accumulate H_t v_t over microbatches and add
         into g_theta_dir.

when M == 1 (the LAMBADA and UUID setups in the paper), step 3 skips both
checkpointing and the HVP completely, and reuses g_bar_0 from step 1.

attention runs under SDPBackend.MATH and loss uses plain F.cross_entropy
because Flash/cuDNN SDPA and Triton fused CE do not support JVP or double
backward. inner params stay in fp32 (default) because per-example metagrads
are ~1e-9 in magnitude and get swamped by bf16 rounding.

multi-GPU runs use explicit data parallelism over microbatches: each rank
computes local grads / HVPs / per-example JVPs and reduces via core/collective.
"""

from contextlib import contextmanager
from dataclasses import dataclass, field
import os
from pathlib import Path
import tempfile
from typing import Callable, Iterator, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, grad, jvp
from torch.nn.attention import SDPBackend, sdpa_kernel

from torchure.core.collective import MeshLike, all_reduce
from torchure.dpg.optim import (
    FunctionalOptimizer,
    OptState,
    ParamDict,
    opt_step_vjp,
    tree_add,
    zero_state_like,
)

StoreBackend = Literal["cpu", "gpu", "disk"]
TargetFn = Callable[[ParamDict, dict[str, torch.Tensor], nn.Module], torch.Tensor]
TargetBatchFn = Callable[
    [ParamDict, dict[str, torch.Tensor], nn.Module, dict[str, torch.Tensor]],
    torch.Tensor,
]


def lm_head_param_key(model: nn.Module, params: ParamDict) -> str:
    """
    key in `params` corresponding to `model.lm_head.weight`.

    with tied embeddings (llama3 1B, qwen3), `named_parameters()` deduplicates
    the shared tensor under `token_emb.weight`, so `lm_head.weight` is absent.
    """
    if "lm_head.weight" in params:
        return "lm_head.weight"
    target = model.lm_head.weight
    for name, p in model.named_parameters():
        if p is target and name in params:
            return name
    raise KeyError("could not locate lm_head.weight in model parameters")


def extract_params(model: nn.Module, dtype: torch.dtype | None = torch.float32) -> ParamDict:
    """detached clone of a model's unique parameters, cast to `dtype` if given."""
    out: ParamDict = {}
    for k, p in model.named_parameters():
        t = p.detach()
        out[k] = t.to(dtype=dtype).clone() if dtype is not None else t.clone()
    return out


def extract_buffers(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: b.detach() for k, b in model.named_buffers()}


@contextmanager
def _bind_params(model: nn.Module, params: ParamDict) -> Iterator[None]:
    """
    temporarily bind `params` onto `model` across BOTH forward and backward.

    `torch.func.functional_call` restores the module's original parameters on
    exit, so if activation checkpointing recomputes a block during a later
    `torch.autograd.grad()`, it would read stale `theta_0` weights. keeping
    this context open around both forward and backward avoids that bug and
    preserves tied weights (every alias gets the same tensor from `params`).
    """
    # map original parameter object identity -> canonical key in `params`
    id_to_key = {id(p): k for k, p in model.named_parameters() if k in params}
    saved: list[tuple[nn.Module, str, nn.Parameter | None]] = []
    for mod in model.modules():
        for attr, orig in list(mod._parameters.items()):
            if orig is not None and id(orig) in id_to_key:
                saved.append((mod, attr, orig))
                mod._parameters[attr] = params[id_to_key[id(orig)]]  # type: ignore[assignment]
    try:
        yield
    finally:
        for mod, attr, orig in saved:
            mod._parameters[attr] = orig


def _lm_loss_from_logits(
    logits: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor | None = None,
    pad_token_id: int | None = None,
    *,
    ignore_index: int = -100,
    normalize_by_valid: bool = False,
    reduce: bool = True,
) -> torch.Tensor:
    vocab = logits.size(-1)
    # cross_entropy needs valid indices; remap ignored positions to 0 then zero them
    mask = labels != ignore_index
    if pad_token_id is not None:
        mask = mask & (labels != pad_token_id)
    safe_labels = torch.where(mask, labels, torch.zeros_like(labels))

    logits_calc = logits if logits.dtype == torch.float64 else logits.float()
    tok_loss = F.cross_entropy(
        logits_calc.reshape(-1, vocab),
        safe_labels.reshape(-1),
        reduction="none",
    ).reshape_as(labels)
    tok_loss = tok_loss * mask.to(tok_loss.dtype)

    if normalize_by_valid:
        denom = mask.sum(dim=-1).clamp_min(1).to(tok_loss.dtype)
        ex_loss = tok_loss.sum(dim=-1) / denom
    else:
        ex_loss = tok_loss.mean(dim=-1)

    if weights is not None:
        ex_loss = ex_loss * weights.to(ex_loss.dtype)
    return ex_loss.mean() if reduce else ex_loss


def weighted_lm_loss(
    model: nn.Module,
    params: ParamDict,
    buffers: dict[str, torch.Tensor],
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor | None = None,
    pad_token_id: int | None = None,
    *,
    ignore_index: int = -100,
    normalize_by_valid: bool = False,
    reduce: bool = True,
    use_bound_params: bool = False,
) -> torch.Tensor:
    """
    causal LM cross-entropy with per-example weights.

    matches the paper's `compute_weighted_loss`: per-token CE is masked on pad
    and ignore_index tokens, averaged across the sequence (or valid tokens if
    `normalize_by_valid=True`), then multiplied by `weights`.
    """
    with sdpa_kernel(SDPBackend.MATH):
        # if `_bind_params` already bound `params` onto `model`, call `model`
        # directly so activation checkpointing recomputes with the same tensors
        already_bound = use_bound_params or (
            bool(params)
            and any(p is params[k] for k, p in model.named_parameters() if k in params)
        )
        if already_bound:
            logits = model(input_ids)
        else:
            logits = functional_call(model, (params, buffers), (input_ids,))
    return _lm_loss_from_logits(
        logits,
        labels,
        weights=weights,
        pad_token_id=pad_token_id,
        ignore_index=ignore_index,
        normalize_by_valid=normalize_by_valid,
        reduce=reduce,
    )


class _StateStore:
    """stores inner-step (params, opt_state) snapshots between forward and VJP."""

    def __init__(self, backend: StoreBackend, device: torch.device):
        self.backend = backend
        self.device = device
        self._mem: dict[int, tuple[ParamDict, OptState]] = {}
        self._dir: tempfile.TemporaryDirectory | None = (
            tempfile.TemporaryDirectory(prefix="torchure_dpg_")
            if backend == "disk"
            else None
        )

    def _to_cpu(self, t: torch.Tensor) -> torch.Tensor:
        out = t.detach().to("cpu", non_blocking=False)
        if self.device.type == "cuda":
            out = out.pin_memory()
        return out

    def save(self, step: int, params: ParamDict, state: OptState) -> None:
        if self.backend == "gpu":
            p_copy = {k: v.detach().clone() for k, v in params.items()}
            s_copy = state.with_tensors([t.detach().clone() for t in state.tensors()])
            self._mem[step] = (p_copy, s_copy)
        elif self.backend == "cpu":
            p_copy = {k: self._to_cpu(v) for k, v in params.items()}
            s_copy = state.with_tensors([self._to_cpu(t) for t in state.tensors()])
            self._mem[step] = (p_copy, s_copy)
        elif self.backend == "disk":
            assert self._dir is not None
            path = Path(self._dir.name) / f"step_{step}.pt"
            payload = {
                "params": {k: v.detach().cpu() for k, v in params.items()},
                "state_tensors": [t.detach().cpu() for t in state.tensors()],
                "state_step": state.step,
            }
            torch.save(payload, path)
        else:
            raise ValueError(f"unknown state store backend {self.backend!r}")

    def load(self, step: int, template_state: OptState) -> tuple[ParamDict, OptState]:
        if self.backend == "gpu":
            return self._mem.pop(step)
        if self.backend == "cpu":
            p_cpu, s_cpu = self._mem.pop(step)
            p = {k: v.to(self.device, non_blocking=True) for k, v in p_cpu.items()}
            s = s_cpu.with_tensors(
                [t.to(self.device, non_blocking=True) for t in s_cpu.tensors()]
            )
            return p, s
        assert self._dir is not None
        path = Path(self._dir.name) / f"step_{step}.pt"
        payload = torch.load(path, map_location=self.device, weights_only=True)
        os.remove(path)
        s = template_state.with_tensors(payload["state_tensors"])
        if isinstance(s, type(template_state)):
            # restore step counter without mutating frozen dataclass
            s = type(s)(step=payload["state_step"], **{
                f: getattr(s, f) for f in s.__dataclass_fields__ if f != "step"
            })
        return payload["params"], s

    def close(self) -> None:
        self._mem.clear()
        if self._dir is not None:
            self._dir.cleanup()
            self._dir = None


@dataclass
class MetagradResult:
    """output of one inner metagradient run."""

    metagrads: torch.Tensor
    target_metric: float
    inner_losses: list[float]
    final_params: ParamDict
    metrics: dict[str, float] = field(default_factory=dict)


def _all_reduce_tree(
    tree: ParamDict,
    mesh: MeshLike | None,
    dp_axis: str,
    op: Literal["sum", "avg"] = "sum",
) -> ParamDict:
    if mesh is None or mesh.size(dp_axis) == 1:
        return tree
    for k in tree:
        all_reduce(tree[k], mesh, dp_axis, op=op)
    return tree


class MetagradEngine:
    """
    computes exact dataset-weight metagradients for a torchure LM.

    the target model itself is never mutated; every `run()` starts from a fresh
    clone of `init_params` (or `model`'s current parameters) and returns the
    per-example metagrads aligned with the input dataset's order.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: FunctionalOptimizer,
        *,
        microbatch_size: int = 8,
        grad_accum_steps: int = 1,
        pad_token_id: int | None = None,
        ignore_index: int = -100,
        normalize_by_valid: bool = False,
        dtype: torch.dtype = torch.float32,
        store: StoreBackend = "cpu",
        activation_checkpointing: bool = False,
        mesh: MeshLike | None = None,
        dp_axis: str = "dp",
    ):
        self.model = model
        self.optimizer = optimizer
        self.microbatch_size = microbatch_size
        self.grad_accum_steps = grad_accum_steps
        self.pad_token_id = pad_token_id
        self.ignore_index = ignore_index
        self.normalize_by_valid = normalize_by_valid
        self.dtype = dtype
        self.store_backend: StoreBackend = store
        self.activation_checkpointing = activation_checkpointing
        self.mesh = mesh
        self.dp_axis = dp_axis

        self.dp_size = 1 if mesh is None else mesh.size(dp_axis)
        self.dp_rank = 0 if mesh is None else mesh.coordinate(dp_axis)
        self.device = next(model.parameters()).device
        self.buffers = extract_buffers(model)

    def _step_partitions(
        self, n_examples: int, *, shuffle: bool, seed: int
    ) -> list[torch.Tensor]:
        """partition [0..N) into M global step index tensors (same on every rank)."""
        if shuffle:
            gen = torch.Generator(device="cpu").manual_seed(seed)
            order = torch.randperm(n_examples, generator=gen)
        else:
            order = torch.arange(n_examples, dtype=torch.long)
        step_size = self.microbatch_size * self.grad_accum_steps * self.dp_size
        return list(order.split(step_size))

    def _local_microbatches(self, step_indices: torch.Tensor) -> list[torch.Tensor]:
        """this dp rank's microbatches (index tensors) for one global inner step."""
        local = step_indices[self.dp_rank :: self.dp_size]
        if local.numel() == 0:
            return []
        return list(local.split(self.microbatch_size))

    def _compute_step_grads(
        self,
        params: ParamDict,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        data_weights: torch.Tensor,
        step_indices: torch.Tensor,
    ) -> tuple[ParamDict, float]:
        """compute global average gradient and loss over one inner step."""
        step_size = int(step_indices.numel())
        keys = list(params.keys())
        p_req = {k: params[k].detach().requires_grad_(True) for k in keys}
        grad_acc = {k: torch.zeros_like(params[k]) for k in keys}
        loss_acc = torch.zeros((), dtype=torch.float32, device=self.device)

        prev_ckpt = getattr(self.model, "activation_checkpointing", False)
        if hasattr(self.model, "activation_checkpointing"):
            self.model.activation_checkpointing = self.activation_checkpointing
        try:
            for mb_idx in self._local_microbatches(step_indices):
                idx_dev = mb_idx.to(self.device)
                mb_ids = input_ids[idx_dev]
                mb_lbl = labels[idx_dev]
                mb_w = data_weights[idx_dev]

                with torch.enable_grad(), sdpa_kernel(SDPBackend.MATH), _bind_params(self.model, p_req):
                    ex_losses = weighted_lm_loss(
                        self.model,
                        p_req,
                        self.buffers,
                        mb_ids,
                        mb_lbl,
                        mb_w,
                        self.pad_token_id,
                        ignore_index=self.ignore_index,
                        normalize_by_valid=self.normalize_by_valid,
                        reduce=False,
                        use_bound_params=True,
                    )
                    loss_contrib = ex_losses.sum() / step_size
                    mb_grads = torch.autograd.grad(
                        loss_contrib,
                        [p_req[k] for k in keys],
                        allow_unused=True,
                    )
                loss_acc = loss_acc + loss_contrib.detach()
                for k, g in zip(keys, mb_grads, strict=True):
                    if g is not None:
                        grad_acc[k] = grad_acc[k] + g.detach()
        finally:
            if hasattr(self.model, "activation_checkpointing"):
                self.model.activation_checkpointing = prev_ckpt

        _all_reduce_tree(grad_acc, self.mesh, self.dp_axis, op="sum")
        if self.mesh is not None and self.dp_size > 1:
            all_reduce(loss_acc, self.mesh, self.dp_axis, op="sum")
        return grad_acc, float(loss_acc.item())

    def _compute_step_jvp(
        self,
        params: ParamDict,
        tangent: ParamDict,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        step_indices: torch.Tensor,
        metagrads: torch.Tensor,
    ) -> None:
        """accumulate per-example metagradients r_i += (1 / N_t) * <v_t, d ell_i / d theta>."""
        step_size = int(step_indices.numel())
        p_det = {k: v.detach() for k, v in params.items()}
        v_det = {k: v.detach() for k, v in tangent.items()}

        # activation checkpointing is unnecessary for forward-mode JVP
        prev_ckpt = getattr(self.model, "activation_checkpointing", False)
        if hasattr(self.model, "activation_checkpointing"):
            self.model.activation_checkpointing = False
        try:
            for mb_idx in self._local_microbatches(step_indices):
                idx_dev = mb_idx.to(self.device)
                mb_ids = input_ids[idx_dev]
                mb_lbl = labels[idx_dev]

                def per_ex_loss(p: ParamDict, _ids=mb_ids, _lbl=mb_lbl) -> torch.Tensor:
                    return weighted_lm_loss(
                        self.model,
                        p,
                        self.buffers,
                        _ids,
                        _lbl,
                        weights=None,
                        pad_token_id=self.pad_token_id,
                        ignore_index=self.ignore_index,
                        normalize_by_valid=self.normalize_by_valid,
                        reduce=False,
                    )

                with torch.no_grad():
                    _, ex_jvp = jvp(per_ex_loss, (p_det,), (v_det,))
                metagrads.index_add_(
                    0, idx_dev, (ex_jvp.detach() / step_size).to(metagrads.dtype)
                )
        finally:
            if hasattr(self.model, "activation_checkpointing"):
                self.model.activation_checkpointing = prev_ckpt

    def _compute_step_hvp(
        self,
        params: ParamDict,
        tangent: ParamDict,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        data_weights: torch.Tensor,
        step_indices: torch.Tensor,
    ) -> ParamDict:
        """
        compute H_t @ v_t = d/dtheta <g_bar_t(theta), v_t> across microbatches.

        without activation checkpointing, reverse-over-forward (`grad(jvp)`)
        avoids building a double-backward graph. with activation checkpointing,
        `torch.func.grad` does not yet support saved-tensor hooks, so we fall
        back to `torch.autograd.grad(..., create_graph=True)` which does.
        """
        step_size = int(step_indices.numel())
        keys = list(params.keys())
        hvp_acc = {k: torch.zeros_like(params[k]) for k in keys}
        v_det = {k: v.detach() for k, v in tangent.items()}

        prev_ckpt = getattr(self.model, "activation_checkpointing", False)
        if hasattr(self.model, "activation_checkpointing"):
            self.model.activation_checkpointing = self.activation_checkpointing
        try:
            for mb_idx in self._local_microbatches(step_indices):
                idx_dev = mb_idx.to(self.device)
                mb_ids = input_ids[idx_dev]
                mb_lbl = labels[idx_dev]
                mb_w = data_weights[idx_dev]

                if not self.activation_checkpointing:
                    def scalar_jvp(
                        p: ParamDict, _ids=mb_ids, _lbl=mb_lbl, _w=mb_w
                    ) -> torch.Tensor:
                        def mb_loss(pp: ParamDict) -> torch.Tensor:
                            return (
                                weighted_lm_loss(
                                    self.model,
                                    pp,
                                    self.buffers,
                                    _ids,
                                    _lbl,
                                    _w,
                                    self.pad_token_id,
                                    ignore_index=self.ignore_index,
                                    normalize_by_valid=self.normalize_by_valid,
                                    reduce=False,
                                ).sum()
                                / step_size
                            )

                        _, dir_deriv = jvp(mb_loss, (p,), (v_det,))
                        return dir_deriv

                    p_det = {k: v.detach() for k, v in params.items()}
                    mb_hvp = grad(scalar_jvp)(p_det)
                    for k in keys:
                        hvp_acc[k] = hvp_acc[k] + mb_hvp[k].detach()
                else:
                    p_req = {k: params[k].detach().requires_grad_(True) for k in keys}
                    with torch.enable_grad(), sdpa_kernel(SDPBackend.MATH), _bind_params(self.model, p_req):
                        loss_contrib = (
                            weighted_lm_loss(
                                self.model,
                                p_req,
                                self.buffers,
                                mb_ids,
                                mb_lbl,
                                mb_w,
                                self.pad_token_id,
                                ignore_index=self.ignore_index,
                                normalize_by_valid=self.normalize_by_valid,
                                reduce=False,
                                use_bound_params=True,
                            ).sum()
                            / step_size
                        )
                        g_mb = torch.autograd.grad(
                            loss_contrib,
                            [p_req[k] for k in keys],
                            create_graph=True,
                            allow_unused=True,
                        )
                        dot = sum(
                            (g * v_det[k]).sum()
                            for k, g in zip(keys, g_mb, strict=True)
                            if g is not None
                        )
                        if isinstance(dot, torch.Tensor):
                            mb_hvp_vals = torch.autograd.grad(
                                dot,
                                [p_req[k] for k in keys],
                                allow_unused=True,
                            )
                            for k, h in zip(keys, mb_hvp_vals, strict=True):
                                if h is not None:
                                    hvp_acc[k] = hvp_acc[k] + h.detach()
        finally:
            if hasattr(self.model, "activation_checkpointing"):
                self.model.activation_checkpointing = prev_ckpt

        _all_reduce_tree(hvp_acc, self.mesh, self.dp_axis, op="sum")
        return hvp_acc

    def _eval_target(
        self,
        params: ParamDict,
        target_fn: TargetFn | TargetBatchFn,
        target_batches: list[dict[str, torch.Tensor]] | None,
        *,
        need_grad: bool,
    ) -> tuple[float, ParamDict | None, dict[str, float]]:
        """evaluate J(theta_M) and optionally dJ/dtheta_M (averaged over target_batches)."""
        keys = list(params.keys())
        extra_metrics: dict[str, float] = {}

        prev_ckpt = getattr(self.model, "activation_checkpointing", False)
        if hasattr(self.model, "activation_checkpointing"):
            self.model.activation_checkpointing = self.activation_checkpointing
        try:
            if target_batches is None:
                p_in = (
                    {k: params[k].detach().requires_grad_(True) for k in keys}
                    if need_grad
                    else params
                )
                ctx = torch.enable_grad() if need_grad else torch.no_grad()
                with ctx, sdpa_kernel(SDPBackend.MATH), _bind_params(self.model, p_in):
                    out = target_fn(p_in, self.buffers, self.model)  # type: ignore[call-arg]
                    if isinstance(out, tuple):
                        val, extra_metrics = out
                    else:
                        val = out
                    if need_grad:
                        grads = torch.autograd.grad(
                            val, [p_in[k] for k in keys], allow_unused=True
                        )
                        g_dict = {
                            k: (torch.zeros_like(params[k]) if g is None else g.detach())
                            for k, g in zip(keys, grads, strict=True)
                        }
                    else:
                        g_dict = None
                return float(val.detach().item()), g_dict, extra_metrics

            # batched target (e.g. validation language modeling): shard batches across dp
            n_total = len(target_batches)
            assert n_total > 0, "target_batches must be non-empty"
            local_batches = target_batches[self.dp_rank :: self.dp_size]
            val_acc = torch.zeros((), dtype=torch.float32, device=self.device)
            g_acc = (
                {k: torch.zeros_like(params[k]) for k in keys}
                if need_grad
                else None
            )

            for batch in local_batches:
                p_in = (
                    {k: params[k].detach().requires_grad_(True) for k in keys}
                    if need_grad
                    else params
                )
                ctx = torch.enable_grad() if need_grad else torch.no_grad()
                with ctx, sdpa_kernel(SDPBackend.MATH), _bind_params(self.model, p_in):
                    out = target_fn(p_in, self.buffers, self.model, batch)  # type: ignore[call-arg]
                    val = out[0] if isinstance(out, tuple) else out
                    scaled = val / n_total
                    if need_grad:
                        assert g_acc is not None
                        grads = torch.autograd.grad(
                            scaled, [p_in[k] for k in keys], allow_unused=True
                        )
                        for k, g in zip(keys, grads, strict=True):
                            if g is not None:
                                g_acc[k] = g_acc[k] + g.detach()
                val_acc = val_acc + scaled.detach()

            if self.mesh is not None and self.dp_size > 1:
                all_reduce(val_acc, self.mesh, self.dp_axis, op="sum")
                if g_acc is not None:
                    _all_reduce_tree(g_acc, self.mesh, self.dp_axis, op="sum")
            return float(val_acc.item()), g_acc, extra_metrics
        finally:
            if hasattr(self.model, "activation_checkpointing"):
                self.model.activation_checkpointing = prev_ckpt

    def run(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        target_fn: TargetFn | TargetBatchFn,
        *,
        target_batches: list[dict[str, torch.Tensor]] | None = None,
        init_params: ParamDict | None = None,
        init_state: OptState | None = None,
        data_weights: torch.Tensor | None = None,
        shuffle: bool = True,
        seed: int = 42,
        naive: bool = False,
        normalize_metagrads: bool = False,
    ) -> MetagradResult:
        """
        train the target model on `(input_ids, labels)` from `init_params` and
        return per-example metagradients `dJ/dw_i`.

        every DP rank must pass the same `(input_ids, labels)` (or tensors of
        identical order/shape) and `seed`; each rank automatically slices its
        own microbatches and reduces across `dp_axis`.
        """
        n_examples = int(input_ids.size(0))
        input_ids = input_ids.to(self.device)
        labels = labels.to(self.device)
        if data_weights is None:
            data_weights = torch.ones(n_examples, dtype=self.dtype, device=self.device)
        else:
            data_weights = data_weights.to(device=self.device, dtype=self.dtype)

        base_params = (
            extract_params(self.model, dtype=self.dtype)
            if init_params is None
            else {k: v.detach().to(device=self.device, dtype=self.dtype).clone()
                  for k, v in init_params.items()}
        )
        # a warm state (e.g. the adamw moments of a pretraining checkpoint)
        # makes the inner steps continue that run rather than restart adam
        base_state = (
            self.optimizer.init_state(base_params)
            if init_state is None
            else init_state.with_tensors(
                [t.detach().to(device=self.device, dtype=self.dtype) for t in init_state.tensors()]
            )
        )
        steps = self._step_partitions(n_examples, shuffle=shuffle, seed=seed)
        num_steps = len(steps)

        store = _StateStore(self.store_backend, self.device) if (not naive and num_steps > 1) else None
        params = base_params
        opt_state = base_state
        inner_losses: list[float] = []
        last_grads: ParamDict | None = None

        try:
            # --- 1. forward trajectory over M inner steps ---
            for t, step_idx in enumerate(steps):
                if store is not None:
                    store.save(t, params, opt_state)
                grads, step_loss = self._compute_step_grads(
                    params, input_ids, labels, data_weights, step_idx
                )
                inner_losses.append(step_loss)
                with torch.no_grad():
                    params, opt_state = self.optimizer.step(params, opt_state, grads)
                if t == num_steps - 1:
                    last_grads = grads

            final_params = params

            # --- 2. evaluate target metric at theta_M ---
            target_val, params_cot, extra_metrics = self._eval_target(
                final_params, target_fn, target_batches, need_grad=not naive
            )
            if naive:
                return MetagradResult(
                    metagrads=torch.full(
                        (n_examples,), target_val, dtype=torch.float32, device=self.device
                    ),
                    target_metric=target_val,
                    inner_losses=inner_losses,
                    final_params=final_params,
                    metrics=extra_metrics,
                )

            assert params_cot is not None
            state_cot = zero_state_like(opt_state)
            mg_dtype = torch.float64 if self.dtype == torch.float64 else torch.float32
            metagrads = torch.zeros(n_examples, dtype=mg_dtype, device=self.device)

            # --- 3. reverse pass t = M-1 down to 0 ---
            for t in reversed(range(num_steps)):
                step_idx = steps[t]
                if store is not None:
                    step_params, step_state = store.load(t, base_state)
                else:
                    # num_steps == 1: no store needed
                    step_params, step_state = base_params, base_state

                # reuse the final step's gradients already computed in forward
                if t == num_steps - 1 and last_grads is not None:
                    step_grads = last_grads
                    last_grads = None
                else:
                    step_grads, _ = self._compute_step_grads(
                        step_params, input_ids, labels, data_weights, step_idx
                    )

                v_t, p_cot_dir, s_cot_dir = opt_step_vjp(
                    self.optimizer,
                    step_params,
                    step_state,
                    step_grads,
                    params_cot,
                    state_cot,
                )

                # per-example metagradients via forward-mode JVP
                self._compute_step_jvp(
                    step_params, v_t, input_ids, labels, step_idx, metagrads
                )

                # propagate cotangent back to step t-1 via HVP (skipped at t == 0)
                if t > 0:
                    hvp_t = self._compute_step_hvp(
                        step_params, v_t, input_ids, labels, data_weights, step_idx
                    )
                    params_cot = tree_add(p_cot_dir, hvp_t)
                    state_cot = s_cot_dir

            if self.mesh is not None and self.dp_size > 1:
                all_reduce(metagrads, self.mesh, self.dp_axis, op="sum")

            if normalize_metagrads:
                metagrads = metagrads / (metagrads.std(unbiased=False) + 1e-15)

            return MetagradResult(
                metagrads=metagrads,
                target_metric=target_val,
                inner_losses=inner_losses,
                final_params=final_params,
                metrics=extra_metrics,
            )
        finally:
            if store is not None:
                store.close()


def shared_tangent(
    engine: MetagradEngine,
    ref_ids: torch.Tensor,
    ref_labels: torch.Tensor,
    target_fn: TargetFn | TargetBatchFn,
    *,
    target_batches: list[dict[str, torch.Tensor]] | None = None,
    init_params: ParamDict | None = None,
    init_state: OptState | None = None,
) -> tuple[ParamDict, ParamDict, float]:
    """
    the cotangent v = dJ(theta_1) / d g_bar of one reference step from
    (init_params, init_state). returns (v, theta_0 params, J(theta_1)).
    an example's M=1 metagradient against this step is <v, grad ell_i(theta_0)>
    divided by the reference batch size.
    """
    device = engine.device
    params = (
        extract_params(engine.model, dtype=engine.dtype)
        if init_params is None
        else {k: v.detach().to(device=device, dtype=engine.dtype) for k, v in init_params.items()}
    )
    state = (
        engine.optimizer.init_state(params)
        if init_state is None
        else init_state.with_tensors(
            [t.detach().to(device=device, dtype=engine.dtype) for t in init_state.tensors()]
        )
    )
    ref_ids, ref_labels = ref_ids.to(device), ref_labels.to(device)
    n_ref = int(ref_ids.size(0))
    ones = torch.ones(n_ref, dtype=engine.dtype, device=device)
    grads, _ = engine._compute_step_grads(
        params, ref_ids, ref_labels, ones, torch.arange(n_ref, dtype=torch.long)
    )
    with torch.no_grad():
        params_1, _ = engine.optimizer.step(params, state, grads)
    target_val, params_cot, _ = engine._eval_target(
        params_1, target_fn, target_batches, need_grad=True
    )
    assert params_cot is not None
    v, _, _ = opt_step_vjp(
        engine.optimizer, params, state, grads, params_cot, zero_state_like(state)
    )
    return v, params, target_val


def score_with_shared_tangent(
    engine: MetagradEngine,
    ref_ids: torch.Tensor,
    ref_labels: torch.Tensor,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    target_fn: TargetFn | TargetBatchFn,
    *,
    target_batches: list[dict[str, torch.Tensor]] | None = None,
    init_params: ParamDict | None = None,
    init_state: OptState | None = None,
    chunk: int = 4096,
) -> tuple[torch.Tensor, float]:
    """
    M=1 metagradients of many examples against ONE reference step.

    scoring a pool with independent `run()` calls gives each chunk its own
    step (grad norm, clip scale, theta_1), so scores from different chunks
    are different linear functionals and don't rank together. here one
    reference batch (a typical training batch) fixes the step and its
    cotangent v = dJ/d g_bar once; every example is then scored as
    <v, grad ell_i(theta_0)> / |ref batch|: the metagradient its weight
    would have if it were in that batch. when the scored examples ARE the
    reference batch this equals `engine.run(...)` with one inner step.

    returns (scores aligned with input_ids, J(theta_1) of the reference step).
    """
    device = engine.device
    v, params, target_val = shared_tangent(
        engine, ref_ids, ref_labels, target_fn,
        target_batches=target_batches, init_params=init_params, init_state=init_state,
    )
    n_ref = int(ref_ids.size(0))
    n = int(input_ids.size(0))
    mg_dtype = torch.float64 if engine.dtype == torch.float64 else torch.float32
    scores = torch.zeros(n, dtype=mg_dtype, device=device)
    for start in range(0, n, chunk):
        idx = torch.arange(start, min(start + chunk, n), dtype=torch.long)
        part = torch.zeros(n, dtype=mg_dtype, device=device)
        # _compute_step_jvp divides by the chunk size; rescale to the ref batch
        engine._compute_step_jvp(params, v, input_ids.to(device), labels.to(device), idx, part)
        scores += part * (idx.numel() / n_ref)
    if engine.mesh is not None and engine.dp_size > 1:
        all_reduce(scores, engine.mesh, engine.dp_axis, op="sum")
    return scores, target_val


def compute_metagrads_unrolled(
    model: nn.Module,
    optimizer: FunctionalOptimizer,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    target_fn: TargetFn | TargetBatchFn,
    *,
    target_batches: list[dict[str, torch.Tensor]] | None = None,
    init_params: ParamDict | None = None,
    init_state: OptState | None = None,
    data_weights: torch.Tensor | None = None,
    microbatch_size: int = 8,
    grad_accum_steps: int = 1,
    pad_token_id: int | None = None,
    ignore_index: int = -100,
    normalize_by_valid: bool = False,
    shuffle: bool = False,
    seed: int = 42,
) -> tuple[torch.Tensor, float]:
    """
    unrolled end-to-end autograd oracle for tests.

    keeps the full computation graph across all M inner steps and differentiates
    J(theta_M) directly wrt `data_weights`. O(M) memory; for small models only.
    """
    device = next(model.parameters()).device
    n_examples = int(input_ids.size(0))
    input_ids = input_ids.to(device)
    labels = labels.to(device)
    w = (
        torch.ones(n_examples, dtype=torch.float32, device=device)
        if data_weights is None
        else data_weights.detach().to(device=device, dtype=torch.float32).clone()
    ).requires_grad_(True)

    params = (
        extract_params(model, dtype=torch.float32)
        if init_params is None
        else {k: v.detach().to(device=device, dtype=torch.float32).clone()
              for k, v in init_params.items()}
    )
    params = {k: v.requires_grad_(True) for k, v in params.items()}
    buffers = extract_buffers(model)
    opt_state = (
        optimizer.init_state(params)
        if init_state is None
        else init_state.with_tensors([t.detach().to(device) for t in init_state.tensors()])
    )
    keys = list(params.keys())

    if shuffle:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        order = torch.randperm(n_examples, generator=gen)
    else:
        order = torch.arange(n_examples, dtype=torch.long)
    steps = list(order.split(microbatch_size * grad_accum_steps))

    prev_ckpt = getattr(model, "activation_checkpointing", False)
    if hasattr(model, "activation_checkpointing"):
        model.activation_checkpointing = False
    try:
        with torch.enable_grad():
            for step_idx in steps:
                step_size = int(step_idx.numel())
                grad_acc = {k: torch.zeros_like(params[k]) for k in keys}
                for mb_idx in step_idx.split(microbatch_size):
                    idx_dev = mb_idx.to(device)
                    loss_contrib = (
                        weighted_lm_loss(
                            model,
                            params,
                            buffers,
                            input_ids[idx_dev],
                            labels[idx_dev],
                            w[idx_dev],
                            pad_token_id,
                            ignore_index=ignore_index,
                            normalize_by_valid=normalize_by_valid,
                            reduce=False,
                        ).sum()
                        / step_size
                    )
                    mb_g = torch.autograd.grad(
                        loss_contrib,
                        [params[k] for k in keys],
                        create_graph=True,
                        allow_unused=True,
                    )
                    for k, g in zip(keys, mb_g, strict=True):
                        if g is not None:
                            grad_acc[k] = grad_acc[k] + g
                params, opt_state = optimizer.step(params, opt_state, grad_acc)

            if target_batches is None:
                out = target_fn(params, buffers, model)  # type: ignore[call-arg]
                target_val = out[0] if isinstance(out, tuple) else out
            else:
                vals = []
                for batch in target_batches:
                    out = target_fn(params, buffers, model, batch)  # type: ignore[call-arg]
                    vals.append(out[0] if isinstance(out, tuple) else out)
                target_val = torch.stack(vals).mean()

            (dw,) = torch.autograd.grad(target_val, (w,))
        return dw.detach(), float(target_val.detach().item())
    finally:
        if hasattr(model, "activation_checkpointing"):
            model.activation_checkpointing = prev_ckpt
