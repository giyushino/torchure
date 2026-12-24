"""
hyperball: norm-constrained spherical optimization (Wen et al., "Fantastic
Pretraining Optimizers and Where to Find Them II: Hyperball Optimization").

each constrained matrix parameter W is pinned to its initial frobenius norm
radius R = ||W_0||_F instead of relying on weight decay to regulate its scale.
given a base optimizer direction u_t (orthogonalized momentum for `base="muon"`
/ MuonH, or bias-corrected adam for `base="adam"` / AdamH):

    W_{t+1} = R * normalize(W_t - lr * R * normalize(u_t))

where normalize(X) = X / ||X||_F. a (..., out, in) weight (GroupedLinear's
expert bank) pins each matrix slice independently to its own radius.

like muon, one optimizer holds two kinds of param group: `hyperball: True`
for hidden weight matrices (no weight decay; the fixed radius replaces it),
and `hyperball: False` for embeddings, the head, norms, biases and bare
parameters, which take standard decoupled adamw.

under fsdp (`RowShards`), every rank's padded rows are zero in both W and u,
so global frobenius norms are exact sums of local squared norms across the
shard axis (batched into two small 1-d all_reduces per step, independent of
parameter count). `base="muon"` reuses muon's async all_to_all row-shard
orthogonalization; `base="adam"` needs no all_to_all at all.
"""

import torch
import torch.nn as nn
from torch.optim import Optimizer

from torchure.core.collective import all_reduce
from torchure.optimizer.muon import (
    RowShards,
    _Bucket,
    adamw_group,
    momentum_batch,
    newton_schulz,
    orthogonalize_sharded_bucket,
    plan_buckets,
    send_sharded_bucket,
)

BASES = ("muon", "adam")
_NORM_EPS = 1e-12


def _retract_local(p: nn.Parameter, u: torch.Tensor, radius, lr: float) -> None:
    """
    one hyperball step on an unsharded matrix (2-d) or batch of matrices
    (..., out, in). `radius` is a float for 2-d or a (..., 1, 1) fp32 tensor
    for batched matrices. zero-norm updates or zero-radius matrices are left
    untouched.
    """
    if p.dim() == 2:
        if radius == 0.0:
            return
        u_norm = u.float().norm().item()
        if u_norm == 0.0:
            return
        p.add_(u.to(p.dtype), alpha=-(lr * radius / u_norm))
        w_norm = p.float().norm().item()
        if w_norm > 0.0:
            p.mul_(radius / max(w_norm, _NORM_EPS))
        return

    # batched matrices, e.g. expert bank (E, out, in): pin each slice on its own
    r = radius.to(device=p.device, dtype=torch.float32)
    u_norm = u.float().norm(dim=(-2, -1), keepdim=True)
    active = (r > 0.0) & (u_norm > 0.0)
    step = torch.where(active, lr * r / u_norm.clamp_min(_NORM_EPS), 0.0)
    p.add_((u.float() * step).to(p.dtype), alpha=-1.0)
    w_norm = p.float().norm(dim=(-2, -1), keepdim=True)
    scale = torch.where(active & (w_norm > 0.0), r / w_norm.clamp_min(_NORM_EPS), 1.0)
    p.mul_(scale.to(p.dtype))


class HyperBall(Optimizer):
    def __init__(
        self,
        params,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        base: str = "muon",
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        shards: RowShards | None = None,
    ):
        assert base in BASES, f"hyperball base {base!r}: expected one of {BASES}"
        defaults = dict(
            lr=lr, weight_decay=weight_decay, base=base, momentum=momentum,
            nesterov=nesterov, ns_steps=ns_steps, betas=tuple(betas), eps=eps,
            hyperball=True,
        )
        super().__init__(params, defaults)
        self.shards = shards
        self._adam_step_tensors: dict[int, torch.Tensor] = {}
        for group in self.param_groups:
            assert group["base"] in BASES, f"hyperball base {group['base']!r}: expected one of {BASES}"
            for p in group["params"]:
                assert not group["hyperball"] or p.dim() >= 2, (
                    f"hyperball needs matrices, got a param of shape {tuple(p.shape)}; "
                    "put it in a group with hyperball=False"
                )

    def add_param_group(self, param_group: dict) -> None:
        super().add_param_group(param_group)
        self._buckets = None

    def load_state_dict(self, state_dict: dict) -> None:
        super().load_state_dict(state_dict)
        # rebuild cached cuda step tensors from the restored int steps
        self._adam_step_tensors.clear()

    def _local_radius(self, p: nn.Parameter):
        """cached initial frobenius radius for an unsharded param (float or (..., 1, 1) tensor)."""
        state = self.state[p]
        radius = state.get("radius")
        if p.dim() == 2:
            if radius is None:
                radius = p.float().norm().item()
                state["radius"] = radius
            return radius
        want = (*p.shape[:-2], 1, 1)
        # after an ep reshard the leading expert dim may change; because every
        # step retracts onto the sphere, the restored weights already have ||W||_F = R
        if radius is None or not torch.is_tensor(radius) or tuple(radius.shape) != want:
            radius = p.float().norm(dim=(-2, -1), keepdim=True)
            state["radius"] = radius
        return radius

    def _adam_direction(self, p: nn.Parameter, group: dict) -> torch.Tensor:
        """advance adam moments for `p` and return the bias-corrected direction u_t."""
        beta1, beta2 = group["betas"]
        state = self.state[p]
        if "exp_avg" not in state:
            state["step"] = 0
            state["exp_avg"] = torch.zeros_like(p)
            state["exp_avg_sq"] = torch.zeros_like(p)
        state["step"] += 1
        step = state["step"]
        exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
        exp_avg.lerp_(p.grad, 1 - beta1)
        exp_avg_sq.mul_(beta2).addcmul_(p.grad, p.grad, value=1 - beta2)
        m_hat = exp_avg.float() / (1 - beta1 ** step)
        v_hat = exp_avg_sq.float() / (1 - beta2 ** step)
        return m_hat / (v_hat.sqrt_() + group["eps"])

    def _apply_local_bucket(
        self, bucket: _Bucket, params: list[nn.Parameter], updates: torch.Tensor,
    ) -> None:
        lr = self.param_groups[bucket.group]["lr"]
        stride = updates.shape[1] * updates.shape[2]
        start = 0
        for p in params:
            stop = start + p.numel() // stride
            u = updates[start:stop].view_as(p)
            _retract_local(p, u, self._local_radius(p), lr)
            start = stop

    def _apply_sharded(self, items: list[tuple[nn.Parameter, torch.Tensor, float]]) -> None:
        """
        retract all row-sharded 2-d params together: two tiny 1-d all_reduces
        cover every param's update norm, initial radius (on step 0) and trial
        norm, keeping fsdp's zero padding strictly zero.
        """
        if not items:
            return
        mesh, axis = self.shards.mesh, self.shards.axis
        device = items[0][0].device
        n = len(items)
        need_radius = [i for i, (p, _, _) in enumerate(items) if "radius" not in self.state[p]]

        # pass 1: ||u||_F^2 for every param, plus ||W_0||_F^2 for any param on its first step
        sq = torch.empty(n + len(need_radius), dtype=torch.float32, device=device)
        for i, (_, u, _) in enumerate(items):
            sq[i] = u.float().pow(2).sum()
        for k, i in enumerate(need_radius):
            sq[n + k] = items[i][0].float().pow(2).sum()
        all_reduce(sq, mesh, axis, "sum")
        norms = sq.sqrt().tolist()

        for k, i in enumerate(need_radius):
            self.state[items[i][0]]["radius"] = norms[n + k]

        # trial step on each active param
        active: list[tuple[nn.Parameter, float]] = []
        for i, (p, u, lr) in enumerate(items):
            radius = self.state[p]["radius"]
            u_norm = norms[i]
            if radius == 0.0 or u_norm == 0.0:
                continue
            p.add_(u.to(p.dtype), alpha=-(lr * radius / u_norm))
            active.append((p, radius))

        if not active:
            return

        # pass 2: ||W_trial||_F^2 -> retract back to each param's sphere
        trial_sq = torch.empty(len(active), dtype=torch.float32, device=device)
        for i, (p, _) in enumerate(active):
            trial_sq[i] = p.float().pow(2).sum()
        all_reduce(trial_sq, mesh, axis, "sum")
        for (p, radius), w_norm in zip(active, trial_sq.sqrt().tolist(), strict=True):
            if w_norm > 0.0:
                p.mul_(radius / max(w_norm, _NORM_EPS))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        if getattr(self, "_buckets", None) is None:
            self._buckets = plan_buckets(self.param_groups, "hyperball", self.shards)

        muon_sharded = [
            b for b in self._buckets
            if b.counts is not None and self.param_groups[b.group]["base"] == "muon"
        ]
        # overlap sharded muon all_to_all trips with the adamw and adam-base work
        inbound = [
            send_sharded_bucket(self.state, self.param_groups, self.shards, b)
            for b in muon_sharded
        ]

        for group in self.param_groups:
            if not group["hyperball"]:
                adamw_group(self.state, self._adam_step_tensors, group)

        outbound = [
            orthogonalize_sharded_bucket(self.param_groups, self.shards, b, inbound.pop(0))
            for b in muon_sharded
        ]

        sharded_items: list[tuple[nn.Parameter, torch.Tensor, float]] = []

        for bucket in self._buckets:
            group = self.param_groups[bucket.group]
            if group["base"] == "muon":
                if bucket.counts is not None:
                    continue
                params = [p for p in bucket.params if p.grad is not None]
                if not params:
                    continue
                updates = newton_schulz(momentum_batch(self.state, params, group), group["ns_steps"])
                self._apply_local_bucket(bucket, params, updates)
            else:
                # base == "adam" (AdamH): elementwise direction, no all_to_all
                lr = group["lr"]
                for p in bucket.params:
                    if p.grad is None:
                        assert bucket.counts is None, (
                            "a row-sharded hyperball param has no grad; every rank must step"
                        )
                        continue
                    u = self._adam_direction(p, group)
                    if bucket.counts is not None:
                        sharded_items.append((p, u, lr))
                    else:
                        _retract_local(p, u, self._local_radius(p), lr)

        for bucket in muon_sharded:
            updates, work, _ = outbound.pop(0)
            work.wait()
            lr = self.param_groups[bucket.group]["lr"]
            for i, p in enumerate(bucket.params):
                sharded_items.append((p, updates[i], lr))

        self._apply_sharded(sharded_items)
        return loss
