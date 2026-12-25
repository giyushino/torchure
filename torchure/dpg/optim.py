"""
differentiable functional optimizers for the inner metagradient loop.

torch.optim mutates parameter and state tensors in place, which breaks
reverse-mode differentiation through training steps. each optimizer here is a
pure function (params, state, grads) -> (new_params, new_state) built from
standard out-of-place tensor ops so torch.autograd.grad can compute its VJP.

adamw includes `eps_root` inside sqrt(v_hat + eps_root) + eps, matching
optax.adamw: without eps_root > 0, d/dv sqrt(v) blows up to inf wherever a
parameter got zero gradient (every unused vocab row in an lm).
"""

from dataclasses import dataclass
from typing import Callable

import torch

ParamDict = dict[str, torch.Tensor]


@dataclass(frozen=True)
class SGDState:
    step: int
    momentum: ParamDict | None = None

    def tensors(self) -> list[torch.Tensor]:
        return [] if self.momentum is None else list(self.momentum.values())

    def tensor_keys(self) -> list[str]:
        return [] if self.momentum is None else list(self.momentum.keys())

    def with_tensors(self, values: list[torch.Tensor]) -> "SGDState":
        if self.momentum is None:
            return SGDState(step=self.step, momentum=None)
        return SGDState(
            step=self.step,
            momentum=dict(zip(self.momentum.keys(), values, strict=True)),
        )


@dataclass(frozen=True)
class AdamWState:
    step: int
    m: ParamDict
    v: ParamDict

    def tensors(self) -> list[torch.Tensor]:
        return [*self.m.values(), *self.v.values()]

    def tensor_keys(self) -> list[str]:
        return [*self.m.keys(), *self.v.keys()]

    def with_tensors(self, values: list[torch.Tensor]) -> "AdamWState":
        n = len(self.m)
        keys = list(self.m.keys())
        return AdamWState(
            step=self.step,
            m=dict(zip(keys, values[:n], strict=True)),
            v=dict(zip(keys, values[n:], strict=True)),
        )


OptState = SGDState | AdamWState


def _lr_at(base_lr: float, step: int, warmup_steps: int | None) -> float:
    """1-indexed step; linear warmup over warmup_steps then constant."""
    if warmup_steps is None or warmup_steps <= 0 or step >= warmup_steps:
        return base_lr
    return base_lr * (step / warmup_steps)


class FunctionalSGD:
    """functional sgd with optional decoupled weight decay and momentum."""

    def __init__(
        self,
        lr: float = 1e-3,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
        warmup_steps: int | None = None,
    ):
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.warmup_steps = warmup_steps

    def init_state(self, params: ParamDict) -> SGDState:
        buf = (
            {k: torch.zeros_like(p) for k, p in params.items()}
            if self.momentum > 0.0
            else None
        )
        return SGDState(step=0, momentum=buf)

    def step(
        self, params: ParamDict, state: SGDState, grads: ParamDict
    ) -> tuple[ParamDict, SGDState]:
        next_step = state.step + 1
        lr = _lr_at(self.lr, next_step, self.warmup_steps)
        new_params: ParamDict = {}
        new_mom: ParamDict | None = {} if state.momentum is not None else None

        for k, p in params.items():
            g = grads[k]
            if new_mom is not None:
                assert state.momentum is not None
                buf = self.momentum * state.momentum[k] + g
                new_mom[k] = buf
                upd = buf
            else:
                upd = g
            if self.weight_decay != 0.0:
                upd = upd + self.weight_decay * p
            new_params[k] = p - lr * upd

        return new_params, SGDState(step=next_step, momentum=new_mom)


class FunctionalAdamW:
    """
    functional decoupled adamw matching optax.adamw:
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g^2
        p = p - lr * (m_hat / (sqrt(v_hat + eps_root) + eps) + wd * p)
    """

    def __init__(
        self,
        lr: float = 1e-6,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        eps_root: float = 1e-9,
        weight_decay: float = 1e-4,
        warmup_steps: int | None = None,
        weight_decay_mask: dict[str, bool] | None = None,
        max_norm: float | None = None,
    ):
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.eps_root = eps_root
        self.weight_decay = weight_decay
        self.warmup_steps = warmup_steps
        # name -> decayed? (torchure decays linear/embedding weights only);
        # None decays everything, as optax.adamw does
        self.weight_decay_mask = weight_decay_mask
        # global grad-norm clip inside the step, so the vjp sees it too
        self.max_norm = max_norm

    def init_state(self, params: ParamDict) -> AdamWState:
        return AdamWState(
            step=0,
            m={k: torch.zeros_like(p) for k, p in params.items()},
            v={k: torch.zeros_like(p) for k, p in params.items()},
        )

    def step(
        self, params: ParamDict, state: AdamWState, grads: ParamDict
    ) -> tuple[ParamDict, AdamWState]:
        next_step = state.step + 1
        lr = _lr_at(self.lr, next_step, self.warmup_steps)
        bc1 = 1.0 - self.b1 ** next_step
        bc2 = 1.0 - self.b2 ** next_step

        new_params: ParamDict = {}
        new_m: ParamDict = {}
        new_v: ParamDict = {}

        if self.max_norm is not None:
            # matches torch.nn.utils.clip_grad_norm_: scale = min(1, max / (norm + 1e-6))
            norm = torch.sqrt(sum((g * g).sum() for g in grads.values()))
            scale = torch.clamp(self.max_norm / (norm + 1e-6), max=1.0)
            grads = {k: g * scale for k, g in grads.items()}

        for k, p in params.items():
            g = grads[k]
            m = self.b1 * state.m[k] + (1.0 - self.b1) * g
            v = self.b2 * state.v[k] + (1.0 - self.b2) * (g * g)
            m_hat = m / bc1
            v_hat = v / bc2
            denom = torch.sqrt(v_hat + self.eps_root) + self.eps
            upd = m_hat / denom
            decayed = self.weight_decay_mask is None or self.weight_decay_mask.get(k, False)
            if self.weight_decay != 0.0 and decayed:
                upd = upd + self.weight_decay * p
            new_params[k] = p - lr * upd
            new_m[k] = m
            new_v[k] = v

        return new_params, AdamWState(step=next_step, m=new_m, v=new_v)


FunctionalOptimizer = FunctionalSGD | FunctionalAdamW


def make_inner_optimizer(
    kind: str = "adamw",
    *,
    lr: float = 1e-6,
    weight_decay: float = 1e-4,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    eps_root: float = 1e-9,
    momentum: float = 0.0,
    warmup_steps: int | None = None,
) -> FunctionalOptimizer:
    if kind == "adamw":
        return FunctionalAdamW(
            lr=lr,
            betas=betas,
            eps=eps,
            eps_root=eps_root,
            weight_decay=weight_decay,
            warmup_steps=warmup_steps,
        )
    if kind == "sgd":
        return FunctionalSGD(
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            warmup_steps=warmup_steps,
        )
    raise ValueError(f"unknown inner optimizer {kind!r}; expected 'adamw' or 'sgd'")


def zero_state_like(state: OptState) -> OptState:
    return state.with_tensors([torch.zeros_like(t) for t in state.tensors()])


def opt_step_vjp(
    optimizer: FunctionalOptimizer,
    params: ParamDict,
    state: OptState,
    grads: ParamDict,
    param_cotangents: ParamDict,
    state_cotangents: OptState | None = None,
) -> tuple[ParamDict, ParamDict, OptState]:
    """
    reverse-mode VJP of `(params, state, grads) -> optimizer.step(...)`.

    returns `(grad_cotangent, param_cotangent, state_cotangent)`:
      - `grad_cotangent` is dJ/dg_bar (called `avg_grad_grad` in the paper's code)
      - `param_cotangent`, `state_cotangent` are the direct cotangents wrt the
        inputs of the optimizer step (before adding the HVP term through grads).
    """
    keys = list(params.keys())
    p_in = {k: params[k].detach().requires_grad_(True) for k in keys}
    g_in = {k: grads[k].detach().requires_grad_(True) for k in keys}
    s_tensors_in = [t.detach().requires_grad_(True) for t in state.tensors()]
    s_in = state.with_tensors(s_tensors_in)

    with torch.enable_grad():
        p_out, s_out = optimizer.step(p_in, s_in, g_in)

        outputs = [p_out[k] for k in keys]
        grad_outputs = [param_cotangents[k].detach() for k in keys]
        if state_cotangents is not None:
            s_out_t = s_out.tensors()
            s_cot_t = state_cotangents.tensors()
            if s_out_t:
                outputs.extend(s_out_t)
                grad_outputs.extend(t.detach() for t in s_cot_t)

        inputs = [*(g_in[k] for k in keys), *(p_in[k] for k in keys), *s_tensors_in]
        d_inputs = torch.autograd.grad(
            outputs,
            inputs,
            grad_outputs=grad_outputs,
            allow_unused=True,
        )

    n = len(keys)
    g_cot = {
        k: (torch.zeros_like(grads[k]) if t is None else t.detach())
        for k, t in zip(keys, d_inputs[:n], strict=True)
    }
    p_cot = {
        k: (torch.zeros_like(params[k]) if t is None else t.detach())
        for k, t in zip(keys, d_inputs[n : 2 * n], strict=True)
    }
    s_cot_list = [
        torch.zeros_like(orig) if t is None else t.detach()
        for orig, t in zip(state.tensors(), d_inputs[2 * n :], strict=True)
    ]
    return g_cot, p_cot, state.with_tensors(s_cot_list)


def tree_add(a: ParamDict, b: ParamDict) -> ParamDict:
    return {k: a[k] + b[k] for k in a}


def tree_apply(tree: ParamDict, fn: Callable[[torch.Tensor], torch.Tensor]) -> ParamDict:
    return {k: fn(v) for k, v in tree.items()}
