"""
what a model carries between tokens when it is sampled from, and how its
forward reads and writes it.

a model that can be decoded does two things:

  decode_plan()     one dict {name: spec} per layer VISIT, in execution order.
                    a looped model runs a layer several times per token and
                    each visit has its own state, so it returns more entries
                    than it has layers.
  forward(state=)   attention goes through `visit.attend`, short convs through
                    `visit.conv`, recurrences through `visit.read` / `write`.
                    state=None is the training path.

the S tokens of a forward always come after whatever the state already holds:
prefill is the call on an empty state, decode is S = 1, and a prompt can be
fed in pieces. rows may be right-padded (`valid`); the state must end up as if
the padding had never been there. nothing here says how state is stored: a
model file never sees a capacity, a slot or a mask.

`ReferenceState` is the simplest storage that satisfies this, written to be
obviously correct rather than fast. fast engines are tested against it, and it
is tested against the full forward (tests/decode_state.py).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import torch


@dataclass(frozen=True)
class KVSpec:
    """keys and values, one pair per past token."""
    heads: int                  # kv heads
    key_dim: int
    value_dim: int
    window: int | None = None   # a query sees itself and the window - 1 tokens before it


@dataclass(frozen=True)
class ConvSpec:
    """the last kernel - 1 inputs of a causal conv; zeros before the first token."""
    width: int
    kernel: int


@dataclass(frozen=True)
class RecurrentSpec:
    """a fixed-size tensor per sequence, replaced at every token; starts at zero."""
    shape: tuple[int, ...]
    dtype: torch.dtype = torch.float32


Spec = KVSpec | ConvSpec | RecurrentSpec
Plan = list[dict[str, Spec]]


class VisitState(Protocol):
    """the state of one layer visit, during one forward."""
    position_ids: torch.Tensor      # (B, S) the real position of each input token
    valid: torch.Tensor | None      # (B, S) bool, False on right padding; None = all real

    def attend(
        self, name: str, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *,
        scale: float | None = None,
        rel_logits: torch.Tensor | None = None,
        sink: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        append k and v, then attend: each query sees its own row's earlier
        tokens and itself, within the spec's window. q (B, H, S, d); k, v
        (B, K, S, d) with K dividing H. returns (B, H, S, value dim).

        scale       multiplies q . k; None = d ** -0.5
        rel_logits  (B, H, S, R): added to the score of the key r tokens back,
                    for r in 0..R-1; keys further back get 0
        sink        (B, H, S): one more logit per query, which takes
                    probability and returns nothing
        """

    def conv(self, name: str, x: torch.Tensor) -> torch.Tensor:
        """
        x (B, S, W) with the kernel - 1 inputs before it in front:
        (B, S + kernel - 1, W). keeps the new tail.
        """

    def read(self, name: str) -> torch.Tensor:
        """a recurrent tensor (B, *shape), as the last write left it."""

    def write(self, name: str, value: torch.Tensor) -> None: ...


class DecodeState(Protocol):
    position_ids: torch.Tensor
    valid: torch.Tensor | None

    def visit(self, index: int) -> VisitState: ...


def attend_dense(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, distance: torch.Tensor,
    allowed: torch.Tensor, *, scale: float | None = None,
    rel_logits: torch.Tensor | None = None, sink: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    `attend` written out with the full score matrix, in fp32. q (B, H, S, d);
    k, v (B, K, T, d); distance (B, S, T) is how many tokens back each key is,
    allowed (B, S, T) bool. every query needs an allowed key or a sink.
    """
    B, H, S, d = q.shape
    k = k.repeat_interleave(H // k.size(1), dim=1)
    v = v.repeat_interleave(H // v.size(1), dim=1)
    scores = (q.float() @ k.float().transpose(-1, -2)) * (d ** -0.5 if scale is None else scale)
    if rel_logits is not None:
        R = rel_logits.size(-1)
        near = (distance >= 0) & (distance < R)
        index = distance.clamp(0, R - 1)[:, None].expand(B, H, S, -1)
        scores = scores + rel_logits.float().gather(-1, index).where(near[:, None], 0.0)
    scores = scores.masked_fill(~allowed[:, None], float("-inf"))
    if sink is not None:
        scores = torch.cat([scores, sink.float().unsqueeze(-1)], dim=-1)
    probs = scores.softmax(dim=-1)[..., : k.size(2)]
    return (probs @ v.float()).to(v.dtype)


class ReferenceState:
    """
    dense storage for a batch of sequences, `capacity` tokens each.

        state = ReferenceState(model.decode_plan(), batch, capacity)
        logits = state.run(model, prompt_ids, valid)    # right-padded prompts
        logits = state.run(model, next_ids)             # (batch, 1), repeated
    """

    def __init__(self, plan: Plan, batch: int, capacity: int):
        self.plan = plan
        self.batch = batch
        self.capacity = capacity
        self.length: torch.Tensor | None = None     # (B,) tokens held
        # (visit, name) -> what the spec stores, created on first use because
        # that is when the dtype and device are known
        self.data: dict[tuple[int, str], object] = {}
        self.position_ids: torch.Tensor | None = None
        self.valid: torch.Tensor | None = None

    def begin(self, ids: torch.Tensor, valid: torch.Tensor | None = None) -> None:
        """the next forward appends `ids` (B, S), where `valid` (right padding: False)."""
        B, S = ids.shape
        assert B == self.batch, f"batch {B}, the state holds {self.batch} rows"
        if self.length is None:
            self.length = torch.zeros(B, dtype=torch.long, device=ids.device)
        if valid is not None:
            valid = valid.bool()
            assert not (valid[:, 1:] & ~valid[:, :-1]).any(), "padding must be on the right"
        count = S if valid is None else valid.sum(1)
        assert (self.length + count).max() <= self.capacity, f"more than {self.capacity} tokens"
        self.position_ids = self.length[:, None] + torch.arange(S, device=ids.device)
        self.valid = valid

    def commit(self) -> None:
        """the forward is over: its real tokens are now held."""
        S = self.position_ids.size(1)
        self.length = self.length + (S if self.valid is None else self.valid.sum(1))

    @torch.no_grad()
    def run(self, model, ids: torch.Tensor, valid: torch.Tensor | None = None, **kwargs):
        self.begin(ids, valid)
        out = model(ids, state=self, **kwargs)
        self.commit()
        return out

    def visit(self, index: int) -> "_ReferenceVisit":
        return _ReferenceVisit(self, index)


class _ReferenceVisit:
    def __init__(self, state: ReferenceState, index: int):
        self.state, self.index = state, index
        self.position_ids, self.valid = state.position_ids, state.valid

    def _spec(self, name: str, kind: type) -> Spec:
        spec = self.state.plan[self.index][name]
        assert isinstance(spec, kind), f"visit {self.index} declares {name!r} as {spec}"
        return spec

    def _real(self, like: torch.Tensor) -> torch.Tensor:
        """(B, S) bool: which of this forward's tokens are real."""
        if self.valid is not None:
            return self.valid
        return torch.ones(self.position_ids.shape, dtype=torch.bool, device=like.device)

    def attend(self, name, q, k, v, *, scale=None, rel_logits=None, sink=None):
        spec = self._spec(name, KVSpec)
        B, T = self.state.batch, self.state.capacity
        for x, dim in ((k, spec.key_dim), (v, spec.value_dim)):
            assert (x.size(1), x.size(3)) == (spec.heads, dim), f"{tuple(x.shape)} for {spec}"
        key = (self.index, name)
        if key not in self.state.data:
            self.state.data[key] = (k.new_zeros(B, spec.heads, T, spec.key_dim),
                                    v.new_zeros(B, spec.heads, T, spec.value_dim))
        keys, values = self.state.data[key]
        row, col = self._real(q).nonzero(as_tuple=True)
        at = self.position_ids[row, col]
        keys[row, :, at] = k[row, :, col]
        values[row, :, at] = v[row, :, col]

        distance = self.position_ids[:, :, None] - torch.arange(T, device=q.device)
        allowed = distance >= 0
        if spec.window is not None:
            allowed = allowed & (distance < spec.window)
        # (a padding query sees stale or empty keys: its output is never used)
        return attend_dense(q, keys, values, distance, allowed,
                            scale=scale, rel_logits=rel_logits, sink=sink)

    def conv(self, name, x):
        spec = self._spec(name, ConvSpec)
        tail = spec.kernel - 1
        key = (self.index, name)
        before = self.state.data.get(key)
        if before is None:
            before = x.new_zeros(x.size(0), tail, spec.width)
        out = torch.cat([before, x], dim=1)
        # the last `tail` inputs up to each row's last real token
        count = self._real(x).sum(1)
        index = count[:, None] + torch.arange(tail, device=x.device)
        self.state.data[key] = out.gather(1, index[:, :, None].expand(-1, -1, spec.width))
        return out

    def read(self, name):
        spec = self._spec(name, RecurrentSpec)
        held = self.state.data.get((self.index, name))
        if held is None:
            return torch.zeros(self.state.batch, *spec.shape, dtype=spec.dtype,
                               device=self.position_ids.device)
        return held

    def write(self, name, value):
        spec = self._spec(name, RecurrentSpec)
        assert value.shape == (self.state.batch, *spec.shape) and value.dtype == spec.dtype, (
            f"{tuple(value.shape)} {value.dtype} for {spec}"
        )
        self.state.data[(self.index, name)] = value


def plan_kinds(plan: Plan) -> Sequence[str]:
    """the kinds of state a plan uses, for messages: e.g. ['ConvSpec', 'KVSpec']."""
    return sorted({type(spec).__name__ for visit in plan for spec in visit.values()})
