"""
looped (depth-recurrent) qwen3: a prelude of ordinary blocks, a core of
blocks applied `num_loops` times with shared weights, then a coda.

    tokens -> prelude -> [core] x num_loops -> coda -> lm_head

effective depth is prelude + core * num_loops + coda at the parameter count
of prelude + core + coda (cf. "Scaling up Test-Time Compute with Latent
Reasoning", Geiping et al. 2025). the loop count can be changed after
training (`model.core.num_loops`) to spend more or less compute per token.

the core is ONE module in `self.blocks`, so fsdp gathers its weights once and
keeps them for every iteration, and compile traces the unrolled loop as one
graph.

what makes more loops at inference worth trying, all off by default (the
defaults are the plain looped model: same state_dict, same outputs):

    loop_dist    the number of loops of each optimizer step is drawn around
                 `num_loops` ("uniform" or "poisson_lognormal", clamped to
                 [loop_min, loop_max]). evaluation runs `num_loops`.
    grad_loops   backprop through the last k loops only; the ones before run
                 without grad, so they cost a forward and no activation
                 memory.
    injection    the prelude's output e enters every loop, not only the
                 first: the state starts at zero (plus noise of
                 `state_init_std`) and a loop's input is "add": state + e,
                 or "linear": W [state, e] (one new weight, in the core).
                 needed with grad_loops, or the prelude would only get a
                 grad through loops that are cut off.

every rank must run the same number of loops in a step: the grads are
averaged, and under fsdp / pp the ranks issue collectives per unit. so the
depth is a pure function of (loop_seed, optimizer step), not a draw from a
rank's rng. the step is counted by `balance_step`, which the trainer calls
once per optimizer step on every rank and whose return value it logs (the
depth used: tokens/s is not comparable between steps of different depth),
and is kept in a buffer so a resume continues the sequence.

compile: a depth that changes would retrace the unrolled loop for every new
value (and dynamo gives up after 8). with any of the options on, the loop
itself is left to python and one iteration is the compiled graph, traced
once with grad and once without.
"""

import hashlib
import math

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from torchure.models.qwen3.qwen3 import Qwen3, Qwen3TransformerBlock

INJECTIONS = ("none", "add", "linear")
LOOP_DISTS = (None, "uniform", "poisson_lognormal")


class LoopedCore(nn.Module):
    """`layers` applied in order, `num_loops` times."""

    def __init__(
        self,
        layers: list[Qwen3TransformerBlock],
        num_loops: int,
        injection: str = "none",
        emb_dim: int | None = None,
        state_init_std: float = 0.0,
    ):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.num_loops = num_loops
        # set per forward by LoopedQwen3.run_block
        self.activation_checkpointing = False
        self.injection = injection
        self.state_init_std = state_init_std
        if injection == "linear":
            self.inject = nn.Linear(2 * emb_dim, emb_dim, bias=False)
        # python runs the loop (see the module docstring). a bool, so the
        # compiled forward is not guarded on the depth
        self.dynamic = injection != "none"
        # set per forward by run_block when dynamic: this forward's loops
        # (None: num_loops) and how many of the last ones keep their grad
        # (None: all)
        self.loops: int | None = None
        self.grad_loops: int | None = None

    def compile_units(self, checkpointing: bool = False) -> list[nn.Module]:
        """
        compile each inner layer when checkpointed or dynamic: dynamo does not
        keep per-layer checkpoint boundaries intact when compiling the unrolled
        outer loop (30.1 -> 9.4 GiB at micro 8 on H100). without checkpointing,
        the unrolled fixed-depth core compiles as one graph.
        """
        return list(self.layers) if (checkpointing or self.dynamic) else [self]

    def forward(self, x, cos, sin, attention_mask=None):
        if self.dynamic:
            return self._dynamic(x, cos, sin, attention_mask)
        for _ in range(self.num_loops):
            for layer in self.layers:
                # checkpoint per block application: checkpointing the whole
                # core would recompute (and hold) every iteration at once
                if self.activation_checkpointing:
                    x = checkpoint(layer, x, cos, sin, attention_mask, use_reentrant=False)
                else:
                    x = layer(x, cos, sin, attention_mask)
        return x

    def depth(self) -> tuple[int, int]:
        """(loops, loops that keep their grad) of the next forward."""
        loops = self.num_loops if self.loops is None else self.loops
        return loops, loops if self.grad_loops is None else min(self.grad_loops, loops)

    # not traced, but what it calls is: the trainer compiles `forward`, and
    # tracing this frame would unroll the loop again
    @torch.compiler.disable(recursive=False)
    def _dynamic(self, e, cos, sin, attention_mask):
        loops, grad_loops = self.depth()
        grad = torch.is_grad_enabled()
        state = e
        if self.injection != "none":
            state = torch.zeros_like(e)
            if self.state_init_std:
                state = state.normal_(std=self.state_init_std)
        for i in range(loops):
            with torch.set_grad_enabled(grad and i >= loops - grad_loops):
                state = self.one_loop(state, e, cos, sin, attention_mask)
        return state

    def decode(self, x, cos, sin, state, visit: int):
        """`forward` at num_loops, each layer visit with its own state."""
        e, x = x, (torch.zeros_like(x) if self.injection != "none" else x)
        for _ in range(self.num_loops):
            x = self.injected(x, e)
            for layer in self.layers:
                x = layer(x, cos, sin, None, state.visit(visit))
                visit += 1
        return x, visit

    def injected(self, state, e):
        """a loop's input: the state so far with the prelude's output e added."""
        if self.injection == "add":
            return state + e
        if self.injection == "linear":
            return self.inject(torch.cat([state, e], dim=-1))
        return state

    def one_loop(self, state, e, cos, sin, attention_mask):
        x = self.injected(state, e)
        for layer in self.layers:
            if self.activation_checkpointing and torch.is_grad_enabled():
                x = checkpoint(layer, x, cos, sin, attention_mask, use_reentrant=False)
            else:
                x = layer(x, cos, sin, attention_mask)
        return x


class LoopedQwen3(Qwen3):
    def __init__(
        self,
        prelude_layers: int,
        core_layers: int,
        num_loops: int,
        coda_layers: int,
        num_heads: int,
        num_kv_heads: int,
        emb_dim: int,
        head_dim: int,
        vocab_size: int,
        ffn_dim: int | None = None,
        norm_eps: float = 1e-6,
        causal: bool = True,
        # random-depth training: None (always num_loops), "uniform" or
        # "poisson_lognormal". loop_min / loop_max clamp the draw (defaults
        # 1 and 2 * num_loops - 1, which keeps the uniform mean at num_loops)
        loop_dist: str | None = None,
        loop_min: int | None = None,
        loop_max: int | None = None,
        # the lognormal's sigma (Geiping et al. use 0.5)
        loop_sigma: float = 0.5,
        loop_seed: int = 0,
        # backprop through the last `grad_loops` loops only (None: all)
        grad_loops: int | None = None,
        # "none" | "add" | "linear": how the prelude's output enters each loop
        injection: str = "none",
        # std of the noise the state starts from (injection only; 0: zeros)
        state_init_std: float = 0.0,
    ):
        assert injection in INJECTIONS, f"injection {injection!r} is not one of {INJECTIONS}"
        assert loop_dist in LOOP_DISTS, f"loop_dist {loop_dist!r} is not one of {LOOP_DISTS}"
        assert grad_loops is None or grad_loops >= 1, "grad_loops must be at least 1"
        assert grad_loops is None or injection != "none", (
            "grad_loops needs injection: without it the prelude and the embedding "
            "only get a grad through the loops that are cut off"
        )
        assert not state_init_std or injection != "none", "state_init_std needs injection"
        num_layers = prelude_layers + core_layers + coda_layers
        super().__init__(
            num_layers, num_heads, num_kv_heads, emb_dim, head_dim, vocab_size,
            ffn_dim, norm_eps, causal,
        )
        blocks = list(self.blocks)
        prelude = blocks[:prelude_layers]
        core = blocks[prelude_layers:prelude_layers + core_layers]
        coda = blocks[prelude_layers + core_layers:]
        looped = LoopedCore(core, num_loops, injection, emb_dim, state_init_std)
        looped.dynamic = looped.dynamic or loop_dist is not None
        self.blocks = nn.ModuleList([*prelude, looped, *coda])
        # an index, not a submodule attribute: registering the core twice
        # would duplicate its weights in the state_dict
        self.core_index = prelude_layers
        self.depth = prelude_layers + core_layers * num_loops + coda_layers

        self.loop_dist = loop_dist
        # what the draw is centred on: the configured num_loops, also on a
        # pipeline stage that doesn't hold the core
        self.mean_loops = num_loops
        self.loop_min = 1 if loop_min is None else loop_min
        self.loop_max = 2 * num_loops - 1 if loop_max is None else loop_max
        assert 1 <= self.loop_min <= self.loop_max, (self.loop_min, self.loop_max)
        self.loop_sigma = loop_sigma
        self.loop_seed = loop_seed
        self.grad_loops = grad_loops
        if loop_dist is not None:
            # optimizer steps taken. only there with random depth, so the
            # plain model's state_dict is what it always was
            self.register_buffer("loop_step", torch.zeros(1, dtype=torch.long))
        # the python copy of loop_step (None: read the buffer, after an init
        # or a load) and the depth drawn for it
        self._step: int | None = None
        self._loops: int | None = None

    @property
    def core(self) -> LoopedCore:
        # (an nn.Identity on a pipeline stage that doesn't hold the core)
        return self.blocks[self.core_index]

    def init_weights(self, std: float = 0.02) -> None:
        super().init_weights(std)
        if self.loop_dist is not None:
            self.loop_step.zero_()
            self._step = self._loops = None

    def load_state_dict(self, state_dict, *args, **kwargs):
        if self.loop_dist is not None:
            if "loop_step" not in state_dict:
                # a checkpoint trained at fixed depth: the sequence starts here
                state_dict = {**state_dict, "loop_step": torch.zeros_like(self.loop_step)}
            self._step = self._loops = None
        return super().load_state_dict(state_dict, *args, **kwargs)

    def sample_loops(self, step: int) -> int:
        """
        the loops of optimizer step `step`: the same on every rank, device
        and resume, because it only depends on (loop_seed, step).
        """
        if self.loop_dist is None:
            return self.mean_loops
        digest = hashlib.sha256(f"{self.loop_seed}:{step}".encode()).digest()
        g = torch.Generator().manual_seed(int.from_bytes(digest[:7], "little"))
        if self.loop_dist == "uniform":
            loops = int(torch.randint(self.loop_min, self.loop_max + 1, (), generator=g))
        else:
            # rate ~ lognormal with mean num_loops, loops ~ poisson(rate)
            sigma = self.loop_sigma
            tau = math.log(self.mean_loops) - sigma**2 / 2 + sigma * float(torch.randn((), generator=g))
            loops = int(torch.poisson(torch.tensor(math.exp(tau), dtype=torch.float64), generator=g))
        return min(max(loops, self.loop_min), self.loop_max)

    def train_loops(self) -> int:
        """the loops of the current optimizer step."""
        if self._step is None:
            self._step = int(self.loop_step) if self.loop_dist is not None else 0
        if self._loops is None:
            self._loops = self.sample_loops(self._step)
        return self._loops

    def balance_step(self, reduce=None) -> dict[str, torch.Tensor]:
        """
        once per optimizer step (the trainer's per-step model hook): returns
        the depth the step ran, for the log, and moves on to the next step's.
        """
        if self.loop_dist is None:
            return {}
        loops = self.train_loops()
        self._step += 1
        self._loops = None
        self.loop_step.fill_(self._step)
        metrics = {"loops": torch.tensor(float(loops))}
        if self.grad_loops is not None:
            metrics["grad_loops"] = torch.tensor(float(min(loops, self.grad_loops)))
        return metrics

    def transformer_blocks(self) -> list[Qwen3TransformerBlock]:
        out = []
        for block in self.blocks:
            if isinstance(block, LoopedCore):
                out += list(block.layers)
            elif not isinstance(block, nn.Identity):
                out.append(block)
        return out

    def tp_plan(self, tp_size: int, vocab_parallel: bool = True) -> dict[str, list[nn.Module]]:
        plan = super().tp_plan(tp_size, vocab_parallel)
        core = self.core
        if isinstance(core, LoopedCore) and core.injection == "linear":
            # a replicated weight on the residual stream, as the block norms
            plan["seq_local"].append(core.inject)
        return plan

    def pp_plan(self) -> dict:
        """
        the core is one block of `self.blocks` but runs its layers num_loops
        times, so stages are cut by cost, not by block count. (with random
        depth: by the configured num_loops, about the mean.)
        """
        costs = [
            len(block.layers) * block.num_loops if isinstance(block, LoopedCore) else 1
            for block in self.blocks
        ]
        return {**super().pp_plan(), "costs": costs}

    def decode_plan(self) -> list[dict]:
        """
        prelude, then core layers x num_loops, then coda: loops share weights,
        not keys. reads the current num_loops, so changing it needs a new state.
        """
        if not self.causal:
            raise NotImplementedError("a bidirectional model has no next token to decode")
        if self.core.state_init_std:
            raise NotImplementedError(
                "state_init_std draws new noise in every forward, so a token's keys would "
                "not be the ones a later forward recomputes"
            )
        plan = []
        for block in self.blocks:
            layers = list(block.layers) * block.num_loops if isinstance(block, LoopedCore) else [block]
            plan += [{"kv": layer.gqa.kv_spec()} for layer in layers]
        return plan

    def decode_block(self, block, x, cos, sin, state, visit):
        if isinstance(block, LoopedCore):
            return block.decode(x, cos, sin, state, visit)
        return super().decode_block(block, x, cos, sin, state, visit)

    def run_block(self, block: nn.Module, x: torch.Tensor, *args) -> torch.Tensor:
        if isinstance(block, LoopedCore):
            block.activation_checkpointing = (
                self.activation_checkpointing and torch.is_grad_enabled()
            )
            if block.dynamic:
                # evaluation runs num_loops, whatever training drew
                random = self.training and self.loop_dist is not None
                block.loops = self.train_loops() if random else None
                block.grad_loops = self.grad_loops
            return block(x, *args)
        return super().run_block(block, x, *args)
