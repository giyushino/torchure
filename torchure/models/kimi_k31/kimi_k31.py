"""
self contained kimi k3.1, scaled down to ~4b total params

the real kimi-k3.1-pro is 2.8t total / 104b active: 93 layers at hidden
7168, 69 kda + 24 gated (dsa) mla layers, 896 routed experts (top-16) +
2 shared in a 3584-wide latent moe, situ-glu everywhere, block attention
residuals (block size 12), 163840 vocab, untied head. this file keeps the
architecture and scales every width/depth/count down (see KimiK31 for the
scaled defaults; `__main__` prints the exact total / active counts):

  - hybrid attention, 3 kda : 1 mla repeating, final layer mla (k3 uses
    1-based full layers 4, 8, ..., 92, 93)
  - kda (kimi delta attention): causal short conv (k=4) + silu on q/k/v,
    l2-normed q/k, per-channel forget gate alpha in (0, 1) with a -5 log
    floor, sigmoid beta write gate, recurrent gated delta rule
        S <- (I - beta k k^T) diag(alpha) S + beta k v^T,  o = S^T q
    gated rmsnorm on the output. no rope in kda (nope).
  - mla: low-rank q/kv compression, nope (128) + rope (64) qk dims, v 128,
    per-head sigmoid output gate. optional dsa: a learned indexer scores
    positions and each query attends to its top-k (off by default; at the
    scaled context it is an inference optimisation, not a quality lever)
  - latent moe: hidden -> down to latent (0.5x) -> latent norm -> routed
    situ experts -> up to hidden; shared experts run on the hidden stream
    in parallel. sigmoid router, top-k renormalised. load balancing is
    aux-loss free: a router bias buffer steers the top-k choice and is
    moved by a balancing rule, not by gradient (see balance_step)
  - situ-glu: beta1*tanh(g/beta1) * sigmoid(g) * beta2*tanh(u/beta2),
    beta1=4, beta2=25, so outputs are bounded by 100
  - block attention residuals: sublayer outputs sum into a per-block
    partial; before each sublayer the input is a softmax mix (learned
    per-sublayer pseudo-query w over rmsnormed sources) of the embedding,
    the completed block sums, and the current partial
  - first layer is dense (first_k_dense_replace=1 in the real config)

the kda recurrence is solved chunkwise: triton kernels on cuda when
`triton_kernels` is on (`kda_triton.py`), pure pytorch `_kda_scan` otherwise.
the routed experts are one stacked bank driven by a sort and a grouped matmul
(`models/moe.py`).

trainer contract, same as qwen3: `blocks`, `norm`, `lm_head.weight`,
`init_weights()`, `tp_plan()`, `activation_checkpointing`,
forward(..., return_final_hidden=True). tp is vocab-only (see tp_plan); the
scaling paths are fsdp/dp over `blocks` and expert parallel over the routed
experts (`ep_plan`, parallelism/expert_parallel.py).
"""

from functools import partial
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from torchure.models.decode_state import (
    ConvSpec,
    DecodeState,
    KVSpec,
    Plan,
    RecurrentSpec,
    VisitState,
)
from torchure.models.kimi_k31.kda_triton import can_use_triton_kda, kda_scan_triton
from torchure.models.layers import (
    LanguageModel,
    RotaryEmbedding,
    apply_rotary,
    positions,
    to_compute_dtype,
)
from torchure.models.moe import (
    ExpertBank,
    GroupedLinear,
    allow_compiled_graphs,
    balance_router_bias,
    sort_by_expert,
)


def situ_glu(gate: torch.Tensor, up: torch.Tensor, beta: float, linear_beta: float) -> torch.Tensor:
    return (beta * torch.tanh(gate / beta) * torch.sigmoid(gate)) * (
        linear_beta * torch.tanh(up / linear_beta)
    )


class SiTUMLP(nn.Module):
    def __init__(self, in_dim: int, ffn_dim: int, out_dim: int, beta: float, linear_beta: float):
        super().__init__()
        self.beta = beta
        self.linear_beta = linear_beta
        self.gate_proj = nn.Linear(in_dim, ffn_dim, bias=False)
        self.up_proj = nn.Linear(in_dim, ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, out_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(
            situ_glu(self.gate_proj(x), self.up_proj(x), self.beta, self.linear_beta)
        )


# timesteps per chunk, and per sub-block inside a chunk (see _kda_scan)
KDA_CHUNK = 64
KDA_SUB = 16


def _kda_reference(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    log_alpha: torch.Tensor, beta: torch.Tensor,
) -> torch.Tensor:
    """
    the gated delta rule one timestep at a time, exactly as written:

        S <- (I - beta k k^T) diag(alpha) S + beta k v^T,   o = S^T q

    q/k/v (B, S, H, D), log_alpha (B, S, H, D) <= 0, beta (B, S, H). slow and
    memory hungry under autograd; `_kda_scan` is what the model runs, and is
    tested against this.
    """
    B, S, H, D = q.shape
    state = torch.zeros(B, H, D, D, device=q.device, dtype=q.dtype)
    q = q * (D ** -0.5)
    alpha = log_alpha.exp()
    outs = []
    for t in range(S):
        k_t, v_t = k[:, t], v[:, t]                       # (B, H, D)
        state = state * alpha[:, t].unsqueeze(-1)         # per-channel decay
        pred = (state * k_t.unsqueeze(-1)).sum(dim=-2)    # S^T k_t
        delta = beta[:, t].unsqueeze(-1) * (v_t - pred)
        state = state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        outs.append((state * q[:, t].unsqueeze(-1)).sum(dim=-2))
    return torch.stack(outs, dim=1)


def _kda_intra(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor,
    beta: torch.Tensor, sub: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    everything inside each chunk that doesn't depend on the incoming state,
    for all chunks at once. q/k/v/g (B, H, N, C, D) with g the log decay
    accumulated from the chunk's start, beta (B, H, N, C).

    returns, per chunk, what _kda_scan's state loop needs:
        u0, wk   the chunk's writes are u = u0 - wk @ S0
        out0, p  its outputs are out0 + p @ S0
        kl       k decayed to the chunk's end: S_end = exp(g_end) S0 + kl^T u
    """
    C = q.shape[-2]
    # a[t, i] = sum_d k_t[d] exp(g_t[d] - g_i[d]) k_i[d] for i <= t, and aq
    # the same with q_t. across two sub-blocks the decay factors through the
    # first step r of the later one, exp(g_t - g_r) * exp(g_r - g_i), both
    # <= 1, so it is a plain matmul. within a sub-block it is formed pairwise
    # (exp of a difference <= 0), which never overflows
    a_rows, aq_rows = [], []
    for start in range(0, C, sub):
        rows = slice(start, start + sub)
        g_r = g[..., start:start + 1, :]
        kt = k[..., rows, :] * (g[..., rows, :] - g_r).exp()
        qt = q[..., rows, :] * (g[..., rows, :] - g_r).exp()
        ki = k[..., :start, :] * (g_r - g[..., :start, :]).exp()
        w = (g[..., rows, None, :] - g[..., None, rows, :]).clamp(max=0).exp()
        kk = k[..., rows, :]
        diag_a = torch.einsum("...td,...tid,...id->...ti", kk, w, kk)
        diag_q = torch.einsum("...td,...tid,...id->...ti", q[..., rows, :], w, kk)
        a_rows.append(torch.cat([kt @ ki.transpose(-1, -2), diag_a], dim=-1))
        aq_rows.append(torch.cat([qt @ ki.transpose(-1, -2), diag_q], dim=-1))
    def square(rows: list[torch.Tensor]) -> torch.Tensor:
        return torch.cat([F.pad(r, (0, C - r.shape[-1])) for r in rows], dim=-2)

    a = square(a_rows).tril(-1)
    aq = square(aq_rows).tril()

    # the writes solve (I + diag(beta) a) u = diag(beta) (v - (exp(g) k) S0);
    # split into the part without S0 (u0) and the part times S0 (wk)
    system = a * beta.unsqueeze(-1)
    decay = g.exp()
    rhs = beta.unsqueeze(-1) * torch.cat([v, k * decay], dim=-1)
    sol = torch.linalg.solve_triangular(system, rhs, upper=False, unitriangular=True)
    u0, wk = sol.split([v.shape[-1], k.shape[-1]], dim=-1)

    # o_t = (exp(g_t) q_t) S0 + sum_{i<=t} aq[t, i] u_i
    out0 = aq @ u0
    p = q * decay - aq @ wk
    kl = k * (g[..., -1:, :] - g).exp()
    return u0, wk, out0, p, kl


# compiled on its own (the scan around it is compiler-disabled): eager, the
# pairwise decay's elementwise ops dominate. at B=8, S=4096, H=16, D=128,
# fwd+bwd on an h100: 213 ms eager, 128 ms compiled
_kda_intra_compiled = torch.compile(_kda_intra, dynamic=False)


@torch.compiler.disable
def _kda_scan(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    log_alpha: torch.Tensor, beta: torch.Tensor,
    chunk: int = KDA_CHUNK, state: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """
    the gated delta rule over a sequence (see _kda_reference), in chunks.
    q/k/v (B, S, H, D), log_alpha (B, S, H, D) <= 0, beta (B, S, H). the state
    is (B, H, D, D), kept in fp32.

    within a chunk the writes solve a small triangular system (_kda_intra);
    that, and everything else not involving the state, runs for all chunks
    at once. only the state is carried chunk to chunk, two small matmuls per
    chunk, and the outputs then take one batched matmul against every
    chunk's incoming state.

    state: what earlier tokens left (decoding). the scan starts from it
    instead of zeros and returns (out, the state after the last step).
    """
    B, S, H, D = q.shape
    resumed = state is not None
    # (the kernel starts from zeros and doesn't return its state)
    if not resumed and can_use_triton_kda(q, v, chunk):
        return kda_scan_triton(q, k, v, log_alpha, beta, chunk)
    sub = KDA_SUB if chunk % KDA_SUB == 0 else chunk
    n = -(-S // chunk)
    pad = n * chunk - S

    def chunks(t: torch.Tensor) -> torch.Tensor:
        # (B, S, H, ...) -> (B, H, N, C, ...), zero-padded at the end. a
        # padded step writes nothing (k = beta = 0) and doesn't decay
        t = t.float().transpose(1, 2)
        if pad:
            t = F.pad(t, (0, 0) * (t.dim() - 3) + (0, pad))
        return t.reshape(B, H, n, chunk, *t.shape[3:])

    q = chunks(q) * (D ** -0.5)
    k, v, log_alpha, beta = (chunks(t) for t in (k, v, log_alpha, beta))
    g = log_alpha.cumsum(dim=3)
    intra = _kda_intra_compiled if q.is_cuda else _kda_intra
    u0, wk, out0, p, kl = intra(q, k, v, g, beta, sub)
    end_decay = g[..., -1, :].exp().unsqueeze(-1)                  # (B, H, N, D, 1)

    if not resumed:
        state = q.new_zeros(B, H, D, D)
    # unbind once: indexing each chunk separately makes backward scatter
    # into a fresh full-sequence gradient for every chunk. only the incoming
    # states are needed, so skip the last chunk's outgoing update (unless the
    # caller wants the final state).
    writes, reads, keys, decays = (t.unbind(2) for t in (u0, wk, kl, end_decay))
    states = [state]
    for c in range(n if resumed else n - 1):
        u = writes[c] - reads[c] @ state
        state = decays[c] * state + keys[c].transpose(-1, -2) @ u
        states.append(state)
    out = out0 + p @ torch.stack(states[:n], dim=2)                # (B, H, N, C, D)
    out = out.reshape(B, H, n * chunk, -1)[:, :, :S].transpose(1, 2)
    return (out, state) if resumed else out


def _kda_step(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    log_alpha: torch.Tensor, beta: torch.Tensor, state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    one token of _kda_reference from a given fp32 state: (out, new state),
    all inputs as _kda_scan's with S = 1. products and sums rather than
    matmuls, which autocast would run in bf16; it compiles as part of the block.
    """
    q, k, v, beta = (t[:, 0].float() for t in (q, k, v, beta))     # (B, H, D), beta (B, H)
    q = q * (q.shape[-1] ** -0.5)
    state = state * log_alpha[:, 0].float().exp().unsqueeze(-1)
    pred = (state * k.unsqueeze(-1)).sum(dim=-2)
    delta = beta.unsqueeze(-1) * (v - pred)
    state = state + k.unsqueeze(-1) * delta.unsqueeze(-2)
    return (state * q.unsqueeze(-1)).sum(dim=-2).unsqueeze(1), state


@torch.compiler.disable
def _kda_scan_checkpointed(*args: torch.Tensor) -> torch.Tensor:
    """
    _kda_scan with its intermediates recomputed in backward instead of
    stored. the scan has no params, so this is a plain function checkpoint.
    """
    return checkpoint(_kda_scan, *args, use_reentrant=False)


class KimiDeltaAttention(nn.Module):
    def __init__(
        self,
        emb_dim: int,
        num_heads: int,
        head_dim: int,
        norm_eps: float = 1e-5,
        conv_kernel: int = 4,
        gate_lower_bound: float = -5.0,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.gate_lower_bound = gate_lower_bound
        # set by KimiK31 (`checkpoint_kda`)
        self.checkpoint_scan = False
        width = num_heads * head_dim

        self.q_proj = nn.Linear(emb_dim, width, bias=False)
        self.k_proj = nn.Linear(emb_dim, width, bias=False)
        self.v_proj = nn.Linear(emb_dim, width, bias=False)
        self.o_proj = nn.Linear(width, emb_dim, bias=False)
        # depthwise causal short convs on q/k/v
        self.q_conv = nn.Conv1d(width, width, conv_kernel, groups=width, bias=False)
        self.k_conv = nn.Conv1d(width, width, conv_kernel, groups=width, bias=False)
        self.v_conv = nn.Conv1d(width, width, conv_kernel, groups=width, bias=False)
        # per-channel forget gate (full-rank, as in the real config)
        self.gate_proj = nn.Linear(emb_dim, width, bias=False)
        self.dt_bias = nn.Parameter(torch.zeros(width))
        self.A_log = nn.Parameter(torch.full((num_heads, head_dim), math.log(8.0)))
        self.beta_proj = nn.Linear(emb_dim, num_heads, bias=False)
        # gated output norm
        self.out_gate_proj = nn.Linear(emb_dim, width, bias=False)
        self.out_norm = nn.RMSNorm(head_dim, eps=norm_eps)

    def state_specs(self) -> dict:
        width = self.num_heads * self.head_dim
        convs = {"q": self.q_conv, "k": self.k_conv, "v": self.v_conv}
        return {
            **{name: ConvSpec(width, conv.kernel_size[0]) for name, conv in convs.items()},
            "s": RecurrentSpec((self.num_heads, self.head_dim, self.head_dim)),
        }

    def _decode_scan(self, state: VisitState, q, k, v, log_alpha, beta) -> torch.Tensor:
        """the scan from the state earlier tokens left, leaving the new one."""
        if state.valid is not None:
            # a padded step neither writes nor decays: the state at the end of
            # the row is the one at its last real token
            real = state.valid[:, :, None]
            k = k * real.unsqueeze(-1)
            log_alpha = log_alpha * real.unsqueeze(-1)
            beta = beta * real
        before = state.read("s")
        if q.shape[1] == 1:
            out, after = _kda_step(q, k, v, log_alpha, beta, before)
        else:
            # the state is fp32: no autocast on the matmuls that update it
            with torch.autocast(q.device.type, enabled=False):
                out, after = _kda_scan(q, k, v, log_alpha, beta, state=before)
        state.write("s", after)
        return out

    def _conv(self, conv: nn.Conv1d, x: torch.Tensor, state: VisitState | None = None,
              name: str = "") -> torch.Tensor:
        # x (B, S, W) -> causal depthwise conv -> (B, S, W). written as a
        # window product instead of F.conv1d so inductor fuses it with silu
        # and avoids cudnn's slow depthwise backward
        k = conv.kernel_size[0]
        x = F.pad(x, (0, 0, k - 1, 0)) if state is None else state.conv(name, x)
        win = x.unfold(1, k, 1)
        return (win * conv.weight[:, 0, :].to(x.dtype)).sum(dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        state: VisitState | None = None,
    ) -> torch.Tensor:
        # kda uses no rope (cos / sin are ignored) and can't apply a padding
        # mask, so only the packed path (attention_mask=None) is supported
        B, S, _ = x.shape
        H, D = self.num_heads, self.head_dim

        def heads(y: torch.Tensor) -> torch.Tensor:
            return y.reshape(B, S, H, D)

        q = heads(F.silu(self._conv(self.q_conv, self.q_proj(x), state, "q")))
        k = heads(F.silu(self._conv(self.k_conv, self.k_proj(x), state, "k")))
        v = heads(self._conv(self.v_conv, self.v_proj(x), state, "v"))
        q = F.normalize(q.float(), p=2, dim=-1).to(x.dtype)
        k = F.normalize(k.float(), p=2, dim=-1).to(x.dtype)

        gate = self.gate_proj(x).reshape(B, S, H, D)
        log_alpha = -torch.exp(self.A_log)[None, None] * F.softplus(
            gate.float() + self.dt_bias.reshape(1, 1, H, D)
        )
        log_alpha = log_alpha.clamp_min(self.gate_lower_bound)
        beta = torch.sigmoid(self.beta_proj(x))

        if state is None:
            checkpointed = self.checkpoint_scan and torch.is_grad_enabled()
            scan = _kda_scan_checkpointed if checkpointed else _kda_scan
            out = scan(q, k, v, log_alpha, beta).to(x.dtype)  # (B, S, H, D)
        else:
            out = self._decode_scan(state, q, k, v, log_alpha, beta).to(x.dtype)
        out = self.out_norm(out.reshape(B, S, H, D))
        out = out * torch.sigmoid(self.out_gate_proj(x).reshape(B, S, H, D))
        return self.o_proj(out.reshape(B, S, H * D))


class MultiHeadLatentAttention(nn.Module):
    """gated mla; optional learned dsa indexer restricting each query's keys."""

    def __init__(
        self,
        emb_dim: int,
        num_heads: int,
        qk_nope_dim: int = 128,
        qk_rope_dim: int = 64,
        v_head_dim: int = 128,
        q_lora_rank: int = 512,
        kv_lora_rank: int = 256,
        norm_eps: float = 1e-5,
        dsa_topk: int | None = None,
        dsa_index_heads: int = 8,
        dsa_index_dim: int = 64,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.qk_nope_dim = qk_nope_dim
        self.qk_rope_dim = qk_rope_dim
        self.v_head_dim = v_head_dim
        self.dsa_topk = dsa_topk
        # decoding only: which form of the keys and values to cache (_attend_compact)
        self.compact = True

        self.q_down = nn.Linear(emb_dim, q_lora_rank, bias=False)
        self.q_norm = nn.RMSNorm(q_lora_rank, eps=norm_eps)
        self.q_up = nn.Linear(q_lora_rank, num_heads * (qk_nope_dim + qk_rope_dim), bias=False)
        self.kv_down = nn.Linear(emb_dim, kv_lora_rank + qk_rope_dim, bias=False)
        self.kv_norm = nn.RMSNorm(kv_lora_rank, eps=norm_eps)
        self.kv_up = nn.Linear(kv_lora_rank, num_heads * (qk_nope_dim + v_head_dim), bias=False)
        self.o_proj = nn.Linear(num_heads * v_head_dim, emb_dim, bias=False)
        self.out_gate = nn.Linear(emb_dim, num_heads, bias=False)

        if dsa_topk is not None:
            self.index_q = nn.Linear(emb_dim, dsa_index_heads * dsa_index_dim, bias=False)
            self.index_k = nn.Linear(emb_dim, dsa_index_dim, bias=False)
            self.index_k_norm = nn.RMSNorm(dsa_index_dim, eps=norm_eps)
            self.dsa_index_heads = dsa_index_heads
            self.dsa_index_dim = dsa_index_dim

    def state_specs(self) -> dict:
        if self.dsa_topk is not None:
            raise NotImplementedError("decoding doesn't support mla's dsa_topk")
        rope, nope = self.qk_rope_dim, self.qk_nope_dim
        if self.compact:
            rank = self.kv_up.in_features
            return {"kv": KVSpec(1, rank + rope, rank)}
        return {"kv": KVSpec(self.num_heads, nope + rope, self.v_head_dim)}

    def _attend_compact(self, state: VisitState, q_nope, q_rope, latent, k_rope, scale):
        """
        the same attention with the normed latent cached instead of the
        per-head keys and values kv_up makes of it. a head's key is
        W_k latent, so its score q . (W_k latent) is (W_k^T q) . latent: move
        W_k to the query and W_v to the output, and every head shares one key
        and value. 16x smaller at the default shape.
        """
        H, nope = self.num_heads, self.qk_nope_dim
        up = self.kv_up.weight.reshape(H, nope + self.v_head_dim, -1)
        w_k, w_v = up[:, :nope], up[:, nope:]                       # (H, out, rank)
        latent = latent.unsqueeze(1)                                # (B, 1, S, rank)
        out = state.attend(
            "kv", torch.cat([q_nope @ w_k, q_rope], dim=-1),
            torch.cat([latent, k_rope], dim=-1), latent, scale=scale,
        )
        return out @ w_v.transpose(-1, -2)

    def _dsa_mask(self, x: torch.Tensor, S: int) -> torch.Tensor:
        """(B, 1, S, S) bool mask: causal and within each query's top-k."""
        B = x.size(0)
        qi = self.index_q(x).reshape(B, S, self.dsa_index_heads, self.dsa_index_dim)
        qi = qi.transpose(1, 2)                                    # (B, Hi, S, Di)
        ki = self.index_k_norm(self.index_k(x))                    # (B, S, Di)
        scores = torch.einsum("bhid,bsd->bhis", qi.float(), ki.float())
        scores = scores.mean(dim=1) * (self.dsa_index_dim ** -0.5)  # (B, S, S)
        causal = torch.ones(S, S, dtype=torch.bool, device=x.device).tril()
        scores = scores.masked_fill(~causal[None], float("-inf"))
        topk = min(self.dsa_topk, S)
        picked = scores.topk(topk, dim=-1).indices                 # (B, S, topk)
        mask = torch.zeros(B, S, S, dtype=torch.bool, device=x.device)
        mask.scatter_(-1, picked, True)
        return (mask & causal[None])[:, None]

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        state: VisitState | None = None,
    ) -> torch.Tensor:
        B, S, _ = x.shape
        H = self.num_heads

        q = self.q_up(self.q_norm(self.q_down(x)))
        q = q.reshape(B, S, H, self.qk_nope_dim + self.qk_rope_dim).transpose(1, 2)
        q_nope, q_rope = q.split([self.qk_nope_dim, self.qk_rope_dim], dim=-1)

        kv_raw = self.kv_down(x)
        kv_latent, k_rope = kv_raw.split(
            [kv_raw.size(-1) - self.qk_rope_dim, self.qk_rope_dim], dim=-1
        )
        kv_latent = self.kv_norm(kv_latent)

        # rope only on the rope slices; k_rope is one shared head, broadcast
        q_rope = apply_rotary(q_rope, cos, sin)
        k_rope = apply_rotary(k_rope.reshape(B, S, 1, self.qk_rope_dim).transpose(1, 2), cos, sin)
        scale = (self.qk_nope_dim + self.qk_rope_dim) ** -0.5
        if state is not None and self.compact:
            out = self._attend_compact(state, q_nope, q_rope, kv_latent, k_rope, scale)
            return self._project_out(x, out)

        kv = self.kv_up(kv_latent)
        kv = kv.reshape(B, S, H, self.qk_nope_dim + self.v_head_dim).transpose(1, 2)
        k_nope, v = kv.split([self.qk_nope_dim, self.v_head_dim], dim=-1)
        Q = torch.cat([q_nope, q_rope], dim=-1)
        K = torch.cat([k_nope, k_rope.expand(-1, H, -1, -1)], dim=-1)

        if state is not None:
            out = state.attend("kv", Q, K, v, scale=scale)
        elif attention_mask is None and self.dsa_topk is None:
            out = F.scaled_dot_product_attention(Q, K, v, is_causal=True, scale=scale)
        else:
            causal = torch.ones(S, S, dtype=torch.bool, device=x.device).tril()
            attn_mask = causal[None, None].expand(B, 1, S, S)
            if self.dsa_topk is not None and S > self.dsa_topk:
                attn_mask = attn_mask & self._dsa_mask(x, S)
            if attention_mask is not None:
                attn_mask = attn_mask & attention_mask.bool()[:, None, None, :]
            out = F.scaled_dot_product_attention(Q, K, v, attn_mask=attn_mask, scale=scale)

        return self._project_out(x, out)

    def _project_out(self, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        """gate each head of out (B, H, S, v) from the layer input, and project."""
        B, H, S, _ = out.shape
        gate = torch.sigmoid(self.out_gate(x)).reshape(B, S, H, 1).transpose(1, 2)
        out = (out * gate).transpose(1, 2).reshape(B, S, H * self.v_head_dim)
        return self.o_proj(out)


class LatentMoE(nn.Module):
    def __init__(
        self,
        emb_dim: int,
        latent_dim: int,
        moe_dim: int,
        num_experts: int,
        experts_per_token: int,
        num_shared_experts: int,
        shared_dim: int,
        beta: float,
        linear_beta: float,
        norm_eps: float = 1e-5,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.experts_per_token = experts_per_token
        self.down_proj = nn.Linear(emb_dim, latent_dim, bias=False)
        self.latent_norm = nn.RMSNorm(latent_dim, eps=norm_eps)
        self.up_proj = nn.Linear(latent_dim, emb_dim, bias=False)
        self.router = nn.Linear(latent_dim, num_experts, bias=False)
        # aux-loss-free balancing: added to the scores only to pick experts,
        # and moved by KimiK31.balance_step, not by gradient
        self.register_buffer("router_bias", torch.zeros(num_experts))
        # tokens each expert got since the last balance_step
        self.register_buffer("load", torch.zeros(num_experts), persistent=False)
        self.experts = ExpertBank(
            num_experts, latent_dim, moe_dim, latent_dim,
            partial(situ_glu, beta=beta, linear_beta=linear_beta),
        )
        self.shared_experts = nn.ModuleList(
            SiTUMLP(emb_dim, shared_dim, emb_dim, beta, linear_beta)
            for _ in range(num_shared_experts)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, _ = x.shape
        # (the norm's fp32 gain makes z fp32 with fp32 weights, i.e. on one gpu
        # or ddp; the bank's grouped gemm is bf16 only, and its fallback is a
        # python loop over the experts: 60 ms vs 5 ms per layer at 4 x 4096)
        z = to_compute_dtype(self.latent_norm(self.down_proj(x))).reshape(B * S, -1)
        probs = torch.sigmoid(self.router(z).float())
        _, indices = (probs + self.router_bias.float()).topk(self.experts_per_token, dim=-1)
        # mixing weights come from the unbiased scores of the picked experts
        picked = probs.gather(-1, indices)
        weights = picked / picked.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        # the (token, expert) pairs, grouped by expert
        token, slot, counts = sort_by_expert(indices, self.num_experts)
        if torch.is_grad_enabled():
            # count only training passes: not eval, and not the no-grad first
            # forward of a checkpointed block (its re-run in backward counts)
            self.load += counts
        routed = self.experts(z[token], counts)                    # (N * k, latent)
        routed = routed * weights[token, slot].unsqueeze(-1).to(routed.dtype)
        out = torch.zeros_like(z).index_add_(0, token, routed.to(z.dtype))

        result = self.up_proj(out.reshape(B, S, -1))
        for shared in self.shared_experts:
            result = result + shared(x)
        return result


def attn_res_mix(
    sources: list[torch.Tensor], query: torch.Tensor, norm: nn.RMSNorm
) -> torch.Tensor:
    """softmax over depth: h = sum_i alpha_i v_i, alpha from w . rmsnorm(v)."""
    stacked = torch.stack(sources)                       # (N, B, S, D)
    scores = (norm(stacked) * query).sum(dim=-1)         # (N, B, S)
    alpha = scores.float().softmax(dim=0).to(stacked.dtype)
    return (alpha.unsqueeze(-1) * stacked).sum(dim=0)


class KimiK31Block(nn.Module):
    def __init__(
        self,
        emb_dim: int,
        attn: nn.Module,
        ffn: nn.Module,
        use_attn_res: bool,
        norm_eps: float = 1e-5,
    ):
        super().__init__()
        self.attn = attn
        self.ffn = ffn
        self.norm1 = nn.RMSNorm(emb_dim, eps=norm_eps)
        self.norm2 = nn.RMSNorm(emb_dim, eps=norm_eps)
        self.use_attn_res = use_attn_res
        self.attn_res_norm = nn.RMSNorm(emb_dim, eps=norm_eps)
        self.attn_res_q_attn = nn.Parameter(torch.zeros(emb_dim))
        self.attn_res_q_mlp = nn.Parameter(torch.zeros(emb_dim))

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        completed: tuple[torch.Tensor, ...] = (),
        has_partial: bool = True,
        state: VisitState | None = None,
    ) -> torch.Tensor:
        if not self.use_attn_res:
            x = x + self.attn(self.norm1(x), cos, sin, attention_mask, state)
            x = x + self.ffn(self.norm2(x))
            return x

        # x is the current block's partial sum (zeros at a block boundary)
        sources = list(completed) + ([x] if has_partial else [])
        h = attn_res_mix(sources, self.attn_res_q_attn, self.attn_res_norm)
        partial = x + self.attn(self.norm1(h), cos, sin, attention_mask, state)
        h = attn_res_mix([*completed, partial], self.attn_res_q_mlp, self.attn_res_norm)
        return partial + self.ffn(self.norm2(h))


def _is_mla_layer(idx: int, num_layers: int) -> bool:
    """1-based layers 4, 8, ... plus the final layer are mla; the rest kda."""
    return (idx + 1) % 4 == 0 or idx == num_layers - 1


class KimiK31(LanguageModel):
    parallel_axes = frozenset(("tp", "ep"))

    def __init__(
        self,
        num_layers: int = 28,
        emb_dim: int = 2048,
        num_heads: int = 16,
        head_dim: int = 128,
        qk_nope_dim: int = 128,
        qk_rope_dim: int = 64,
        v_head_dim: int = 128,
        q_lora_rank: int = 512,
        kv_lora_rank: int = 256,
        vocab_size: int = 163_840,
        latent_dim: int = 1024,
        moe_dim: int = 512,
        num_experts: int = 56,
        experts_per_token: int = 4,
        num_shared_experts: int = 1,
        shared_dim: int = 1024,
        dense_dim: int = 8192,
        first_dense_layers: int = 1,
        situ_beta: float = 4.0,
        situ_linear_beta: float = 25.0,
        norm_eps: float = 1e-5,
        rope_base: float = 10_000,
        attn_res: bool = True,
        attn_res_block_size: int = 6,
        dsa_topk: int | None = None,
        router_bias_rate: float = 1e-3,
        # checkpoint only the kda scans (most of the activation memory)
        # instead of whole blocks, so backward doesn't re-run mla and the
        # moe. use it with activation_checkpointing off; see notes/H100_TRAINING_LOG.md
        checkpoint_kda: bool = False,
    ):
        super().__init__()
        self.emb_dim = emb_dim
        self.checkpoint_kda = checkpoint_kda
        # how far balance_step moves a router bias per optimizer step
        self.router_bias_rate = router_bias_rate
        self.use_attn_res = attn_res
        self.attn_res_block_size = attn_res_block_size
        self.token_emb = nn.Embedding(vocab_size, emb_dim)
        # plain rope, for the mla rope dims only (kda has no positions)
        self.rope = RotaryEmbedding(qk_rope_dim, base=rope_base)

        blocks = []
        for i in range(num_layers):
            if _is_mla_layer(i, num_layers):
                attn: nn.Module = MultiHeadLatentAttention(
                    emb_dim, num_heads, qk_nope_dim, qk_rope_dim, v_head_dim,
                    q_lora_rank, kv_lora_rank, norm_eps, dsa_topk=dsa_topk,
                )
            else:
                attn = KimiDeltaAttention(emb_dim, num_heads, head_dim, norm_eps)
            if i < first_dense_layers:
                ffn: nn.Module = SiTUMLP(
                    emb_dim, dense_dim, emb_dim, situ_beta, situ_linear_beta
                )
            else:
                ffn = LatentMoE(
                    emb_dim, latent_dim, moe_dim, num_experts, experts_per_token,
                    num_shared_experts, shared_dim, situ_beta, situ_linear_beta, norm_eps,
                )
            blocks.append(KimiK31Block(emb_dim, attn, ffn, attn_res, norm_eps))
        self.blocks = nn.ModuleList(blocks)
        for block in blocks:
            if isinstance(block.attn, KimiDeltaAttention):
                block.attn.checkpoint_scan = checkpoint_kda
        allow_compiled_graphs(self._block_kinds())
        self.norm = nn.RMSNorm(emb_dim, eps=norm_eps)
        self.attn_res_norm = nn.RMSNorm(emb_dim, eps=norm_eps)
        self.attn_res_q_final = nn.Parameter(torch.zeros(emb_dim))
        # kimi does not tie embeddings
        self.lm_head = nn.Linear(emb_dim, vocab_size, bias=False)

    def _block_kinds(self) -> int:
        """
        how many different graphs the blocks trace to under block compile:
        one per (attention kind, ffn kind) and, with attn_res, per number of
        sources a block mixes (the finished block sums, plus the partial sum
        except at a block boundary). 15 for the default 28 layers.
        """
        kinds = set()
        for i, block in enumerate(self.blocks):
            kind: tuple = (type(block.attn), type(block.ffn))
            if self.use_attn_res:
                kind += (i % self.attn_res_block_size != 0, i // self.attn_res_block_size)
            kinds.add(kind)
        return len(kinds)

    def init_weights(self, std: float = 0.02) -> None:
        """same contract as qwen3: every param/buffer set, elementwise."""
        self.rope.init_buffers()
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Conv1d):
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, GroupedLinear):
                nn.init.normal_(module.weight, mean=0.0, std=std)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=std)
            elif isinstance(module, nn.RMSNorm) and module.weight is not None:
                nn.init.ones_(module.weight)
        for name, param in self.named_parameters():
            if "attn_res_q" in name or name == "attn_res_q_final":
                nn.init.zeros_(param)
            elif name.endswith("A_log"):
                param.data.fill_(math.log(8.0))
            elif name.endswith("dt_bias"):
                nn.init.zeros_(param)
        for name, buf in self.named_buffers():
            if name.endswith(("router_bias", "load")):
                buf.zero_()

        residual_scale = (2 * len(self.blocks)) ** -0.5
        for block in self.blocks:
            block.attn.o_proj.weight.data.mul_(residual_scale)
            ffn = block.ffn
            if isinstance(ffn, LatentMoE):
                ffn.up_proj.weight.data.mul_(residual_scale)
                ffn.experts.down.weight.data.mul_(residual_scale)
                for expert in ffn.shared_experts:
                    expert.down_proj.weight.data.mul_(residual_scale)
            else:
                ffn.down_proj.weight.data.mul_(residual_scale)

    def tp_plan(self, tp_size: int, vocab_parallel: bool = True) -> dict[str, list[nn.Module]]:
        """
        vocab only. the tp engine shards (b, s, d) regions, and neither the kda
        scan, mla's latent bottleneck nor expert dispatch fits that shape, so
        block weights stay replicated over tp and dp/fsdp does the sharding.
        there are no regions for sequence parallel to shard between, so the
        trainer turns it off for this model.
        """
        return {
            "column": [], "row": [], "regions": [], "shared": [],
            "embeddings": [self.token_emb],
            "heads": [self.lm_head],
            "vocab": [self.token_emb, self.lm_head] if vocab_parallel else [],
            "seq_local": [],
        }

    def cp_plan(self) -> dict:
        raise NotImplementedError(
            "context parallel is not supported for kimi_k31: kda is a recurrence along "
            "the sequence (each chunk needs the state the previous one left), not "
            "attention over a set of keys a ring can visit in any order"
        )

    def pp_plan(self) -> dict:
        raise NotImplementedError(
            "pipeline parallel is not supported for kimi_k31 yet: with attn_res a block "
            "reads every earlier block group's output, so a stage boundary would carry "
            "a list of activations, and pp passes one tensor per microbatch"
        )

    def moe_layers(self) -> list[LatentMoE]:
        return [block.ffn for block in self.blocks if isinstance(block.ffn, LatentMoE)]

    def ep_plan(self) -> list[ExpertBank]:
        """
        the expert banks expert parallel shards across the mesh's ep axis.
        everything else (routers, shared experts, attention) stays dense.
        """
        return [moe.experts for moe in self.moe_layers()]

    @property
    def compact_mla(self) -> bool:
        """
        decoding: cache mla's latent (True) or its expanded per-head keys and
        values. it changes decode_plan, so set it before building a state.
        """
        return all(b.attn.compact for b in self.blocks
                   if isinstance(b.attn, MultiHeadLatentAttention))

    @compact_mla.setter
    def compact_mla(self, compact: bool) -> None:
        for block in self.blocks:
            if isinstance(block.attn, MultiHeadLatentAttention):
                block.attn.compact = compact

    def decode_plan(self) -> Plan:
        """
        kda: three conv tails and the (H, D, D) recurrent matrix; mla: kv.
        the attention residuals mix values of one token over depth, so a
        one-token forward recomputes them.
        """
        return [block.attn.state_specs() for block in self.blocks]

    def balance_step(self, reduce=None) -> dict[str, torch.Tensor]:
        """router-bias load balancing over every moe layer (moe.balance_router_bias)."""
        return balance_router_bias(self.moe_layers(), self.router_bias_rate, reduce)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        return_hidden_states: bool = False,
        return_final_hidden: bool = False,
        state: DecodeState | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        if state is not None:
            assert attention_mask is None, "decoding takes its padding from state.valid"
            position_ids, cacheable = state.position_ids, False
        else:
            position_ids, attention_mask, cacheable = positions(x, attention_mask)

        emb = to_compute_dtype(self.token_emb(x))
        cos, sin = self.rope(position_ids, cacheable=cacheable)
        hidden_states: list[torch.Tensor] = [emb] if return_hidden_states else []
        use_checkpoint = self.activation_checkpointing and torch.is_grad_enabled()
        assert not (use_checkpoint and self.checkpoint_kda), (
            "checkpoint_kda with activation_checkpointing would run every kda "
            "scan twice in backward; turn activation_checkpointing off"
        )

        if not self.use_attn_res:
            h = emb
            for i, block in enumerate(self.blocks):
                if state is not None:
                    h = block(h, cos, sin, state=state.visit(i))
                elif use_checkpoint:
                    h = checkpoint(block, h, cos, sin, attention_mask, use_reentrant=False)
                else:
                    h = block(h, cos, sin, attention_mask)
                if return_hidden_states:
                    hidden_states.append(h)
        else:
            completed: list[torch.Tensor] = [emb]
            partial = torch.zeros_like(emb)
            for i, block in enumerate(self.blocks):
                has_partial = (i % self.attn_res_block_size) != 0
                args = (partial, cos, sin, attention_mask, tuple(completed), has_partial)
                if state is not None:
                    partial = block(*args, state=state.visit(i))
                elif use_checkpoint:
                    partial = checkpoint(block, *args, use_reentrant=False)
                else:
                    partial = block(*args)
                if return_hidden_states:
                    hidden_states.append(partial)
                if (i + 1) % self.attn_res_block_size == 0 or i == len(self.blocks) - 1:
                    completed.append(partial)
                    partial = torch.zeros_like(emb)
            h = attn_res_mix(completed, self.attn_res_q_final, self.attn_res_norm)

        if return_final_hidden:
            return self.norm(h)

        logits = self.lm_head(self.norm(h))
        if return_hidden_states:
            return logits, hidden_states
        return logits


if __name__ == "__main__":
    with torch.device("meta"):
        model = KimiK31()
    total = sum(p.numel() for p in model.parameters())
    # active: everything except the token embedding and the routed
    # experts a token does not pick
    inactive = model.token_emb.weight.numel()
    for block in model.blocks:
        ffn = block.ffn
        if isinstance(ffn, LatentMoE):
            per_expert = sum(p.numel() for p in ffn.experts.parameters()) // ffn.num_experts
            inactive += per_expert * (ffn.num_experts - ffn.experts_per_token)
    mla = sum(isinstance(b.attn, MultiHeadLatentAttention) for b in model.blocks)
    print(f"kimi-k3.1 scaled: {total / 1e9:.2f}B total, "
          f"{(total - inactive) / 1e9:.2f}B active (excl. token embedding)")
    print(f"layers: {len(model.blocks)} ({len(model.blocks) - mla} kda + {mla} mla)")
