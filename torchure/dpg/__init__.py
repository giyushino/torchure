"""
Dataset Policy Gradients (DPG) on top of torchure.

implements the paper "Synthetic Data for any Differentiable Target"
(Thrush et al.) in a single PyTorch / torchrun process:
  - optim.py    : differentiable functional AdamW and SGD
  - metagrad.py : memory-efficient JVP/HVP inner metagradient engine (1..N DP ranks)
  - targets.py  : differentiable targets (val LM, L2 norm, 67 / QR weight patterns)
  - prompts.py  : parquet / jsonl / text prompt loaders
  - grpo.py     : minimal DP GRPO trainer using torchure's KV-cached decoder
  - train.py    : JSON-driven CLI entrypoint (`torchure dpg --config ...`)
"""

from torchure.dpg.grpo import (
    DPGTrainer,
    GRPOConfig,
    StepMetrics,
    compute_advantages,
    pack_target_sequences,
    partition_inverse_groups,
)
from torchure.dpg.metagrad import (
    MetagradEngine,
    MetagradResult,
    compute_metagrads_unrolled,
    extract_buffers,
    extract_params,
    lm_head_param_key,
    score_with_shared_tangent,
    shared_tangent,
    weighted_lm_loss,
)
from torchure.dpg.optim import (
    AdamWState,
    FunctionalAdamW,
    FunctionalSGD,
    SGDState,
    make_inner_optimizer,
    opt_step_vjp,
)
from torchure.dpg.prompts import PromptItem, load_prompts, load_text_lines, render_prompt_ids
from torchure.dpg.targets import (
    TARGET_67,
    L2NormTarget,
    ValLMTarget,
    WeightPatternTarget,
    build_target,
    make_val_batches,
)

__all__ = [
    "AdamWState",
    "DPGTrainer",
    "FunctionalAdamW",
    "FunctionalSGD",
    "GRPOConfig",
    "L2NormTarget",
    "MetagradEngine",
    "MetagradResult",
    "PromptItem",
    "SGDState",
    "StepMetrics",
    "TARGET_67",
    "ValLMTarget",
    "WeightPatternTarget",
    "build_target",
    "compute_advantages",
    "compute_metagrads_unrolled",
    "extract_buffers",
    "extract_params",
    "lm_head_param_key",
    "load_prompts",
    "load_text_lines",
    "make_inner_optimizer",
    "make_val_batches",
    "opt_step_vjp",
    "pack_target_sequences",
    "partition_inverse_groups",
    "render_prompt_ids",
    "score_with_shared_tangent",
    "shared_tangent",
    "weighted_lm_loss",
]
