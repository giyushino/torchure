"""
registry + build helpers for optimizers and schedulers.

weight decay applies only to the weights of linear, embedding, conv and
expert-bank layers. biases, norm weights and bare nn.Parameters (gates,
learned queries, log-rates) are exempt, whatever their shape.
"""

import torch.nn as nn
import torch.optim as optim

from torchure.models.lora import LoRALinear
from torchure.models.moe import GroupedLinear

from torchure.checkpoint.layout import UNSHARDED, ShardLayout
from torchure.optimizer.hyperball import HyperBall
from torchure.optimizer.muon import Muon, RowShards
from torchure.optimizer.scheduler import WarmupStableDecayScheduler, CosineAnnealingScheduler


_DECAYED_MODULES = (nn.Linear, nn.Embedding, nn.Conv1d, nn.Conv2d, nn.Conv3d, GroupedLinear)

OPTIMIZER_REGISTRY = {
    "adamw": optim.AdamW,
    "sgd": optim.SGD,
    "muon": Muon,
    "hyperball": HyperBall,
}

# the mesh axis fsdp cuts rows over
_ROW_SHARD_AXIS = "dp_shard"

SCHEDULER_REGISTRY = {
    "wsd": WarmupStableDecayScheduler,
    "cosine": CosineAnnealingScheduler,
}


def _matrix_params(
    model: nn.Module, layout: ShardLayout, mesh, opt_name: str,
) -> tuple[set[int], RowShards | None]:
    """
    ids of the hidden weight matrices muon / hyperball operate on: linear and
    expert-bank weights. the head (and so a tied embedding) is left to adamw,
    as are embeddings and convs. also, the ones this rank holds only some
    rows of (fsdp), whose rows are gathered or norm-reduced across dp_shard.
    """
    embeddings = {id(m.weight) for m in model.modules() if isinstance(m, nn.Embedding)}
    out, rows = set(), {}
    for name, module in model.named_modules():
        if not isinstance(module, (nn.Linear, GroupedLinear)):
            continue
        candidates = (
            [("lora_a", module.lora_a), ("lora_b", module.lora_b)]
            if isinstance(module, LoRALinear)
            else [("weight", module.weight)]
        )
        for attr, weight in candidates:
            if name.rpartition(".")[2] == "lm_head" or id(weight) in embeddings or not weight.requires_grad:
                continue
            # a cut over a leading dim (expert parallel, fsdp of an expert bank)
            # keeps each matrix whole. a cut through the matrix leaves this rank a
            # piece of it, and neither orthogonalization nor uncoordinated norm
            # reduction applies across arbitrary axes
            cuts = [
                (layout.axes[axis] if layout.axes else None, dim % weight.dim())
                for axis, dim in layout.splits.get(id(weight), ())
                if dim % weight.dim() >= weight.dim() - 2
            ]
            if cuts and (cuts != [(_ROW_SHARD_AXIS, 0)] or mesh is None):
                raise ValueError(
                    f"{opt_name} needs each weight matrix whole on its rank, or cut by rows over "
                    f"{_ROW_SHARD_AXIS} alone (fsdp), but {name}.{attr} is sharded along dim "
                    f"{cuts[0][1]} over {cuts[0][0] or 'an unnamed axis'}: tensor parallel isn't supported"
                )
            if cuts:
                rows[id(weight)] = layout.shapes[id(weight)][0]
            out.add(id(weight))
    return out, RowShards(mesh, _ROW_SHARD_AXIS, rows) if rows else None


def build_optimizer(
    model: nn.Module, optim_name: str, optim_config: dict, layout: ShardLayout = UNSHARDED, mesh=None,
) -> optim.Optimizer:
    """`layout`, `mesh`: how this run shards the model's params, for muon / hyperball."""
    cfg = dict(optim_config)
    weight_decay = cfg.pop("weight_decay", 0.0)

    # by module type, not p.dim(): a 2-D bare parameter (a per-head gate
    # rate, say) is not a matrix to regularize
    decayed = {
        id(module.weight)
        for module in model.modules()
        if isinstance(module, _DECAYED_MODULES) and module.weight is not None
    }
    decayed.update(
        id(p)
        for module in model.modules()
        if isinstance(module, LoRALinear)
        for p in (module.lora_a, module.lora_b)
    )
    params = [p for p in model.parameters() if p.requires_grad]
    decay_params = [p for p in params if id(p) in decayed]
    nodecay_params = [p for p in params if id(p) not in decayed]
    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]

    cls = OPTIMIZER_REGISTRY[optim_name]
    if cls in (Muon, HyperBall):
        flag = "muon" if cls is Muon else "hyperball"
        matrices, cfg["shards"] = _matrix_params(model, layout, mesh, optim_name)
        # hyperball pins each matrix's frobenius norm instead of decaying it
        matrix_wd = weight_decay if cls is Muon else 0.0
        param_groups = [
            {"params": [p for p in decay_params if id(p) in matrices], "weight_decay": matrix_wd},
            {"params": [p for p in decay_params if id(p) not in matrices], "weight_decay": weight_decay, flag: False},
            {"params": nodecay_params, "weight_decay": 0.0, flag: False},
        ]

    return cls(param_groups, **cfg)


def build_scheduler(optimizer: optim.Optimizer, scheduler_config: dict) -> optim.lr_scheduler.LRScheduler:
    scheduler_cfg = dict(scheduler_config)
    scheduler_type = scheduler_cfg.pop("type")
    scheduler_cfg["optimizer"] = optimizer
    return SCHEDULER_REGISTRY[scheduler_type](**scheduler_cfg)
