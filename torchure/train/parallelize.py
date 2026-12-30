"""Compose the model's parallel strategies in forward and gradient order."""

import torch
import torch.nn as nn

from torchure.core.grad_helper import clip_grad_norm
from torchure.core.mesh import Mesh
from torchure.core.meta import materialize
from torchure.models.builder import build_model
from torchure.models.lora import apply_lora_config, has_lora, init_lora_weights
from torchure.parallelism.context_parallel import CP
from torchure.parallelism.data_parallel import DDP
from torchure.parallelism.expert_parallel import EP
from torchure.parallelism.fsdp2 import FSDP
from torchure.parallelism.pipeline_parallel import PP
from torchure.parallelism.tensor_parallel import TP
from torchure.profiling.phases import timed

# config dtype names (fsdp param / reduce dtype, ddp reduce dtype)
_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
    None: None,
    "none": None,
}


class ParallelContext:
    def __init__(self, config: dict, mesh: Mesh, device: torch.device):
        self.config = config
        self.mesh = mesh
        self.device = device
        self.on_cuda = device.type == "cuda"
        self.seed = config["seed"]
        # the mesh drops size-1 axes, default to 1
        self.tp_size = self.mesh.sizes.get("tp", 1)
        self.ep_size = self.mesh.sizes.get("ep", 1)
        self.cp_size = self.mesh.sizes.get("cp", 1)
        self.pp_size = self.mesh.sizes.get("pp", 1)
        # the axis grads sync and losses average over. cp ranks share a batch
        # but are data parallel over its tokens, so it includes them
        self.sync_axis = "dp_cp" if self.cp_size > 1 else "dp"

        # "ddp" | "fsdp"
        self.parallelism = self.config["parallelism"]
        # set by build_model
        self.dp: DDP | FSDP
        self.tp: TP | None = None
        self.ep: EP | None = None
        self.cp: CP | None = None
        self.pp: PP | None = None

    @timed("build_model")
    def build_model(self) -> nn.Module:
        """
        build, initialize and parallelize the model. sets self.dp,
        self.tp, self.ep, self.cp and self.pp.

        plain ddp (with or without cp, which holds no weights): build -> init
        -> replicate.
        anything sharded (fsdp, tp, ep, pp): build on the meta device (shapes
        only) -> shard -> init the shards, so no rank ever holds the full
        weights.

        the order is fixed, each step working on what the ones before left on
        this rank: pp keeps this stage's layers -> tp cuts features -> cp
        hooks attention -> ep cuts expert banks -> fsdp shards the rest (or
        ddp replicates it) -> compile.
        """
        model_cfg = self.config["model"]
        # plain ddp
        sharded = self.parallelism == "fsdp" or self.tp_size > 1 or self.ep_size > 1
        if not sharded and self.pp_size == 1:
            model = build_model(model_cfg["name"], model_cfg["config"])
            apply_lora_config(model, self.config)
            model.to(self.device)
            model.init_weights()
            if has_lora(model):
                init_lora_weights(model)
            self.cp = self._context_parallelize(model)
            self._parallelize(model)
            return model

        with torch.device("meta"):
            model = build_model(model_cfg["name"], model_cfg["config"])
            apply_lora_config(model, self.config)
        self.pp = self._pipeline_parallelize(model)
        self.tp = self._tensor_parallelize(model)
        self.cp = self._context_parallelize(model)
        self.ep = self._expert_parallelize(model)
        if self.parallelism == "fsdp":
            self._parallelize(model)  # allocates this rank's shards
            self._init_shards(model)
        else:
            materialize(model, self.device)
            self._init_shards(model)
            self._parallelize(model)  # ddp, replicating what tp left
        return model

    def plan(self) -> nn.Module:
        """
        the --dry-run build: the model on the meta device, cut the way
        build_model cuts it (pp keeps this stage's layers, tp and ep rewrite
        shapes, cp checks its plan), and nothing allocated or initialized.
        what comes back holds this rank's shapes before fsdp's dim-0 split,
        which `local_numel` accounts for. sets self.pp / tp / cp / ep.
        """
        model_cfg = self.config["model"]
        with torch.device("meta"):
            model = build_model(model_cfg["name"], model_cfg["config"])
            apply_lora_config(model, self.config)
        self.pp = self._pipeline_parallelize(model)
        self.tp = self._tensor_parallelize(model)
        self.cp = self._context_parallelize(model)
        self.ep = self._expert_parallelize(model)
        return model

    def local_numel_of(self, param: nn.Parameter) -> int:
        """
        elements of `param` (of a model from `plan`) this rank stores: its
        shape as it is under ddp; under fsdp its rows are split over
        dp_shard, padded up to a whole row per rank (fsdp2.py).
        """
        shards = (
            self.mesh.size("dp_shard")
            if self.parallelism == "fsdp" and param.requires_grad
            else 1
        )
        rows = param.shape[0] if param.dim() else 1
        return -(-rows // shards) * (param.numel() // max(rows, 1))

    def local_numel(self, model: nn.Module) -> int:
        """elements of every param this rank stores, for a model from `plan`."""
        return sum(self.local_numel_of(param) for param in model.parameters())

    def _parallelize(self, model: nn.Module) -> None:
        """
        attach DDP or FSDP as `self.dp`. both expose `requires_sync`,
        `sync()` and `shard_dims`, so train_step doesn't branch on which.

        runs before _compile, so the grad hooks stay outside compiled code.
        """
        if self.parallelism == "ddp":
            self.dp = DDP(
                model,
                self.mesh,
                dim=self.sync_axis,
                bucket_mb=self.config["ddp"]["bucket_mb"],
                reduce_dtype=_DTYPES[self.config["ddp"]["reduce_dtype"]],
                # under ep, `dp` includes ep; expert weights average over
                # dp_expert instead (see _expert_axis)
                dim_of=self._expert_axis("dp", "dp_expert"),
            )
        elif self.parallelism == "fsdp":
            # at dp_shard=1 fsdp does nothing, including the dp_replicate
            # sync; pure replication is ddp's job
            assert self.mesh.size("dp_shard") > 1, (
                f"parallelism 'fsdp' needs dp_shard > 1 (mesh {self.config['mesh']}); "
                "use parallelism 'ddp' for pure replication"
            )
            fsdp_cfg = self.config["fsdp"]
            # the axis holding copies of the same shard: dp_replicate, plus ep
            # for dense params (ep ranks each hold a full copy of those)
            # or cp (cp ranks hold a full copy of everything)
            replicate_dim = "dp_replicate_ep" if self.ep is not None else "dp_replicate"
            if self.cp is not None:
                replicate_dim = "dp_replicate_cp"
            self.dp = FSDP(
                model,
                self.mesh,
                # one unit per block, same granularity as _compile (an
                # Identity is a block another pipeline stage holds)
                units=self._units(model),
                shard_dim="dp_shard",
                # hsdp: reduce-scatter on dp_shard, then all_reduce on dp_replicate
                replicate_dim=replicate_dim if self.mesh.size(replicate_dim) > 1 else None,
                replicate_dim_of=self._expert_axis(replicate_dim, "dp_replicate"),
                param_dtype=_DTYPES[fsdp_cfg["param_dtype"]],
                reduce_dtype=_DTYPES[fsdp_cfg["reduce_dtype"]],
                prefetch=fsdp_cfg["prefetch"],
                reshard_after_forward=fsdp_cfg["reshard_after_forward"],
                device=self.device,
            )
        else:
            raise ValueError(
                f"unknown parallelism {self.parallelism!r}; expected 'ddp' or 'fsdp'"
            )

    @staticmethod
    def _units(model: nn.Module) -> list[nn.Module]:
        """
        the modules fsdp gathers together and compile traces: the model's
        blocks, or what its `fsdp_units()` lists (a vlm's vision layers come
        before its decoder blocks). an Identity is one another pipeline
        stage holds.
        """
        units = model.fsdp_units() if hasattr(model, "fsdp_units") else model.blocks
        return [unit for unit in units if not isinstance(unit, nn.Identity)]

    def _expert_axis(self, dense: str, expert: str):
        """
        a `param -> axis` function telling ddp / fsdp which axis to average each
        grad over: `expert` (the dp axes without ep) for an expert weight, which
        lives on one ep rank, and `dense` for everything else. returns None
        without ep, where every param uses the same axis.
        """
        if self.ep is None:
            return None
        ep = self.ep
        return lambda param: expert if ep.owns(param) else dense

    def _expert_parallelize(self, model: nn.Module) -> EP | None:
        """
        split the model's expert banks along the mesh's ep axis. the model is
        still on meta here, so this only rewrites shapes.
        """
        if self.ep_size == 1:
            return None
        banks = model.ep_plan()
        assert banks, (
            f"mesh.ep={self.ep_size} but {type(model).__name__} has no expert banks: "
            "expert parallel needs a moe model"
        )
        return EP(self.mesh, banks, dim="ep")

    def _context_parallelize(self, model: nn.Module) -> CP | None:
        """
        split every sequence along the mesh's cp axis: the model's attention
        becomes ring attention and its positions global. holds no weights, so
        it works on a meta model too.
        """
        if self.cp_size == 1:
            return None
        return CP(self.mesh, **model.cp_plan(), dim="cp", layout=self.config["cp"]["layout"])

    def _pipeline_parallelize(self, model: nn.Module) -> PP | None:
        """
        keep this stage's layers of the model along the mesh's pp axis. the
        model is still on meta here, so the other stages' layers never get
        storage.
        """
        if self.pp_size == 1:
            return None
        return PP(
            self.mesh, model, **model.pp_plan(), dim="pp",
            schedule=self.config["pp"]["schedule"],
            # what micro_train_step's autocast makes the residual stream
            act_dtype=torch.bfloat16 if self.on_cuda else torch.float32,
            wire_shape=self._wire_shape,
        )

    def _wire_shape(self, batch_seq: tuple[int, int]) -> tuple[int, int]:
        """
        (batch, seq) of the residual stream a pipeline stage hands the next,
        for ids of shape `batch_seq`: a cp rank holds 1/cp of each row, and
        tp's sequence parallel shards what is left along seq or batch.
        """
        batch, seq = batch_seq
        seq //= self.cp_size
        if self.tp is not None and self.tp.sequence_parallel:
            if self.config["tp"]["sp_dim"] == "batch":
                batch //= self.tp_size
            else:
                seq //= self.tp_size
        return batch, seq

    def _tensor_parallelize(self, model: nn.Module) -> TP | None:
        """
        split the model's weights along the mesh's tp axis. the model says
        which modules split which way. the model is still on meta here, so
        this only rewrites shapes.

        config `tp`: `vocab_parallel` shards the embedding / lm_head by vocab
        rows; `sequence_parallel` shards activations between tp regions along
        `sp_dim`; `overlap` hides the sp collectives behind matmuls
        (parallelism/tp_overlap.py).
        """
        if self.tp_size == 1:
            return None
        tp_cfg = self.config["tp"]
        sequence_parallel = model.sequence_parallel(tp_cfg)
        plan = model.tp_plan(self.tp_size, vocab_parallel=tp_cfg["vocab_parallel"])
        # under pipeline parallel a stage holds only some of the modules
        plan = {
            role: [m for m in modules if not isinstance(m, nn.Identity)]
            for role, modules in plan.items()
        }
        assert not sequence_parallel or plan["regions"], "sequence parallel needs tp regions"
        # "batch" keeps each rank's chunk contiguous (no copies around the
        # collectives) but needs micro_batch_size % tp == 0
        sp_dim = tp_cfg["sp_dim"]
        return TP(
            self.mesh, **plan, dim="tp", sequence_parallel=sequence_parallel,
            seq_dim=0 if sp_dim == "batch" else 1,
            overlap=tp_cfg["overlap"] if sequence_parallel else "none",
        )

    @timed("compile")
    def compile(self, model: nn.Module) -> None:
        """
        compile each block's forward: identical blocks share one graph, and
        the boundaries match fsdp's units.
        """
        if not self.config["compile"]:
            return
        mode = self.config["compile_mode"]
        # `forward`, not the module: module.compile() would also trace fsdp's
        # hooks, which must stay eager. a composite unit that checkpoints its
        # own inner layers (LoopedCore, InklingCore) exposes `compile_units()`
        # so compilation reaches inside the checkpoints
        for block in self._units(model):
            targets = (
                block.compile_units(model.activation_checkpointing)
                if hasattr(block, "compile_units")
                else (block,)
            )
            for target in targets:
                target.forward = torch.compile(target.forward, mode=mode)
        # a fused kernel for the norm's bf16 input x fp32 weight
        if not isinstance(model.norm, nn.Identity):
            model.norm.compile(mode=mode)

    def _init_shards(self, model: nn.Module) -> None:
        """
        init a model materialized from meta. each rank fills its own shards,
        seeded per (pp, dp_shard, tp, ep) cell so different shards get different
        values. the finish_init calls then copy everything meant to be
        replicated (hsdp replicas, uncut params, buffers, the weight the two
        end pipeline stages share) from one rank.
        """
        cell = self.mesh.coordinate("pp") if self.pp else 0
        cell = cell * self.mesh.size("dp_shard") + (
            self.mesh.coordinate("dp_shard") if self.parallelism == "fsdp" else 0
        )
        cell = cell * self.tp_size + (self.mesh.coordinate("tp") if self.tp else 0)
        cell = cell * self.ep_size + (self.mesh.coordinate("ep") if self.ep else 0)
        torch.manual_seed(self.seed + cell)
        model.init_weights()
        if has_lora(model):
            init_lora_weights(model)
        if self.parallelism == "fsdp":
            self.dp.finish_init()
        if self.tp is not None:
            self.tp.finish_init(model)
        if self.ep is not None:
            self.ep.finish_init(model)
        if self.pp is not None:
            self.pp.finish_init()

    def finish_backward(self) -> None:
        """finish data reductions before touching shared or expert grads."""
        self.dp.sync()
        if self.pp is not None:
            # after dp.sync(), as for tp
            self.pp.sync()
        if self.tp is not None:
            # after dp.sync(): ddp may still be all-reducing these grads
            self.tp.sync()
        if self.ep is not None:
            self.ep.sync()

    def _grad_shard_dims(self, param: nn.Parameter) -> tuple[str, ...]:
        """the mesh axes `param`'s grad is sharded over (for the global grad norm)."""
        dims = self.dp.shard_dims
        if self.tp is not None:
            dims = dims + self.tp.shard_dims_of(param)
        if self.ep is not None:
            dims = dims + self.ep.shard_dims_of(param)
        if self.pp is not None:
            dims = dims + self.pp.shard_dims_of(param)
        return dims

    def clip_grad_norm(self, params, max_norm) -> torch.Tensor:
        return clip_grad_norm(
            params, self.mesh, max_norm,
            shard_dims_of=self._grad_shard_dims,
            counts=self.pp.counts if self.pp is not None else None,
        )
