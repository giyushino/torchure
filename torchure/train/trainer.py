"""
training orchestrator: build -> init -> parallelize -> compile -> optimizer -> data

TODO: replace @debug_time with a real profiler wrapper
"""

import atexit
import os
import signal
import time
from datetime import datetime

import torch
import torch.nn as nn
from torchure.checkpoint.checkpointer import Checkpointer, ShardLayout
from torchure.core.collective import all_reduce
from torchure.core.grad_helper import clip_grad_norm
from torchure.config import load_config, validate
from torchure.core.mesh import Mesh, build_mesh
from torchure.core.meta import materialize
from torchure.dataloader.builder import build_dataloader
from torchure.dataloader.mixture import MixtureLoader
from torchure.dataloader.prefetcher import CUDAPrefetcher, move_batch
from torchure.models.builder import build_model
from torchure.objectives.autoregressive import SourceLoss
from torchure.objectives.builder import build_objective
from torchure.optimizer.builder import build_optimizer, build_scheduler
from torchure.parallelism.context_parallel import CP
from torchure.parallelism.data_parallel import DDP
from torchure.parallelism.expert_parallel import EP
from torchure.parallelism.fsdp2 import FSDP
from torchure.parallelism.pipeline_parallel import PP
from torchure.parallelism.tensor_parallel import TP
from torchure.utils import checkpoint_dir, debug_time, load_tokenizer

try:
    import wandb
except ImportError:
    wandb = None

# i think we can remove this soon, forgot what version
# of pytorch this is no longer needed for
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# the tokenizer's thread pool (rayon) defaults to one thread per core, per
# rank. on a 384-core box that is no faster than 16 threads at tokenizing a
# 16MB block, and while the loader tokenizes its look-ahead windows at
# startup those threads slow the training thread, which is tracing for
# torch.compile: the first step took ~9s instead of ~3s with a warm compile
# cache. read when the pool is first used, so setting it here is in time
os.environ.setdefault("RAYON_NUM_THREADS", str(min(16, os.cpu_count() or 16)))

# tf32 for the fp32 matmuls bf16 autocast leaves alone (rope, some reductions)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision("high")

# config dtype names (fsdp param / reduce dtype, ddp reduce dtype)
_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
    None: None,
    "none": None,
}

class Trainer:
    def __init__(
        self,
        train_config_path: str,
        rank: int,
        local_rank: int,
        world_size: int,
        benchmark: bool = False,
    ):
        self.config = load_config(train_config_path)
        validate(self.config, world_size)
        self.rank = rank
        self.world_size = world_size
        self.seed = self.config["seed"]
        torch.manual_seed(self.seed)

        self.benchmark = benchmark
        # no cuda: the whole run on cpu in fp32 (no autocast), launched over
        # gloo. far too slow to train anything real; it is how the tests run
        # a mesh through the trainer without gpus (tests/trainer.py)
        self.on_cuda = torch.cuda.is_available()
        self.device = torch.device(f"cuda:{local_rank}" if self.on_cuda else "cpu")
        if self.on_cuda:
            torch.cuda.set_device(local_rank)
        self.mesh = self._build_mesh()
        self.dp_size = self.mesh.size("dp")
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
        # set by _build_model
        self.parallel: DDP | FSDP
        self.tp: TP | None = None
        self.ep: EP | None = None
        self.cp: CP | None = None
        self.pp: PP | None = None

        self.ignore_index = self.config["objective"]["config"]["ignore_index"]
        self.tokenizer = load_tokenizer(self.config["data"]["tokenizer"])

        self.model = self._build_model()
        self.model.activation_checkpointing = self.config["activation_checkpointing"]
        self.eos_id = self.tokenizer.token_to_id(self.config["data"]["eos_token"])
        if self.config["doc_mask"]:
            assert self.model.supports_doc_mask, (
                f"doc_mask: model {self.config['model']['name']!r} doesn't support document masking"
            )
            # layers.doc_mask is causal, and finds documents by eos in the
            # (possibly noised) input ids
            assert getattr(self.model, "causal", True), (
                "doc_mask is causal-only; it can't be combined with causal: false"
            )
            if self.cp is not None:
                # a cp rank sees only its tokens of a row: the ring masks by
                # document instead, and the model's own doc mask stays off
                self.cp.doc_eos = self.eos_id
            else:
                self.model.doc_mask_eos = self.eos_id
        # each data rank has own random stream, useful for random
        # dropout and masking. tp peers share dp coord
        torch.manual_seed(self.seed + 1 + self.mesh.coordinate("dp"))
        self._compile(self.model)

        obj_cfg = self.config["objective"]
        self.objective = build_objective(obj_cfg["name"], obj_cfg["config"])
        # the fused loss reads the head weight directly, bypassing tp's hooks
        self.objective.tp = self.tp
        # under cp the objective keeps this rank's tokens of each row
        self.objective.cp = self.cp
        optim_cfg = self.config["optimizer"]
        self.optimizer = build_optimizer(self.model, optim_cfg["name"], optim_cfg["config"])
        self.scheduler = build_scheduler(self.optimizer, optim_cfg["scheduler"])
        self.num_train_steps = optim_cfg["scheduler"]["total_steps"]
        self.max_norm = optim_cfg.get("max_norm")

        self.dataloader = self._build_dataloader()
        assert self.dataloader.eos_id == self.eos_id, (
            f"data sources end docs with token {self.dataloader.eos_id}, but "
            f"data.eos_token is {self.eos_id}"
        )
        # a mix's loss per source: the loader labels each row with its
        # source and the objective (one that can) sums the losses by it
        self.source_loss: SourceLoss | None = None
        if len(self.dataloader.names) > 1 and hasattr(self.objective, "source_loss"):
            self.source_loss = SourceLoss(len(self.dataloader.names), self.device)
            self.objective.source_loss = self.source_loss
        self.global_batch_size = self.config["data"]["global_batch_size"]
        self.micro_batch_size = self.config["data"]["micro_batch_size"]
        # held-out loss every eval_every steps (None = never), on batches
        # read once, here, so a bad eval.source fails at startup
        self.eval_every = None if benchmark else self.config["eval"]["every"]
        self.eval_batches = self._load_eval_batches() if self.eval_every else []

        # same on every rank, so every rank issues the same collectives
        seqs_per_backward = self.micro_batch_size * self.dp_size
        assert self.global_batch_size % seqs_per_backward == 0, (
            f"global_batch_size {self.global_batch_size} must be divisible by "
            f"micro_batch_size {self.micro_batch_size} x dp {self.dp_size} "
            f"= {seqs_per_backward}"
        )
        self.microbatches_per_step = self.global_batch_size // seqs_per_backward

        # only the wandb name is timestamped: the checkpoint dir must be the
        # same on every rank and every relaunch, or resume="auto" can't find it
        time_launched = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.run_name = f"{self.config['run_name']}_{time_launched}"
        self.checkpointer_path = checkpoint_dir(self.config)
        self.checkpointer = Checkpointer(
            self.checkpointer_path,
            rank=rank,
            world_size=world_size,
            # each pipeline stage holds different params: its own files
            part=f"pp{self.mesh.coordinate('pp')}_" if self.pp_size > 1 else "",
            # snapshot to cpu, write in a background thread while training runs
            async_save=self.config["checkpointing"]["async_save"],
        )
        self.resume = self.config["checkpointing"]["resume"]
        self.save_steps = self.config["checkpointing"]["save_steps"]
        # complete checkpoints to keep besides the one being written; None = all
        self.keep_last_n = self.config["checkpointing"]["keep_last_n"]
        # the step loop syncs with the host only at log points and SIGTERM
        # checks; the checks default to the log points
        self.log_every = self.config["log_every"]
        self.stop_check_every = (
            self.config["checkpointing"]["stop_check_every"] or self.log_every
        )
        # false to resume under a new schedule: the saved scheduler state would
        # bring back the old total_steps / warmup / decay
        self.resume_scheduler = self.config["checkpointing"]["resume_scheduler"]
        # restoring the stream position replays each worker's current shard up
        # to where it was, which can be slow; false reshuffles instead
        self.resume_dataloader = self.config["checkpointing"]["resume_dataloader"]
        # set by _resume so wandb reattaches to the existing run
        self.resume_wandb_id: str | None = None
        # the batch the prefetcher held at the checkpoint, set by _resume
        self._resumed_batch: dict[str, torch.Tensor] | None = None
        self.start_step = self._resume()
        self._setup_wandb()

        # must come after _resume restores the dataloader state. the loader
        # never runs out: each source starts its next epoch itself
        atexit.register(self.dataloader.close)
        self.prefetcher = CUDAPrefetcher(
            self.dataloader, self.device, first_batch=self._resumed_batch
        )

        # set by the SIGTERM handler train() installs; see _stop_requested
        self._sigterm = False
        self._sigterm_at = 0.0

    def _setup_wandb(self) -> None:
        """rank 0 only. runs after _resume so it can reattach to the checkpointed run id."""
        self.wandb_run = None
        wandb_cfg = self.config["wandb"]
        if not wandb_cfg["enabled"] or self.rank != 0 or self.benchmark:
            return
        assert wandb is not None, (
            "wandb.enabled is true in the config but wandb isn't installed: "
            "uv sync --extra wandb"
        )

        self.wandb_run = wandb.init(
            project=wandb_cfg["project"],
            entity=wandb_cfg["entity"],
            name=self.run_name,
            id=self.resume_wandb_id,
            resume="must" if self.resume_wandb_id else None,
            config=self.config,
        )

    def _log_metrics(
        self, loss: float, grad_norm: float, step: int, tokens_per_step: int, step_time: float,
        extra: dict[str, float],
    ) -> None:
        # `step` is the count of completed steps, same as checkpoint(). wandb
        # silently drops logs at step <= the last one, so these must agree.
        if self.wandb_run is None:
            return
        self.wandb_run.log(
            {
                "train/loss": loss,
                "train/grad_norm": grad_norm,
                "train/lr": self.scheduler.get_last_lr()[0],
                "train/tokens": step * tokens_per_step,
                "perf/tps": tokens_per_step / step_time,
                "perf/step_time": step_time,
                "perf/peak_mem_gib": self._peak_mem_gib(),
                # The loader planned the just-completed step using its zero-based index.
                **({f"mix/{name}": w for name, w in self.dataloader.weights(step - 1).items()}
                   if len(self.dataloader.names) > 1 else {}),
                # rank 0's streams; the other ranks' are within a window of them
                **{f"epoch/{name}": e for name, e in self.dataloader.epochs().items()},
                **extra,
            },
            step=step,
        )
    
    @debug_time
    def _build_model(self) -> nn.Module:
        """
        build, initialize and parallelize the model. sets self.parallel,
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
            model.to(self.device)
            model.init_weights()
            self.cp = self._context_parallelize(model)
            self._parallelize(model)
            return model

        with torch.device("meta"):
            model = build_model(model_cfg["name"], model_cfg["config"])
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

    def _parallelize(self, model: nn.Module) -> None:
        """
        attach DDP or FSDP as `self.parallel`. both expose `requires_sync`,
        `sync()` and `shard_dims`, so train_step doesn't branch on which.

        runs before _compile, so the grad hooks stay outside compiled code.
        """
        if self.parallelism == "ddp":
            self.parallel = DDP(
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
            self.parallel = FSDP(
                model,
                self.mesh,
                # one unit per block, same granularity as _compile (an
                # Identity is a block another pipeline stage holds)
                units=[block for block in model.blocks if not isinstance(block, nn.Identity)],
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
        sequence_parallel = tp_cfg["sequence_parallel"]
        plan = model.tp_plan(self.tp_size, vocab_parallel=tp_cfg["vocab_parallel"])
        # under pipeline parallel a stage holds only some of the modules
        plan = {
            role: [m for m in modules if not isinstance(m, nn.Identity)]
            for role, modules in plan.items()
        }
        # no regions (kimi shards only the vocab): nothing for sp to shard between
        sequence_parallel = sequence_parallel and bool(plan["regions"])
        # "batch" keeps each rank's chunk contiguous (no copies around the
        # collectives) but needs micro_batch_size % tp == 0
        sp_dim = tp_cfg["sp_dim"]
        return TP(
            self.mesh, **plan, dim="tp", sequence_parallel=sequence_parallel,
            seq_dim=0 if sp_dim == "batch" else 1,
            overlap=tp_cfg["overlap"] if sequence_parallel else "none",
        )
    
    @debug_time
    def _compile(self, model: nn.Module) -> None:
        """
        compile each block's forward: identical blocks share one graph, and
        the boundaries match fsdp's units.
        """
        if not self.config["compile"]:
            return
        mode = self.config["compile_mode"]
        # `forward`, not the module: module.compile() would also trace fsdp's
        # hooks, which must stay eager
        for block in model.blocks:
            # an Identity is a layer another pipeline stage holds
            if not isinstance(block, nn.Identity):
                block.forward = torch.compile(block.forward, mode=mode)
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
        if self.parallelism == "fsdp":
            self.parallel.finish_init()
        if self.tp is not None:
            self.tp.finish_init(model)
        if self.ep is not None:
            self.ep.finish_init(model)
        if self.pp is not None:
            self.pp.finish_init()

    @debug_time
    def _build_dataloader(self) -> MixtureLoader:
        return build_dataloader(
            self.config["data"], self.tokenizer, self.ignore_index,
            self.mesh.coordinate("dp"), self.dp_size,
            total_steps=self.num_train_steps,
            # a vlm's image spec, for caption sources
            vision=(
                (self.model.image_size, self.model.num_image_tokens)
                if self.model.num_image_tokens is not None else None
            ),
        )
    
    @debug_time
    def _load_eval_batches(self) -> list[dict[str, torch.Tensor]]:
        """
        this dp rank's held-out microbatches (on cpu): the first
        `eval.batches` of `eval.source`, read through the training loader's
        code with the training data's row format. fixed for the whole run.
        """
        ev = self.config["eval"]
        data_cfg = {
            **self.config["data"], "source": ev["source"], "mix": None,
            # one microbatch per rank per "step"
            "global_batch_size": self.micro_batch_size * self.dp_size,
        }
        loader = build_dataloader(
            data_cfg, self.tokenizer, self.ignore_index,
            self.mesh.coordinate("dp"), self.dp_size, total_steps=1,
            vision=(
                (self.model.image_size, self.model.num_image_tokens)
                if self.model.num_image_tokens is not None else None
            ),
        )
        try:
            stream = iter(loader)
            return [next(stream) for _ in range(ev["batches"])]
        finally:
            loader.close()

    @torch.no_grad()
    def evaluate(self) -> float:
        """
        the objective's mean loss over the held-out batches, averaged over
        the data ranks. a collective: every rank calls it on the same step.

        the rng is seeded for the pass and put back after it, so an
        objective that draws noise (masked diffusion) sees the same noise at
        every eval, and training's random stream is the one it would have
        been without the eval.
        """
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state(self.device) if self.on_cuda else None
        # shared by cp peers, which must draw the same noise for a row
        torch.manual_seed(self.seed + 1 + self.mesh.coordinate("dp"))
        loss = torch.zeros((), device=self.device)
        batches = (move_batch(batch, self.device) for batch in self.eval_batches)
        count = torch.zeros((), device=self.device, dtype=torch.long)
        if self.pp is not None:
            # stage by stage; only the last stage has the loss
            loss += self.pp.evaluate(batches, lambda batch: self._stage_forward(
                batch, self._loss_weight(batch, count)
            )).float()
            all_reduce(loss, self.mesh, "pp", "sum")
        else:
            for batch in batches:
                with self._autocast():
                    mean = self.objective.compute_loss(self.model, batch).float()
                    loss += mean * self._loss_weight(batch, count)
        loss *= self._token_correction(count)
        if self.parallelism == "fsdp":
            # no backward came to reshard the root unit
            self.parallel.reshard()
        if self.mesh.size(self.sync_axis) > 1:
            all_reduce(loss, self.mesh, self.sync_axis, "avg")
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng, self.device)
        return loss.item()

    @debug_time
    def _build_mesh(self) -> Mesh:
        """the config's mesh plus the derived data axis `dp` (core/mesh.py)."""
        return build_mesh(self.config["mesh"])

    def _shard_layout(self) -> ShardLayout:
        """how this run shards model/optimizer state, for the checkpointer."""
        return ShardLayout.of(self.model, self.parallel, self.mesh, tp=self.tp, ep=self.ep)

    def _writes_model_state(self) -> bool:
        """
        whether this rank writes model/optimizer state. one rank per distinct
        shard does: the one at coordinate 0 on every axis the state is
        replicated over. under ddp that is rank 0 alone; fsdp, tp and ep each
        add their shard axis.
        """
        shard_dims = (
            self.parallel.shard_dims
            + (self.tp.shard_dims if self.tp else ())
            + (self.ep.shard_dims if self.ep else ())
        )
        # (pp isn't here: every stage writes its own files)
        return all(
            self.mesh.coordinate(axis) == 0
            for axis in ("dp_replicate", "dp_shard", "cp", "tp", "ep")
            if axis in self.mesh.sizes and axis not in shard_dims
        )

    def _writes_dp_state(self) -> bool:
        """
        whether this rank writes rng, dataloader and prefetcher state, which is
        one file per dp coordinate. tp, cp and pp peers hold identical copies,
        so only coordinate 0 of those axes writes.
        """
        return all(
            self.mesh.coordinate(axis) == 0
            for axis in ("pp", "cp", "tp") if axis in self.mesh.sizes
        )

    @debug_time
    def checkpoint(self, step: int) -> None:
        # All ranks join the attempt, even when they have no files to write.
        self.checkpointer.begin(step)
        if self.tp is not None:
            # only the tp=0 peer's copy of a tp-replicated param is saved
            drift = self.tp.resync(self.model, self.optimizer)
            if drift > 0:
                print(
                    f"rank {self.rank}: tp replicas had drifted by {drift:.3e} at step {step}; "
                    "re-synced from tp coordinate 0"
                )
        if self._writes_model_state():
            layout = self._shard_layout()
            self.checkpointer.save_model(self.model, step, layout)
            self.checkpointer.save_optimizer(self.optimizer, step, layout, model=self.model)
        if self.rank == 0:
            self.checkpointer.save_scheduler(self.scheduler, step)
            self.checkpointer.save_trainer(
                {
                    "step": step,
                    "config": self.config,
                    "wandb_id": self.wandb_run.id if self.wandb_run else None,
                },
                step,
            )
        if self._writes_dp_state():
            dp_rank = self.mesh.coordinate("dp")
            rng = {"cpu_rng": torch.get_rng_state()}
            if self.on_cuda:
                rng["cuda_rng"] = torch.cuda.get_rng_state(self.device)
            self.checkpointer.save_rng(rng, step, dp_rank)
            self.checkpointer.save_dataloader(self.dataloader, step, dp_rank)
            # the prefetcher holds one batch training hasn't seen yet; save it
            # with the current data pass
            held = self.prefetcher.state_dict()
            self.checkpointer.save_prefetcher(held, step, dp_rank)
        if self.rank == 0 and self.keep_last_n is not None:
            # Only prune once the new step has accepted our writes, but before
            # publishing it, so keep_last_n older complete saves survive.
            self.checkpointer.prune(self.keep_last_n, keep=(step,))
        self.checkpointer.commit(step)

    def _on_sigterm(self, signum, frame) -> None:
        """
        first SIGTERM: checkpoint and exit at the next stop check. a second one
        more than 5s later: die now. the 5s window is there because one kill
        often arrives twice (directly, and forwarded by torchrun).
        """
        now = time.monotonic()
        if self._sigterm and now - self._sigterm_at > 5.0:
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            os.kill(os.getpid(), signal.SIGTERM)
        if not self._sigterm:
            self._sigterm_at = now
        self._sigterm = True

    def _stop_requested(self) -> bool:
        """
        has any rank been sent SIGTERM? a collective: ranks receive the signal
        at different times, so they vote here and all stop on the same step.
        costs a host sync, so it runs every `stop_check_every` steps.
        """
        flag = torch.tensor(float(self._sigterm), device=self.device)
        # axis by axis, the max reaches every rank of the mesh
        for axis in ("pp", "dp", "cp", "tp"):
            if self.mesh.sizes.get(axis, 1) > 1:
                all_reduce(flag, self.mesh, axis, "max")
        return flag.item() > 0

    def _resume_step(self) -> int | None:
        """
        the step to resume from per `checkpointing.resume` (null, "auto" or a
        step), or None to start fresh.
        """
        if self.resume is None:
            return None
        if self.resume == "auto":
            return self.checkpointer.latest()
        if isinstance(self.resume, int):
            step = self.checkpointer.valid_step(self.resume)
            assert step is not None, (
                f"checkpointing.resume={self.resume}: no complete checkpoint at that "
                f"step in {self.checkpointer_path}"
            )
            return step
        raise ValueError(
            f"checkpointing.resume={self.resume!r}: expected null, 'auto' or a training step"
        )

    def _resume(self) -> int:
        """restore everything from a checkpoint; returns the step to start at."""
        step = self._resume_step()
        if step is None:
            return 0

        state = self.checkpointer.load_trainer(step)
        # model/optimizer state reshards onto any mesh. the dataloader files
        # are one per dp coordinate, so they need the same number of data
        # ranks (the other axes can change: fsdp <-> ddp, adding tp or cp)
        saved_mesh = state["config"]["mesh"]
        saved_dp = (
            saved_mesh.get("dp", 1) * saved_mesh.get("dp_replicate", 1)
            * saved_mesh.get("dp_shard", 1) * saved_mesh.get("ep", 1)
        )
        assert saved_dp == self.dp_size or not self.resume_dataloader, (
            f"resume onto a different number of data ranks (checkpoint mesh {saved_mesh}: "
            f"{saved_dp}, config {self.config['mesh']}: {self.dp_size}) can't restore the "
            "per-rank dataloader state; set checkpointing.resume_dataloader to false to reshuffle"
        )
        # each pipeline stage saved its own files; with a different stage
        # count now, every tensor is looked up across all of them
        parts = self.checkpointer.parts_for(step, self.pp_size)
        layout = self._shard_layout()
        self.checkpointer.load_model(self.model, step, layout, parts=parts)
        self._resume_optimizer(step, layout, parts)

        dp_rank = self.mesh.coordinate("dp")
        if self.resume_dataloader:
            # None in older checkpoints: they resume one batch ahead
            held = self.checkpointer.load_prefetcher(step, dp_rank)
            if held is not None:
                self._resumed_batch = held["next_batch"]
            self.checkpointer.load_dataloader(self.dataloader, step, dp_rank)
            if self.dataloader.mix_changed and self._resumed_batch is not None:
                # its source labels index the checkpoint's SOURCES, not this mix's
                self._resumed_batch.pop("source", None)
        else:
            # a fresh shuffle, not the start of the run's own order again
            # (which the same seed would replay). it can still overlap what
            # the run already saw
            self.dataloader.reseed(self.dataloader.seed + step, step)
        # each dp rank's own stream (older checkpoints: rank 0's, in
        # trainer.pt). a rank with none, after growing the mesh, keeps its seed
        rng = self.checkpointer.load_rng(step, dp_rank)
        if rng is None and "cpu_rng" in state:
            rng = state
        if rng is not None:
            torch.set_rng_state(rng["cpu_rng"])
            if self.on_cuda and "cuda_rng" in rng:
                torch.cuda.set_rng_state(rng["cuda_rng"], self.device)
        # .get: older checkpoints have no wandb_id
        self.resume_wandb_id = state.get("wandb_id")
        return state["step"]

    def _resume_optimizer(self, step: int, layout: ShardLayout, parts: list[str] | None = None) -> None:
        """
        per-param state (adam moments) comes from the checkpoint, hparams
        from this config. lr comes from the checkpoint when the scheduler is
        resumed, else from this config's schedule at `step`.
        """
        # load_state_dict replaces param_groups, hparams included; keep ours
        config_hparams = [
            {k: v for k, v in group.items() if k != "params"}
            for group in self.optimizer.param_groups
        ]
        self.checkpointer.load_optimizer(
            self.optimizer, step, layout, parts=parts, model=self.model
        )
        lr_keys = ("lr", "initial_lr") if self.resume_scheduler else ()
        for group, hparams in zip(self.optimizer.param_groups, config_hparams, strict=True):
            group.update({k: v for k, v in hparams.items() if k not in lr_keys})

        if self.resume_scheduler:
            self.checkpointer.load_scheduler(self.scheduler, step)
        else:
            # fast-forward this config's schedule to `step` and apply its lr
            # now, or the first resumed step would use the step-0 lr
            self.scheduler.last_epoch = step
            lrs = self.scheduler.get_lr()
            for group, lr in zip(self.optimizer.param_groups, lrs, strict=True):
                group["lr"] = lr
            self.scheduler._last_lr = lrs

    def _grad_shard_dims(self, param: nn.Parameter) -> tuple[str, ...]:
        """the mesh axes `param`'s grad is sharded over (for the global grad norm)."""
        dims = self.parallel.shard_dims
        if self.tp is not None:
            dims = dims + self.tp.shard_dims_of(param)
        if self.ep is not None:
            dims = dims + self.ep.shard_dims_of(param)
        if self.pp is not None:
            dims = dims + self.pp.shard_dims_of(param)
        return dims

    def _autocast(self) -> torch.autocast:
        """bf16 autocast on cuda; off on cpu, which runs fp32."""
        return torch.autocast(
            device_type=self.device.type, dtype=torch.bfloat16, enabled=self.on_cuda
        )

    def _peak_mem_gib(self) -> float:
        return torch.cuda.max_memory_allocated() / 2**30 if self.on_cuda else 0.0

    def _tokens_per_micro(self) -> int:
        return self.micro_batch_size * self.config["data"]["seq_len"]

    def _loss_weight(
        self, batch: dict[str, torch.Tensor], count: torch.Tensor | None
    ) -> float | torch.Tensor:
        if count is None:
            return 1.0
        valid = self.objective.target_count(batch["labels"])
        count.add_(valid)
        # Keep backward magnitudes comparable to an ordinary mean. The exact
        # global denominator is only known after consuming the last microbatch.
        return valid / self._tokens_per_micro()

    def _token_correction(self, count: torch.Tensor) -> torch.Tensor:
        if self.dp_size > 1:
            all_reduce(count, self.mesh, "dp", "sum")
        # DP already averaged gradients (and averages reported losses).
        return self.dp_size * self._tokens_per_micro() / count.clamp_min(1)

    def micro_train_step(self, count: torch.Tensor | None = None) -> torch.Tensor:
        batch = next(self.prefetcher)
        with self._autocast():
            loss = self.objective.compute_loss(self.model, batch) * (
                self._loss_weight(batch, count) / self.microbatches_per_step
            )

        loss.backward()
        return loss.detach()

    def _stage_forward(
        self, batch: dict[str, torch.Tensor], scale: float | torch.Tensor
    ) -> torch.Tensor:
        """
        pipeline parallel: this stage's forward of one microbatch. the last
        stage returns the loss, times `scale`; the others their output activations (their final norm
        is an Identity). the previous stage's output arrives as
        batch["inputs_embeds"].
        """
        with self._autocast():
            if self.pp.is_last:
                return self.objective.compute_loss(self.model, batch) * scale
            inputs = {
                k: v for k, v in batch.items() if k not in ("input_ids", "labels", "source")
            }
            ids = batch["input_ids"]
            if self.cp is not None:
                # what the objective does on the last stage
                self.cp.set_documents(ids)
                ids = self.cp.local(ids)
            return self.model(ids, return_final_hidden=True, **inputs)

    def _sync_on_last(self) -> None:
        self.parallel.requires_sync = True

    def _before_stage_backward(self, batch: dict[str, torch.Tensor]) -> None:
        """
        pipeline parallel: a stage's backward of `batch` runs after later
        microbatches' forwards, so what its forward left behind is put back.
        """
        if self.parallelism == "fsdp":
            # the previous backward resharded the units a forward gathers
            self.parallel.prepare_backward()
        if self.cp is not None:
            # activation checkpointing re-runs the ring, which masks by the
            # documents of the last batch it was shown
            self.cp.set_documents(batch["input_ids"])

    def train_step(self) -> dict[str, torch.Tensor]:
        loss = torch.zeros((), device=self.device)
        # Packed text has a fixed count, so pays no extra kernel or collective.
        count = (torch.zeros((), device=self.device, dtype=torch.long)
                 if "labels" in self.dataloader.keys else None)
        self.parallel.requires_sync = False
        if self.pp is not None:
            # the schedule interleaves the microbatches' forwards and
            # backwards; only the step's last backward syncs grads
            loss += self.pp.step(
                lambda: next(self.prefetcher), lambda batch: self._stage_forward(
                    batch, self._loss_weight(batch, count) / self.microbatches_per_step
                ),
                self.microbatches_per_step, before_last_backward=self._sync_on_last,
                before_backward=self._before_stage_backward,
            )
        else:
            for _ in range(self.microbatches_per_step - 1):
                loss += self.micro_train_step(count)

            # only the last microbatch syncs grads (fsdp ignores this flag)
            self.parallel.requires_sync = True
            loss += self.micro_train_step(count)
        self.parallel.sync()
        if self.pp is not None:
            # after parallel.sync(), as for tp
            self.pp.sync()
        if self.tp is not None:
            # after parallel.sync(): ddp may still be all-reducing these grads
            self.tp.sync()
        if self.ep is not None:
            self.ep.sync()
        if count is not None:
            correction = self.microbatches_per_step * self._token_correction(count)
            grads = [p.grad for p in self.model.parameters() if p.grad is not None]
            torch._foreach_mul_(grads, correction)
            loss *= correction
        grad_norm = clip_grad_norm(
            self.model.parameters(), self.mesh, self.max_norm,
            shard_dims_of=self._grad_shard_dims,
            counts=self.pp.counts if self.pp is not None else None,
        )
        self.optimizer.step()
        self.optimizer.zero_grad()
        self.scheduler.step()

        # loss is this rank's; _run_steps averages it over the sync axis at log points
        return {"loss": loss, "grad_norm": grad_norm, **self._balance_experts()}

    def _source_losses(self) -> dict[str, float]:
        """
        a mix's mean training loss per source over the tokens seen since the
        last call ({} for a single source). a collective: every rank calls it
        at the same log point. a source with no rows in the window is left out.
        """
        if self.source_loss is None:
            return {}
        stats = self.source_loss.stats
        # sums over this rank's tokens; tp peers hold the same ones
        for axis in ("pp", "dp", "cp"):
            if self.mesh.sizes.get(axis, 1) > 1:
                all_reduce(stats, self.mesh, axis, "sum")
        sums, counts = stats.tolist()
        stats.zero_()
        return {
            f"loss/{name}": total / count
            for name, total, count in zip(self.dataloader.names, sums, counts, strict=True)
            if count > 0
        }

    def _balance_experts(self) -> dict[str, torch.Tensor]:
        """
        moe router-bias balancing, once per optimizer step. expert loads are
        summed over all data ranks so every rank applies the same update.
        returns balance metrics on device ({} for a dense model).
        """
        def reduce(load: torch.Tensor) -> torch.Tensor:
            if self.dp_size > 1:
                all_reduce(load, self.mesh, "dp", "sum")
            return load

        return self.model.balance_step(reduce)

    def _run_steps(self, start: int, end: int, checkpoint: bool) -> list[tuple[int, int, float]]:
        """
        step loop for train() and the --steps benchmark. metrics stay on the
        gpu until a log point so the cpu can run ahead. step time is averaged
        over the log window and excludes checkpoint saves.

        returns the log windows as (last step, steps, seconds).
        """
        tokens_per_step = self.config["data"]["seq_len"] * self.global_batch_size
        loss_sum = torch.zeros((), device=self.device)
        gnorm_sum = torch.zeros((), device=self.device)
        # any other train_step metrics (moe balance)
        extra_sums: dict[str, torch.Tensor] = {}
        window = 0
        windows: list[tuple[int, int, float]] = []
        t0 = time.perf_counter()

        for step in range(start, end):
            metrics = self.train_step()
            loss_sum += metrics.pop("loss")
            gnorm_sum += metrics.pop("grad_norm")
            for name, value in metrics.items():
                extra_sums[name] = extra_sums.get(name, 0) + value
            window += 1

            done = step + 1
            save = checkpoint and (done % self.save_steps == 0 or done == end)
            log = done % self.log_every == 0 or done == end
            # a stop turns this step into a log + save point
            stop = False
            if checkpoint and (save or log or done % self.stop_check_every == 0):
                stop = self._stop_requested()
            if self.eval_every and (done % self.eval_every == 0 or done == end):
                eval_start = time.perf_counter()
                val_loss = self.evaluate()
                if self.rank == 0:
                    print(f"eval step={done} || val_loss={val_loss:.4f}")
                    if self.wandb_run is not None:
                        self.wandb_run.log({"eval/loss": val_loss}, step=done)
                # not training time: keep it out of the window's step time
                t0 += time.perf_counter() - eval_start
            if save or log or stop:
                save = save or stop
                if self.pp is not None:
                    # only the last stage has the loss
                    all_reduce(loss_sum, self.mesh, "pp", "sum")
                if self.mesh.size(self.sync_axis) > 1:
                    all_reduce(loss_sum, self.mesh, self.sync_axis, "avg")
                loss = loss_sum.item() / window
                gnorm = gnorm_sum.item() / window
                extra = {name: total.item() / window for name, total in extra_sums.items()}
                extra.update(self._source_losses())
                elapsed = time.perf_counter() - t0
                windows.append((done, window, elapsed))
                step_time = elapsed / window
                if self.rank == 0:
                    self._log_metrics(loss, gnorm, done, tokens_per_step, step_time, extra)
                    print(
                        f"step={done} || loss={loss:.4f} || gnorm={gnorm:.3f} "
                        f"|| lr={self.scheduler.get_last_lr()[0]:.2e} "
                        f"|| tps={tokens_per_step / step_time:.0f}"
                        + "".join(
                            # a source's loss, like the step's
                            f" || {name}={value:.4f}" if name.startswith("loss/")
                            else f" || {name}={value:.3g}"
                            for name, value in extra.items()
                        )
                    )
                loss_sum.zero_()
                gnorm_sum.zero_()
                extra_sums.clear()
                window = 0
                if save:
                    self.checkpoint(done)
                if stop:
                    if self.rank == 0:
                        print(f"SIGTERM: checkpointed step {done}, exiting")
                    break
                t0 = time.perf_counter()

        if self.rank == 0:
            print(f"peak cuda mem: {self._peak_mem_gib():.2f} GiB")
        return windows

    @debug_time
    def train_n_step_test(self, n_steps: int, warmup_steps: int | None = None) -> None:
        """
        benchmark: n_steps without checkpointing, then the mean tok/s over
        the log windows that start after `warmup_steps` (compile, allocator
        and clock warmup; default min(20, n_steps // 2)). compare runs on
        this number, with the same warmup and step count, interleaved
        (notes/CHANGES.md).
        """
        if warmup_steps is None:
            warmup_steps = min(20, n_steps // 2)
        windows = self._run_steps(0, n_steps, checkpoint=False)
        steady = [(steps, secs) for done, steps, secs in windows if done - steps >= warmup_steps]
        if self.rank != 0:
            return
        if not steady:
            print(f"no log window starts after step {warmup_steps}: no steady-state tps")
            return
        steps = sum(s for s, _ in steady)
        tokens = self.config["data"]["seq_len"] * self.global_batch_size * steps
        print(
            f"steady tps (steps {n_steps - steps + 1}-{n_steps}): "
            f"{tokens / sum(t for _, t in steady):.0f}"
        )

    def train(self) -> None:
        signal.signal(signal.SIGTERM, self._on_sigterm)
        try:
            self._run_steps(self.start_step, self.num_train_steps, checkpoint=True)
        finally:
            # nothing checks the flag after the loop, so SIGTERM kills again
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            try:
                # the last async save must finish before exit
                self.checkpointer.wait()
            finally:
                # so a crash shows as crashed in wandb, not "running"
                if self.wandb_run is not None:
                    self.wandb_run.finish()
