"""
training orchestrator: build -> init -> parallelize -> compile -> optimizer -> data

what the step loop watches besides the loss (docs/observability.md):
  - where the time goes: per-phase wall time and each rank's loader wait,
    flushed into the metrics at log points (profiling/phases.py)
  - MFU, for the models the README's FLOP formula covers (profiling/flops.py)
  - a non-finite loss or grad norm stops every rank on the same step, before
    any checkpoint could hold the bad update; a loss spike is flagged
  - SIGTERM: ranks vote at stop checks, spaced by wall time (`_vote`)
"""

import atexit
import math
import os
import signal
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime

import torch
from torchure.checkpoint.checkpointer import Checkpointer, ShardLayout
from torchure.core.collective import all_reduce
from torchure.config import load_config, validate
from torchure.kernels import set_triton_kernels
from torchure.core.mesh import Mesh, build_mesh
from torchure.dataloader.builder import build_dataloader
from torchure.dataloader.mixture import MixtureLoader
from torchure.dataloader.prefetcher import CUDAPrefetcher, move_batch
from torchure.dataloader.replay import ReplayLoader, cached_eval, eval_sources
from torchure.models.lora import (
    has_lora,
    lora_param_names,
    non_trainable_keys,
    save_adapter_only,
)
from torchure.objectives.autoregressive import SourceLoss
from torchure.objectives.builder import build_objective
from torchure.optimizer.builder import build_optimizer, build_scheduler
from torchure.profiling.flops import flops_per_token, mfu
from torchure.profiling.phases import STARTUP, PhaseTimer, timed
from torchure.train.parallelize import ParallelContext
from torchure.train.record import RunRecord
from torchure.utils import checkpoint_dir, load_tokenizer

try:
    import wandb
except ImportError:
    wandb = None

# reduces cuda allocator fragmentation near peak hbm; setdefault lets callers override
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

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


class NonFiniteError(RuntimeError):
    """a loss or grad norm was nan / inf: every rank raises this on the same step."""


@dataclass
class Vote:
    """what one stop check (`Trainer._vote`) agreed on, the same on every rank."""
    # some rank was sent SIGTERM
    stop: bool = False
    # steps until the next stop check, decided by rank 0 (0: not time-aware)
    interval: int = 0
    # first step of the window with a non-finite grad norm (global), or None
    bad_norm: int | None = None
    # rank -> first step of the window where its loss was non-finite
    bad_loss: dict[int, int] = field(default_factory=dict)

    @property
    def nonfinite(self) -> bool:
        return self.bad_norm is not None or bool(self.bad_loss)


class Trainer:
    # replaced per run by _setup_monitoring; here so that train_step also
    # works on an instance put together by hand (tests/experimental_archs.py)
    timer = PhaseTimer()

    def __init__(
        self,
        train_config_path: str,
        rank: int,
        local_rank: int,
        world_size: int,
        benchmark: bool = False,
        flex_cp: bool = False,
        dry_run: bool = False,
    ):
        self.launch_started = time.perf_counter()
        self.config = load_config(train_config_path)
        if flex_cp:
            self.config["cp"]["flex"] = True
        validate(self.config, world_size)
        set_triton_kernels(self.config["triton_kernels"])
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
        self.ignore_index = self.config["objective"]["config"]["ignore_index"]
        self.tokenizer = load_tokenizer(self.config["data"]["tokenizer"])

        self.parallel = ParallelContext(self.config, self.mesh, self.device)
        if dry_run:
            # --dry-run: everything below on the meta device, the data
            # sources opened, a report, and nothing trained or written
            from torchure.train.preflight import preflight
            preflight(self)
            return
        self.model = self.parallel.build_model()
        if self.config["cp"]["flex"]:
            if not self.on_cuda or self.parallel.cp is None:
                raise ValueError("cp.flex requires CUDA and mesh.cp > 1")
            self.parallel.cp.flex = True
        self.model.activation_checkpointing = self.config["activation_checkpointing"]
        self.eos_id = self.tokenizer.token_to_id(self.config["data"]["eos_token"])
        if self.config["doc_mask"]:
            assert self.model.supports_doc_mask, (
                f"doc_mask: model {self.config['model']['name']!r} doesn't support document masking"
            )
            if not getattr(self.model, "causal", True):
                # layers.doc_mask is causal, and finds documents by eos in the
                # (possibly noised) input ids: the objective masks instead,
                # by the documents of the clean batch (set below)
                assert self.parallel.cp is None, (
                    "doc_mask with causal: false doesn't support context parallel"
                )
            elif self.parallel.cp is not None:
                # a cp rank sees only its tokens of a row: the ring masks by
                # document instead, and the model's own doc mask stays off
                self.parallel.cp.doc_eos = self.eos_id
            else:
                self.model.doc_mask_eos = self.eos_id
        # each data rank has own random stream, useful for random
        # dropout and masking. tp peers share dp coord
        torch.manual_seed(self.seed + 1 + self.mesh.coordinate("dp"))
        self.parallel.compile(self.model)

        obj_cfg = self.config["objective"]
        self.objective = build_objective(obj_cfg["name"], obj_cfg["config"])
        if self.config["doc_mask"] and not getattr(self.model, "causal", True):
            assert hasattr(self.objective, "doc_eos_id"), (
                f"doc_mask with causal: false needs an objective that masks by document; "
                f"{obj_cfg['name']!r} doesn't"
            )
            self.objective.doc_eos_id = self.eos_id
        # the fused loss reads the head weight directly, bypassing tp's hooks
        self.objective.tp = self.parallel.tp
        # under cp the objective keeps this rank's tokens of each row
        self.objective.cp = self.parallel.cp
        optim_cfg = self.config["optimizer"]
        self.optimizer = build_optimizer(
            self.model, optim_cfg["name"], optim_cfg["config"], self._shard_layout(), self.mesh
        )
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
        self.eval_manifests = {}
        self.eval_sets = {
            name: self._load_eval_batches(source, name)
            for name, source in eval_sources(self.config).items()
        } if self.eval_every else {}
        self.eval_batches = self.eval_sets.get("default", self.eval_sets.get("heldout", []))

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
            part=f"pp{self.mesh.coordinate('pp')}_" if self.parallel.pp_size > 1 else "",
            # snapshot to cpu, write in a background thread while training runs
            async_save=self.config["checkpointing"]["async_save"],
        )
        self.resume = self.config["checkpointing"]["resume"]
        self.save_steps = self.config["checkpointing"]["save_steps"]
        # complete checkpoints to keep besides the one being written; None = all
        self.keep_last_n = self.config["checkpointing"]["keep_last_n"]
        # the step loop syncs with the host only at log points and stop
        # checks (_setup_monitoring)
        self.log_every = self.config["log_every"]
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
        self.parent_checkpoint = None
        self.start_step = self._resume()
        self._setup_monitoring()
        self.record = RunRecord(
            self.checkpointer_path, self.config, self.dataloader, self.eval_manifests,
            self.parent_checkpoint, self.launch_started, step=self.start_step,
            start={
                **{f"startup/{name}": seconds for name, seconds in STARTUP.items()},
                **({"perf/flops_per_token": self.flops_per_token}
                   if self.flops_per_token is not None else {}),
            },
        ) if self.rank == 0 and not benchmark else None
        self._setup_wandb()

        # must come after _resume restores the dataloader state. the loader
        # never runs out: each source starts its next epoch itself.
        # atexit is only the fallback for `close` (see there)
        atexit.register(self.dataloader.close)
        self.prefetcher = CUDAPrefetcher(
            self.dataloader, self.device, first_batch=self._resumed_batch
        )

        # set by the SIGTERM handler train() installs; see _vote
        self._sigterm = False
        self._sigterm_at = 0.0

    def close(self) -> None:
        """
        stop the loader's threads and kill its worker processes. the
        entrypoint calls this before the interpreter starts to exit, not
        from atexit: python joins a process pool's threads BEFORE it runs
        atexit hooks, and a pool that lost a worker waits there for the
        others to die of a SIGTERM they ignore (dataloader/mixture.py), so
        the run would hang after its last checkpoint instead of exiting
        (tests/data_workers_sigterm.py).
        """
        loader = getattr(self, "dataloader", None)
        if loader is None:
            return
        # the workers die first: once a pool is broken, its own shutdown()
        # (which the loader's close() calls before killing anyone) blocks on
        # a lock held by the thread waiting for them. this reaches into the
        # loader's pool; it belongs in MixtureLoader.close(), and is
        # harmless once that kills before it shuts down
        pool = getattr(loader, "workers", None)
        for process in list((getattr(pool, "_processes", None) or {}).values()):
            process.kill()
        loader.close()

    def _setup_monitoring(self) -> None:
        """
        the step loop's observability state. the `perf` and `monitor` blocks
        and `checkpointing.stop_check_seconds` are read with .get: a config
        loaded by an older config.py has none of them.
        """
        perf = self.config.get("perf") or {}
        monitor = self.config.get("monitor") or {}
        # per-phase wall time of this rank's step loop, flushed at log points
        self.timer = PhaseTimer(sync=bool(perf.get("profile_sync", False)))
        # dense bf16 peak of ONE device, TFLOP/s; None = no MFU
        self.peak_tflops = perf.get("peak_tflops")
        # FLOPs per trained token, or None where the formula doesn't apply
        # (then no MFU either). rank 0 logs, so only it builds the meta model
        self.flops_per_token, self.flops_note = (
            flops_per_token(self.config) if self.rank == 0 else (None, "")
        )
        if self.rank == 0:
            if self.flops_per_token is None:
                print(f"flops/token: not counted ({self.flops_note}); no MFU")
            else:
                print(f"flops/token: {self.flops_per_token / 1e9:.3f} G = {self.flops_note}"
                      + ("" if self.peak_tflops else "; set perf.peak_tflops for MFU"))
        # a window whose loss is more than `spike_factor` x the running mean
        # of the windows before it is flagged (a warning and a metric; the
        # run goes on). None = off. the mean is an ema over log windows
        self.spike_factor = monitor.get("spike_factor", 1.5)
        self.spike_ema = monitor.get("spike_ema", 0.9)
        # flag nothing until the reference has seen this many windows
        self.spike_warmup = monitor.get("spike_warmup", 5)
        self._loss_ref = 0.0
        self._loss_ref_windows = 0
        # stop checks. an explicit stop_check_every is a fixed step interval.
        # otherwise they are spaced so that one comes about every
        # stop_check_seconds of wall time (and at every log point, as
        # before): with slow steps, log points alone are further apart than
        # the grace period a launcher gives after SIGTERM (torchrun: 30s).
        # None = log points only
        self.stop_check_every = self.config["checkpointing"]["stop_check_every"]
        self.stop_check_seconds = self.config["checkpointing"].get("stop_check_seconds", 10.0)
        # per-rank loader wait since the last log point, summed over the
        # stop checks in between: seconds in total, longest single wait
        self._wait_total = [0.0] * self.world_size
        self._wait_worst = [0.0] * self.world_size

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

    def _log_metrics(self, pending, losses, norms, tokens_per_step, step_time, extra, evaluation):
        step = pending[-1][0]
        window_metrics = {
            "perf/tps": tokens_per_step / step_time,
            "perf/step_time": step_time,
            "perf/peak_mem_gib": self._peak_mem_gib(),
            # The loader planned the just-completed step using its zero-based index.
            **({f"mix/{name}": w for name, w in self.dataloader.weights(step - 1).items()}
               if len(self.dataloader.names) > 1 else {}),
            # rank 0's streams; the other ranks' are within a window of them
            **{f"epoch/{name}": e for name, e in self.dataloader.epochs().items()},
            **extra,
        }
        events = []
        for (done, lr, timestamp), loss, norm in zip(pending, losses, norms, strict=True):
            metrics = {"train/loss": loss, "train/grad_norm": norm, "train/lr": lr,
                       "train/tokens": done * tokens_per_step}
            if done == step:
                metrics.update(window_metrics)
            events.append(("train", done, timestamp, metrics))
        if evaluation:
            events.append(("eval", step, time.perf_counter(), evaluation))
        if self.record is not None:
            self.record.log_many(events)
        if self.wandb_run is not None:
            # W&B cannot append to an already committed step. Merge coincident evals.
            for event, done, _, metrics in events:
                if event == "train":
                    values = metrics | evaluation if done == step else metrics
                    self.wandb_run.log(values, step=done, commit=True)
    
    @timed("build_dataloader")
    def _build_dataloader(self) -> MixtureLoader | ReplayLoader:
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
    
    @timed("load_eval_batches")
    def _load_eval_batches(self, source, name: str):
        """Finite global token cache or legacy fixed microbatches per rank."""
        cached = cached_eval(
            self.config, source, self.tokenizer, self.ignore_index,
            self.mesh.coordinate("dp"), self.dp_size,
            pinned_source=self.dataloader.manifests["data"]["source"] if source is None else None,
        )
        if cached is not None:
            self.eval_manifests[name] = {"data": cached.manifest}
            return cached
        ev = self.config["eval"]
        data_cfg = {
            **self.config["data"], "source": source, "mix": None, "replay": None,
            "shuffle_buffer_rows": 0,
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
            self.eval_manifests[name] = loader.manifests
            stream = iter(loader)
            return [next(stream) for _ in range(ev["batches"])]
        finally:
            loader.close()

    @torch.no_grad()
    def evaluate(self, eval_batches=None) -> float:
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
        training = self.model.training
        source_loss = getattr(self.objective, "source_loss", None)
        try:
            self.model.eval()
            if source_loss is not None:
                self.objective.source_loss = None
            # CP peers must draw the same noise for a row.
            torch.manual_seed(self.seed + 1 + self.mesh.coordinate("dp"))
            return self._evaluate_batches(self.eval_batches if eval_batches is None else eval_batches)
        finally:
            if source_loss is not None:
                self.objective.source_loss = source_loss
            self.model.train(training)
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state(cuda_rng, self.device)

    def _evaluate_batches(self, eval_batches) -> float:
        loss = torch.zeros((), device=self.device)
        batches = (move_batch(batch, self.device) for batch in eval_batches)
        count = torch.zeros((), device=self.device, dtype=torch.long)
        if self.parallel.pp is not None:
            # stage by stage; only the last stage has the loss
            loss += self.parallel.pp.evaluate(batches, lambda batch: self._stage_forward(
                batch, self._loss_weight(batch, count)
            )).float()
            all_reduce(loss, self.mesh, "pp", "sum")
        else:
            for batch in batches:
                with self._autocast():
                    mean = self.objective.compute_loss(self.model, batch).float()
                    loss += mean * self._loss_weight(batch, count)
        loss *= self._token_correction(count)
        if self.config["parallelism"] == "fsdp":
            # no backward came to reshard the root unit
            self.parallel.dp.reshard()
        if self.mesh.size(self.parallel.sync_axis) > 1:
            all_reduce(loss, self.mesh, self.parallel.sync_axis, "avg")
        return loss.item()

    @timed("build_mesh")
    def _build_mesh(self) -> Mesh:
        """the config's mesh plus the derived data axis `dp` (core/mesh.py)."""
        return build_mesh(self.config["mesh"])

    def _shard_layout(self) -> ShardLayout:
        """how this run shards model/optimizer state, for the checkpointer."""
        return ShardLayout.of(self.model, self.parallel.dp, self.mesh, tp=self.parallel.tp, ep=self.parallel.ep)

    def _writes_model_state(self) -> bool:
        """
        whether this rank writes model/optimizer state. one rank per distinct
        shard does: the one at coordinate 0 on every axis the state is
        replicated over. under ddp that is rank 0 alone; fsdp, tp and ep each
        add their shard axis.
        """
        shard_dims = (
            self.parallel.dp.shard_dims
            + (self.parallel.tp.shard_dims if self.parallel.tp else ())
            + (self.parallel.ep.shard_dims if self.parallel.ep else ())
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

    def checkpoint(self, step: int, resync: bool = True) -> None:
        # All ranks join the attempt, even when they have no files to write.
        self.checkpointer.begin(step)
        if resync:
            # (the step loop does it itself, before it logs the save's step)
            self._tp_resync(step)
        adapter_only = save_adapter_only(self.config)
        if self._writes_model_state():
            layout = self._shard_layout()
            self.checkpointer.save_model(
                self.model, step, layout, only_trainable=adapter_only,
            )
            self.checkpointer.save_optimizer(self.optimizer, step, layout, model=self.model)
        if self.rank == 0:
            self.checkpointer.save_scheduler(self.scheduler, step)
            self.checkpointer.save_trainer(
                {
                    "step": step,
                    "config": self.config,
                    "adapter_only": adapter_only,
                    "wandb_id": self.wandb_run.id if self.wandb_run else None,
                    "attempt": self.record.id if self.record else None,
                    # Replay regenerates the held batch, even on a different mesh.
                    "replay": self.dataloader.state_dict(prefetched=True)
                    if isinstance(self.dataloader, ReplayLoader) else None,
                },
                step,
            )
        if self._writes_dp_state():
            dp_rank = self.mesh.coordinate("dp")
            rng = {"cpu_rng": torch.get_rng_state()}
            if self.on_cuda:
                rng["cuda_rng"] = torch.cuda.get_rng_state(self.device)
            self.checkpointer.save_rng(rng, step, dp_rank)
            if not isinstance(self.dataloader, ReplayLoader):
                self.checkpointer.save_dataloader(self.dataloader, step, dp_rank)
                held = self.prefetcher.state_dict()
                self.checkpointer.save_prefetcher(held, step, dp_rank)
        # Prune on rank 0 before publishing (inside the background writer when
        # async_save=True) so keep_last_n older complete saves survive without
        # stalling training on directory deletion.
        keep_last_n = self.keep_last_n if self.rank == 0 else None
        self.checkpointer.commit(step, keep_last_n=keep_last_n)

    def _tp_resync(self, step: int) -> float | None:
        """
        before a save: make the tp peers' replicated state equal again (only
        the tp=0 peer's copy is saved) and return how far apart it had been,
        the largest |difference| on any rank; None without tp. a collective.

        0.0 is the only healthy value: peers compute the same update from the
        same inputs, so any drift is a nondeterministic kernel or a bug, and
        between checkpoints the peers were training different models. logged
        as `tp/replica_drift`, with a warning when it is not zero.
        """
        if self.parallel.tp is None:
            return None
        # (float(... or 0): a resync that returns nothing reads as no drift)
        drift = float(self.parallel.tp.resync(self.model, self.optimizer) or 0.0)
        if drift > 0:
            print(
                f"rank {self.rank}: tp replicas had drifted by {drift:.3e} at step {step}; "
                "re-synced from tp coordinate 0", file=sys.stderr,
            )
        worst = torch.tensor(drift, dtype=torch.float64, device=self.device)
        worst = self._mesh_max(worst).item()
        if worst > 0 and self.rank == 0:
            print(
                f"WARNING: tp replica drift {worst:.3e} at step {step} (largest on any rank). "
                "tp peers held different copies of replicated params / optimizer state since "
                "the last save; they were re-synced from tp coordinate 0. expected exactly 0"
            )
        return worst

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

    def _mesh_max(self, tensor: torch.Tensor) -> torch.Tensor:
        """elementwise max of `tensor` over every rank, in place. a collective."""
        # axis by axis, the max reaches every rank of the mesh
        for axis in ("pp", "dp", "cp", "tp"):
            if self.mesh.sizes.get(axis, 1) > 1:
                all_reduce(tensor, self.mesh, axis, "max")
        return tensor

    @staticmethod
    def _first_nonfinite(values: list[torch.Tensor], first_step: int) -> torch.Tensor:
        """
        the step (counting `values` from `first_step`) of the first nan / inf
        in `values`, or 0 if all are finite. stays on the device: no sync.
        """
        bad = ~torch.isfinite(torch.stack(values))
        # argmax of a 0/1 vector is its first 1
        first = bad.to(torch.float64).argmax() + first_step
        return torch.where(bad.any(), first, 0).to(torch.float64)

    def _vote(
        self, losses: list[torch.Tensor], norms: list[torch.Tensor], first_step: int,
        interval: int,
    ) -> Vote:
        """
        the stop check: one small max-reduce over the mesh and one host sync,
        on which every rank learns the same four things.

          - has any rank been sent SIGTERM? ranks receive the signal at
            different times, so they vote and all stop on the same step
          - `interval`, rank 0's choice of how many steps until the next
            check. only rank 0's clock is read, so ranks can't disagree
            about when to vote next (a rank voting alone would hang)
          - was any loss or grad norm of the window so far (`losses`,
            `norms`, the steps from `first_step` on) non-finite, and on which
            rank? scanned here from values the loop holds anyway, so
            detection costs nothing per step
          - how long each rank waited on its loader since the last check

        a collective: every rank calls it on the same step. every save is
        preceded by one, covering every step up to the save, so a checkpoint
        is never written past a non-finite step.
        """
        size = self.world_size
        waited, worst = self.prefetcher.take_wait()
        host = [0.0] * (3 + 3 * size)
        host[0] = float(self._sigterm)
        host[1] = float(interval) if self.rank == 0 else 0.0
        host[3 + size + self.rank] = waited
        host[3 + 2 * size + self.rank] = worst
        # float64: step numbers stay exact
        flags = torch.tensor(host, dtype=torch.float64, device=self.device)
        # the grad norm is global, so every rank fills in the same step
        flags[2] = self._first_nonfinite(norms, first_step)
        flags[3 + self.rank] = self._first_nonfinite(losses, first_step)
        values = self._mesh_max(flags).tolist()
        for rank in range(size):
            self._wait_total[rank] += values[3 + size + rank]
            self._wait_worst[rank] = max(self._wait_worst[rank], values[3 + 2 * size + rank])
        return Vote(
            stop=values[0] > 0,
            interval=int(values[1]),
            bad_norm=int(values[2]) or None,
            bad_loss={rank: int(values[3 + rank]) for rank in range(size) if values[3 + rank] > 0},
        )

    def _vote_interval(self, steps: int, seconds: float) -> int:
        """
        rank 0's choice of the steps until the next stop check, from the
        `steps` it just timed at `seconds`: as many as fit in
        stop_check_seconds, at least 1, at most a log window (log points
        check anyway). 0 when the checks aren't time-aware.
        """
        if self.stop_check_every or not self.stop_check_seconds:
            return 0
        step_time = max(seconds, 1e-9) / max(steps, 1)
        return max(1, min(self.log_every, int(self.stop_check_seconds / step_time)))

    def _abort_nonfinite(self, done: int, vote: Vote, reduced: bool = False) -> None:
        """
        stop on a non-finite loss / grad norm. every rank gets here on the
        same step with the same `vote`, and raises; nothing is saved, so the
        newest checkpoint is from before the bad step.
        `reduced`: found in the log point's
        reduced values rather than by a vote, so no rank can be named.
        """
        step = min([*vote.bad_loss.values(), *([vote.bad_norm] if vote.bad_norm else [])])
        parts = []
        ranks = sorted(rank for rank, at in vote.bad_loss.items() if at == step)
        if ranks:
            parts.append(f"loss on rank {', '.join(map(str, ranks))}")
        if vote.bad_norm == step:
            parts.append("loss or grad norm (as reduced over the ranks)" if reduced
                         else "global grad norm")
        message = (
            f"non-finite {' and '.join(parts)} at step {step}; "
            f"stopped every rank at step {done} without saving"
        )
        if self.rank in vote.bad_loss:
            print(f"rank {self.rank}: non-finite loss at step {vote.bad_loss[self.rank]}",
                  file=sys.stderr)
        # the async save of an earlier (finite) step may still be in flight
        # on any rank: all finish theirs before rank 0 looks for the newest
        self.checkpointer.wait()
        self._mesh_max(torch.zeros((), device=self.device))
        if self.rank == 0:
            latest = None if self.benchmark else self.checkpointer.latest()
            print(
                f"ABORT: {message}. "
                + ("no checkpoint to resume from" if latest is None else
                   f"the newest checkpoint is step {latest}, from before the bad update")
            )
            if self.record is not None:
                self.record.log("abort", done, {
                    "reason": "nonfinite", "first_bad_step": step,
                    "bad_loss_ranks": {str(r): at for r, at in vote.bad_loss.items()},
                    "bad_grad_norm_step": vote.bad_norm,
                })
        raise NonFiniteError(message)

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
            self._initialize_weights()
            return 0

        state = self.checkpointer.load_trainer(step)
        self.parent_checkpoint = {
            "path": self.checkpointer_path, "step": step, "attempt": state.get("attempt"),
        }
        saved_scheduler = state["config"]["optimizer"]["scheduler"]["type"]
        current_scheduler = self.config["optimizer"]["scheduler"]["type"]
        if self.resume_scheduler and saved_scheduler != current_scheduler:
            raise ValueError(
                f"cannot resume {saved_scheduler} scheduler state into {current_scheduler}; "
                "set checkpointing.resume_scheduler=false for an intentional schedule change"
            )
        # model/optimizer state reshards onto any mesh. the dataloader files
        # are one per dp coordinate, so they need the same number of data
        # ranks (the other axes can change: fsdp <-> ddp, adding tp or cp)
        saved_mesh = state["config"]["mesh"]
        saved_dp = (
            saved_mesh.get("dp", 1) * saved_mesh.get("dp_replicate", 1)
            * saved_mesh.get("dp_shard", 1) * saved_mesh.get("ep", 1)
        )
        replay = isinstance(self.dataloader, ReplayLoader)
        if self.resume_dataloader and replay != (state.get("replay") is not None):
            raise ValueError("switching replay mode requires checkpointing.resume_dataloader=false")
        # a different number of data ranks: the streaming loader deals what
        # the old ranks had not consumed to the new ones (dataloader/remesh.py)
        remesh = not replay and self.resume_dataloader and saved_dp != self.dp_size
        # each pipeline stage saved its own files; with a different stage
        # count now, every tensor is looked up across all of them
        parts = self.checkpointer.parts_for(step, self.parallel.pp_size)
        layout = self._shard_layout()
        if state.get("adapter_only"):
            init = self.config["init_from"]
            if not (init["hf"] or init["checkpoint"]):
                saved_init = state.get("config", {}).get("init_from")
                raise ValueError(
                    f"checkpoint {step} saved adapters only and needs init_from to reload base "
                    f"weights (original init_from: {saved_init})"
                )
            self._initialize_weights()
            self.checkpointer.load_model(
                self.model, step, layout, parts=parts,
                ignore_missing=non_trainable_keys(self.model),
            )
        else:
            self.checkpointer.load_model(self.model, step, layout, parts=parts)
        self._resume_optimizer(step, layout, parts)

        dp_rank = self.mesh.coordinate("dp")
        if self.resume_dataloader and replay:
            self.dataloader.load_state_dict(state["replay"])
        elif remesh:
            # every old rank's loader state. their held batches are not
            # restored: load_states hands those rows out again
            self.dataloader.load_states([
                self.checkpointer._load(step, f"dataloader_dp{r}.pt", weights_only=False)
                for r in range(saved_dp)
            ], held=self.checkpointer.load_prefetcher(step, 0) is not None)
        elif self.resume_dataloader:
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

    def _initialize_weights(self) -> None:
        """A new experiment: load weights without optimizer, schedule or stream state."""
        init = self.config["init_from"]
        if init["checkpoint"]:
            path = os.path.abspath(os.path.expanduser(init["checkpoint"]))
            if path == os.path.abspath(self.checkpointer_path):
                raise ValueError("init_from.checkpoint must use a different destination run")
            if not os.path.isdir(path):
                raise ValueError(f"init_from.checkpoint does not exist: {path}")
            source = Checkpointer(path)
            step = source.latest() if init["step"] is None else source.valid_step(init["step"])
            if step is None:
                raise ValueError(f"no complete initialization checkpoint in {path}")
            lora_keys = lora_param_names(self.model) if has_lora(self.model) else None
            source.load_model(
                self.model, step, self._shard_layout(),
                parts=source.parts_for(step, self.parallel.pp_size),
                ignore_missing=lora_keys,
            )
            self.parent_checkpoint = {"kind": "weights", "path": path, "step": step}
        elif init["hf"]:
            from torchure.models.hf_import import (
                IMPORTERS, hf_weight_key, load_hf_weights, open_repo, read_tensors,
            )
            import json
            import inspect
            from torchure.models.builder import MODEL_REGISTRY

            reader = open_repo(init["hf"])
            model_name = self.config["model"]["name"]
            config_of, _ = IMPORTERS[model_name]
            hf_config = config_of(json.loads(reader.read("config.json")))
            effective = inspect.signature(MODEL_REGISTRY[model_name]).bind(
                **self.config["model"]["config"]
            )
            effective.apply_defaults()
            # Shapes alone do not detect a different norm epsilon or attention layout.
            for key, value in hf_config.items():
                requested = effective.arguments.get(key)
                if requested is not None and requested != value:
                    raise ValueError(f"init_from.hf {key}={value}, model requests {requested}")
            # null is a real setting here (plain rope), not "take the repo's"
            stored, requested = (c.get("rope_scaling") for c in (hf_config, effective.arguments))
            if stored != requested:
                raise ValueError(f"init_from.hf rope_scaling={stored}, model requests {requested}")
            params = dict(self.model.named_parameters())
            lora_keys = lora_param_names(self.model) if has_lora(self.model) else None
            load_hf_weights(
                self.model, init["hf"], model_name,
                tensors=read_tensors(
                    reader, include=lambda name: hf_weight_key(name, model_name, params) in params,
                ),
                layout=self._shard_layout(),
                ignore_missing=lora_keys,
            )
            self.parent_checkpoint = {
                "kind": "hf", "path": init["hf"], "revision": getattr(reader, "revision", None),
            }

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

    def _next_batch(self) -> dict[str, torch.Tensor]:
        """the next microbatch; the wait for it is the `data` phase."""
        self.timer.lap("forward_backward")
        batch = next(self.prefetcher)
        self.timer.lap("data")
        return batch

    def micro_train_step(self, count: torch.Tensor | None = None) -> torch.Tensor:
        batch = self._next_batch()
        with self._autocast():
            loss = self.objective.compute_loss(self.model, batch) * (
                self._loss_weight(batch, count) / self.microbatches_per_step
            )

        loss.backward()
        self.timer.lap("forward_backward")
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
            if self.parallel.pp.is_last:
                return self.objective.compute_loss(self.model, batch) * scale
            inputs = {
                k: v for k, v in batch.items() if k not in ("input_ids", "labels", "source")
            }
            ids = batch["input_ids"]
            if self.parallel.cp is not None:
                # what the objective does on the last stage
                self.parallel.cp.set_documents(ids)
                ids = self.parallel.cp.local(ids)
            return self.model(ids, return_final_hidden=True, **inputs)

    def _sync_on_last(self) -> None:
        self.parallel.dp.requires_sync = True

    def _before_stage_backward(self, batch: dict[str, torch.Tensor]) -> None:
        """
        pipeline parallel: a stage's backward of `batch` runs after later
        microbatches' forwards, so what its forward left behind is put back.
        """
        if self.config["parallelism"] == "fsdp":
            # the previous backward resharded the units a forward gathers
            self.parallel.dp.prepare_backward()
        if self.parallel.cp is not None:
            # activation checkpointing re-runs the ring, which masks by the
            # documents of the last batch it was shown
            self.parallel.cp.set_documents(batch["input_ids"])

    def train_step(self) -> dict[str, torch.Tensor]:
        """
        one optimizer step. timed in phases (profiling/phases.py):
        `data` the waits for microbatches, `forward_backward` (with the
        reductions ddp / fsdp start from inside backward), `grad_sync`
        finishing them plus the tp / pp / ep syncs and the token-count
        correction, `optimizer` the clip (a global norm: collectives) and the
        update. `other` is the loop's bookkeeping between steps.
        """
        self.timer.lap("other")
        loss = torch.zeros((), device=self.device)
        # Packed text has a fixed count, so pays no extra kernel or collective.
        count = (torch.zeros((), device=self.device, dtype=torch.long)
                 if "labels" in self.dataloader.keys else None)
        self.parallel.dp.requires_sync = False
        if self.parallel.pp is not None:
            # the schedule interleaves the microbatches' forwards and
            # backwards; only the step's last backward syncs grads
            loss += self.parallel.pp.step(
                self._next_batch, lambda batch: self._stage_forward(
                    batch, self._loss_weight(batch, count) / self.microbatches_per_step
                ),
                self.microbatches_per_step, before_last_backward=self._sync_on_last,
                before_backward=self._before_stage_backward,
            )
            self.timer.lap("forward_backward")
        else:
            for _ in range(self.microbatches_per_step - 1):
                loss += self.micro_train_step(count)

            # only the last microbatch syncs grads (fsdp ignores this flag)
            self.parallel.dp.requires_sync = True
            loss += self.micro_train_step(count)
        self.parallel.finish_backward()
        if count is not None:
            correction = self.microbatches_per_step * self._token_correction(count)
            grads = [p.grad for p in self.model.parameters() if p.grad is not None]
            torch._foreach_mul_(grads, correction)
            loss *= correction
        self.timer.lap("grad_sync")
        grad_norm = self.parallel.clip_grad_norm(self.model.parameters(), self.max_norm)
        self.optimizer.step()
        self.optimizer.zero_grad()
        self.scheduler.step()
        balance = self._balance_experts()
        self.timer.lap("optimizer")

        # loss is this rank's; _run_steps averages it over the sync axis at log points
        return {"loss": loss, "grad_norm": grad_norm, **balance}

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

    def _step_metrics(self, losses, norms):
        # Reduce the whole loss vector, not one collective per optimizer step.
        # Gradient norms are already global. Transfer both vectors together.
        values = torch.stack(losses + norms)
        total = values[:len(losses)]
        if self.parallel.pp is not None:
            all_reduce(total, self.mesh, "pp", "sum")
        if self.mesh.size(self.parallel.sync_axis) > 1:
            all_reduce(total, self.mesh, self.parallel.sync_axis, "avg")
        return values.view(2, -1).tolist()

    def _loss_spike(self, loss: float, done: int) -> dict[str, float]:
        """
        flag a window whose loss is more than spike_factor x the running mean
        of the windows before it: a warning and a `train/loss_spike` metric
        (the ratio). rank 0 only; the run goes on. the mean restarts with the
        process, so nothing is flagged in the first windows after a resume.
        """
        flagged = {}
        if self.spike_factor is None:
            return flagged
        if self._loss_ref_windows >= self.spike_warmup:
            # an ema started at 0: divide out the missing weight
            reference = self._loss_ref / (1 - self.spike_ema ** self._loss_ref_windows)
            if reference > 0 and loss > self.spike_factor * reference:
                flagged["train/loss_spike"] = loss / reference
                print(
                    f"WARNING: loss spike at step {done}: window loss {loss:.4f} is "
                    f"{loss / reference:.2f}x the running mean {reference:.4f} "
                    f"(monitor.spike_factor {self.spike_factor})"
                )
        self._loss_ref = self.spike_ema * self._loss_ref + (1 - self.spike_ema) * loss
        self._loss_ref_windows += 1
        return flagged

    def _perf_metrics(self, window: int, tps: float, voted: bool) -> dict[str, float]:
        """
        the window's profile, per step: rank 0's phase times (`time/<phase>`,
        seconds; what they mean on cuda is in profiling/phases.py), every
        rank's loader wait (`data_wait/rank<r>`, seconds blocked on the
        loader; the longest single wait and whose it was), and throughput in
        model FLOPs where they can be counted. every rank calls it (it
        starts the next window's accumulators); rank 0 uses the result.

        a phase that runs after the log (the checkpoint) shows up in the
        next window's numbers.
        """
        metrics = {f"time/{phase}": seconds / window for phase, seconds in self.timer.flush().items()}
        if voted:
            for rank, seconds in enumerate(self._wait_total):
                metrics[f"data_wait/rank{rank}"] = seconds / window
            worst = max(range(self.world_size), key=self._wait_worst.__getitem__)
            metrics["data_wait/worst"] = self._wait_worst[worst]
            metrics["data_wait/worst_rank"] = worst
        else:
            # no vote carried the other ranks' (the benchmark loop)
            metrics[f"data_wait/rank{self.rank}"] = self.prefetcher.take_wait()[0] / window
        self._wait_total = [0.0] * self.world_size
        self._wait_worst = [0.0] * self.world_size
        if self.flops_per_token is not None:
            metrics["perf/tflops"] = tps * self.flops_per_token / 1e12
            if self.peak_tflops:
                metrics["perf/mfu"] = mfu(
                    tps, self.flops_per_token, self.world_size, self.peak_tflops
                )
        return metrics

    def _run_steps(self, start: int, end: int, checkpoint: bool) -> list[tuple[int, int, float]]:
        """
        step loop for train() and the --steps benchmark. metrics stay on the
        gpu until a log point so the cpu can run ahead. step time is averaged
        over the log window and excludes checkpoint saves.

        with `checkpoint`, ranks vote at stop checks (`_vote`): every log and
        save point, and in between often enough that one comes about every
        `stop_check_seconds` (or every `stop_check_every` steps, if set).

        returns the log windows as (last step, steps, seconds).
        """
        tokens_per_step = self.config["data"]["seq_len"] * self.global_batch_size
        losses, norms, pending = [], [], []
        # any other train_step metrics (moe balance)
        extra_sums: dict[str, torch.Tensor] = {}
        window = 0
        windows: list[tuple[int, int, float]] = []
        # time-aware stop checks: the first step votes, and every vote sets
        # the step of the next from rank 0's timing of the steps since
        next_vote = start + 1
        voted_at, vote_clock = start, time.perf_counter()
        self.timer.flush()
        self.timer.start()
        self.prefetcher.take_wait()
        t0 = time.perf_counter()

        for step in range(start, end):
            lr = self.scheduler.get_last_lr()[0]
            metrics = self.train_step()
            losses.append(metrics.pop("loss").detach())
            norms.append(metrics.pop("grad_norm").detach())
            pending.append((step + 1, lr, time.perf_counter()))
            for name, value in metrics.items():
                extra_sums[name] = extra_sums.get(name, 0) + value
            window += 1

            done = step + 1
            save = checkpoint and (done % self.save_steps == 0 or done == end)
            evaluate = self.eval_every and (done % self.eval_every == 0 or done == end)
            log = done % self.log_every == 0 or done == end or evaluate
            if self.stop_check_every:
                check = done % self.stop_check_every == 0
            else:
                check = bool(self.stop_check_seconds) and done >= next_vote
            # a stop turns this step into a log + save point
            stop = False
            voted = checkpoint and (save or log or check)
            if voted:
                self.timer.lap("other")
                vote = self._vote(
                    losses, norms, done - window + 1,
                    self._vote_interval(done - voted_at, time.perf_counter() - vote_clock),
                )
                self.timer.lap("stop_check")
                if vote.nonfinite:
                    self._abort_nonfinite(done, vote)
                stop = vote.stop
                next_vote = done + vote.interval
                voted_at, vote_clock = done, time.perf_counter()
            if not (save or log or stop):
                continue
            self.timer.lap("other")
            step_losses, step_norms = self._step_metrics(losses, norms)
            bad = [i for i, (a, b) in enumerate(zip(step_losses, step_norms, strict=True))
                   if not (math.isfinite(a) and math.isfinite(b))]
            if bad:
                # the reduced values are the same on every rank, so all stop
                # here together. the vote names the rank; without one (the
                # benchmark loop) only the step is known
                at = done - window + 1 + bad[0]
                self._abort_nonfinite(done, Vote(bad_norm=at), reduced=True)
            loss = sum(step_losses) / window
            gnorm = sum(step_norms) / window
            eval_metrics = {}
            if evaluate:
                self.timer.lap("logging")
                eval_start = time.perf_counter()
                for name, batches in self.eval_sets.items():
                    val_loss = self.evaluate(batches)
                    named = self.config["eval"]["sources"] or name != "default"
                    key = f"eval/{name}/loss" if named else "eval/loss"
                    eval_metrics[key] = val_loss
                    if name == "heldout" and name not in self.config["eval"]["sources"]:
                        eval_metrics["gap/heldout"] = val_loss - loss
                    if self.rank == 0:
                        print(f"eval step={done} || val_loss={val_loss:.4f} || source={name}")
                # not training time: keep it out of the window's step time
                t0 += time.perf_counter() - eval_start
                self.timer.lap("eval")
            extra = {name: total.item() / window for name, total in extra_sums.items()}
            extra.update(self._source_losses())
            elapsed = time.perf_counter() - t0
            windows.append((done, window, elapsed))
            step_time = elapsed / window
            # logged, but not printed on the step line
            quiet: dict[str, float] = {}
            if save or stop:
                self.timer.lap("logging")
                # before the save, and before the log so the save's step carries it
                drift = self._tp_resync(done)
                if drift is not None:
                    quiet["tp/replica_drift"] = drift
                self.timer.lap("checkpoint")
            quiet.update(self._perf_metrics(window, tokens_per_step / step_time, voted))
            if self.rank == 0:
                quiet.update(self._loss_spike(loss, done))
                self._log_metrics(pending, step_losses, step_norms, tokens_per_step,
                                  step_time, extra | quiet, eval_metrics)
                print(
                    f"step={done} || loss={loss:.4f} || gnorm={gnorm:.3f} "
                    f"|| lr={lr:.2e} "
                    f"|| tps={tokens_per_step / step_time:.0f}"
                    + "".join(
                        f" || {name}={value:.4f}" if name.startswith("loss/")
                        else f" || {name}={value:.3g}"
                        for name, value in extra.items()
                    )
                    + (f" || mfu={quiet['perf/mfu']:.1f}%" if "perf/mfu" in quiet else "")
                )
            losses.clear()
            norms.clear()
            pending.clear()
            extra_sums.clear()
            window = 0
            self.timer.lap("logging")
            if save or stop:
                self.checkpoint(done, resync=False)
                self.timer.lap("checkpoint")
            if stop:
                if self.rank == 0:
                    print(f"SIGTERM: checkpointed step {done}, exiting")
                break
            t0 = time.perf_counter()
            # the log, eval and save are not step time
            voted_at, vote_clock = done, t0

        if self.rank == 0:
            print(f"peak cuda mem: {self._peak_mem_gib():.2f} GiB")
        return windows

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

    def train(self, max_steps: int | None = None) -> None:
        if max_steps is not None and max_steps < 1:
            raise ValueError("max_steps must be positive")
        end = self.num_train_steps if max_steps is None else min(
            self.num_train_steps, self.start_step + max_steps
        )
        signal.signal(signal.SIGTERM, self._on_sigterm)
        failed = False
        try:
            windows = self._run_steps(self.start_step, end, checkpoint=True)
            self.checkpointer.wait()
            if self.record is not None:
                self.record.log("end", windows[-1][0] if windows else self.start_step, {})
        except NonFiniteError:
            failed = True
            raise
        finally:
            # nothing checks the flag after the loop, so SIGTERM kills again
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            try:
                # the last async save must finish before exit; also release staging buffers
                self.checkpointer.close()
            finally:
                # so a crash shows as crashed in wandb, not "running"
                if self.wandb_run is not None:
                    self.wandb_run.finish(exit_code=1 if failed else None)
