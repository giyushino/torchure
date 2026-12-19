# Installing torchure

## Requirements

| | |
|---|---|
| Python | 3.14 (see [Python versions](#python-versions) for why not older) |
| torch | 2.13 to 2.16; the lockfile installs 2.14.1 |
| OS | Linux for training. The CPU tests need nothing but Python and torch |
| GPU | NVIDIA. The default build is CUDA 13.2 and needs driver 580 or newer; for an older driver see the `cu126` line below |
| Installer | [uv](https://docs.astral.sh/uv/) is what the repo is developed with. pip works too |

## With uv (recommended)

```bash
git clone <this repo> && cd torchure
uv sync
```

That installs the exact versions in `uv.lock`, with torch 2.14.1 built for
CUDA 13.2. To get a different torch build, pick a different dependency
group. Nothing in `pyproject.toml` needs editing:

| command | torch build | when |
|---|---|---|
| `uv sync` | 2.14.1+cu132 | NVIDIA driver 580 or newer. The build every number in `notes/` was measured on |
| `uv sync --no-default-groups --group cu126` | 2.14.1+cu126 | an older NVIDIA driver. Expect roughly 20% lower throughput on H100 than CUDA 13 (`notes/TORCHTITAN_COMPARE.md`) |
| `uv sync --no-default-groups --group cpu` | 2.14.1+cpu | no GPU: running the tests, reading the code |
| `uv sync --no-default-groups` | 2.14.1 from PyPI | whatever PyPI ships for your platform. On Linux that is a CUDA 13.0 build (it pulls `nvidia-cuda-runtime` 13.0), which as far as we know has the same driver floor as cu132, so it will not help with an old driver |

The groups conflict with each other on purpose: `uv sync --group cpu`
without `--no-default-groups` is an error, not a silent mix of two builds.
`uv run` uses the same default group as `uv sync`, so after choosing another
group run commands with `uv run --no-sync ...` or call `.venv/bin/torchure`
directly; a plain `uv run` would sync back to cu132.

Extras are added the same way as before, for example
`uv sync --extra wandb --extra vision`:

| extra | adds | for |
|---|---|---|
| `wandb` | wandb | logging to W&B, `torchure sync-wandb` |
| `vision` | pillow | image-caption sources (the VLM and the image model) |
| `sft` | jinja2 | chat templates for conversation sources |
| `export` | safetensors | `torchure export --format hf` |
| `eval` | lm-eval | `torchure eval-tasks` |
| `hf` | transformers | only the reference in `tests/hf_import.py` |

Which state each of these was tested in is under [What was tested](#what-was-tested).

## With pip, or `uv pip`

pip and `uv pip install` do not read uv's dependency groups or the lockfile.
They install torch from wherever you point them and the newest versions the
ranges in `pyproject.toml` allow:

```bash
python3.14 -m venv .venv && . .venv/bin/activate

# pick the torch build first (any of pytorch's indexes), then the package
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu132
pip install -e .
```

or with uv choosing the index from the driver it finds:

```bash
uv venv -p 3.14
uv pip install --torch-backend=auto -e .          # or cpu, cu126, cu130, cu132
```

For torch 2.14.1 PyTorch publishes `cpu`, `cu126`, `cu130` and `cu132`
builds (checked 2026-12-18). There is no `cu128` build of that version.

To get the lockfile's versions of everything except torch, which is what CI
does, export them as constraints:

```bash
uv export --frozen --no-hashes --no-emit-project --no-emit-package torch -o constraints.txt
uv pip install --torch-backend=cpu -e . -c constraints.txt
```

Without a torch version on that line the newest torch in range is
installed (2.16.0 today), not the lockfile's 2.14.1. Add `'torch==2.14.1'`
to hold it.

## The `torchure` command

Installing the package puts a `torchure` program in the environment:

```bash
torchure --help
torchure train --config configs/examples/qwen3_dense_climbmix.json
torchure eval --config <config> --step <step>
torchure chat --config <config> --step <step>
torchure export --config <config> --step <step> --out weights.pt
torchure import hf://Qwen/Qwen3-0.6B --load-only
```

| command | runs | |
|---|---|---|
| `train` | `torchure.train.train` | |
| `eval` | `torchure.inference.eval_ppl` | |
| `eval-tasks` | `torchure.inference.eval_tasks` | extra `eval` |
| `chat` | `torchure.inference.chat` | |
| `generate-diffusion` | `torchure.inference.diffusion_generate` | |
| `generate-image` | `torchure.inference.image_generate` | extra `vision` |
| `export` | `torchure.inference.export` | `--format hf` needs extra `export` |
| `import` | `torchure.models.hf_import` | |
| `tokenize` | `torchure.dataloader.tokenize_shards` | |
| `sync-wandb` | `torchure.train.sync_wandb` | extra `wandb` |
| `profile-overlap` | `torchure.profiling.overlap` | |
| `config` | `torchure.config` | reserved: prints a message until the config tool exists |

Each command passes the rest of the line to its module unchanged, so
`torchure train X` and `python -m torchure.train.train X` are the same
thing and every existing `uv run -m torchure...` command keeps working.
`torchure <command> --help` prints the module's own flags.

With more than one GPU, torchrun starts the ranks. It takes a module or a
program:

```bash
torchrun --nproc-per-node 8 -m torchure.cli train --config configs/examples/qwen3_dense_climbmix_ddp.json
torchrun --nproc-per-node 8 --no-python torchure train --config configs/examples/qwen3_dense_climbmix_ddp.json
torchrun --nproc-per-node 8 -m torchure.train.train --config configs/examples/qwen3_dense_climbmix_ddp.json   # as before
```

## What was tested

All of this is CPU only (gloo, fp32), on Linux x86-64, on 2026-12-18. No
GPU was used, so the `cu126` and PyPI builds were resolved and locked but
never run, and nothing here says anything about throughput.

"The subset" is these 15 suites from `.github/workflows/ci.yml`: config,
placement, collective, dtensor, mixture_loader, data_sources, doc_mask,
checkpointer, sharded_checkpoint, data_parallel, grad_helper, fsdp2,
tensor_parallel, missing_grads, models.

| Python | torch | numpy | other packages | result |
|---|---|---|---|---|
| 3.14 | 2.14.1+cpu | 2.4.6 | tokenizers 0.23.1, pyarrow 26.0.1 | subset: 15 / 15 pass |
| 3.14 | 2.14.1+cpu | 2.3.5 | tokenizers 0.23.1, pyarrow 24.0.0 | subset: 15 / 15 pass |
| 3.14 | 2.13.0+cpu | 2.4.6 | tokenizers 0.23.1, pyarrow 26.0.1 | subset: 15 / 15 pass |
| 3.14 | 2.15.0+cpu | 2.4.6 | tokenizers 0.23.1, pyarrow 26.0.1 | subset: 15 / 15 pass |
| 3.14 | 2.16.0+cpu | 2.5.5 | tokenizers 0.23.1, pyarrow 26.0.1 | subset: 15 / 15 pass |
| 3.14 | 2.16.0+cpu | 2.4.6 | the lockfile's versions, installed with CI's own commands | all 23 suites CI runs (its three jobs, including `tests/trainer.py`): pass |
| 3.14 | 2.12.1+cpu | 2.3.5 | tokenizers 0.23.1, pyarrow 26.0.1 | **fails**: collective, dtensor, fsdp2, tensor_parallel, sharded_checkpoint, missing_grads. `torch.distributed` has no `all_gather_single` / `reduce_scatter_single` before 2.13 |
| 3.14 | any | any | tokenizers 1.0.0 | **fails**: `Tokenizer.token_to_id` no longer exists. Hence `tokenizers<1` |
| 3.13 | 2.14.1+cpu | 2.4.6 | tokenizers 0.23.1, pyarrow 26.0.1 | 14 / 15 pass, but `import torchure.train.train` fails (see below) |
| 3.12 | 2.14.1+cpu | 2.4.6 | tokenizers 0.23.1, pyarrow 26.0.1 | 13 / 15 pass, and the same import failure |

Four suite runs out of roughly 190 failed the first time and passed when
rerun alone: two with `EADDRINUSE` (the suites pick ports from their pid
and other jobs were running on the machine), one gloo receive timeout, and
one `tensor_parallel` scenario on the 3.14 / 2.14.1 control that printed
`FAIL` with no reason while the machine's load average was about 100.

The dependency ranges in `pyproject.toml` are exactly the rows that pass:
torch 2.13 to 2.16, numpy 2.3 to 2.5, tokenizers 0.23, pyarrow 24 and 26.
`huggingface-hub` was 1.33.0 in all of them; with 2.8.0 (what pip picks
today) the loader, checkpoint and model suites pass and a tokenizer download
and a dataset revision lookup work, and nothing else was tried.
Versions between the tested ones were not run individually. The lockfile
and therefore `uv sync` stay on torch 2.14.1 and numpy 2.4.6, which is the
only combination with GPU evidence behind it.

The `torchure` command was also run for real on CPU: `torchure train` on a
two-layer model logged the same six losses as `python -m
torchure.train.train` on the same config, and `torchure export` and
`torchure eval` read the checkpoint it wrote.

## Python versions

`requires-python` is still `==3.14.*`. Every file parses on 3.10 through
3.13, and torch 2.14.1 has wheels for 3.12 and 3.13, so the floor is set by
two uses of newer standard library, not by syntax:

| what | where | needs | effect below that |
|---|---|---|---|
| `from compression import zstd` | `torchure/dataloader/replay.py:12` (module level), `torchure/dataloader/sources.py:428` (when a `.zst` file is read), `tests/data_sources.py:31` | 3.14 | the trainer imports `replay.py`, so `torchure train`, `eval` and anything else that builds a loader fail at import on 3.12 and 3.13 |
| `itertools.batched(..., strict=False)` | `torchure/dataloader/mixture.py:354` | 3.13 for `strict`, 3.12 for `batched` | resuming a rolling-shuffle loader fails on 3.12 |

What was measured: with those two things changed in a scratch copy (import
`zstd` from the `backports.zstd` package when `compression` is missing; drop
`strict=False`, which is the default), the 15-suite subset passes 15 / 15
on both Python 3.12.13 and 3.13.13, and so do the sigterm,
experimental_archs, expert_parallel, context_parallel and
pipeline_parallel suites (20 suites each). Lowering the floor to 3.12 is therefore those
two edits plus, in `pyproject.toml`, `requires-python = ">=3.12,<3.15"` and
the dependency `backports.zstd; python_version < "3.14"`. It was not done
here because the loader files belong to another change in flight.

Below 3.12 was not tried: `itertools.batched` does not exist there.
Python 3.15 was not tried either.

## Troubleshooting

- **`CUDA driver version is insufficient`, or torch sees no GPU**: the
  driver is older than 580. Reinstall with
  `uv sync --no-default-groups --group cu126`.
- **`uv sync` wants to replace my torch**: plain `uv sync` and `uv run`
  always mean the cu132 group. Repeat the group flags, or use
  `uv run --no-sync`.
- **`AttributeError: 'tokenizers.Tokenizer' object has no attribute
  'token_to_id'`**: tokenizers 1.x got installed by something that ignored
  the range. `pip install 'tokenizers<1'`.
- **`ModuleNotFoundError: No module named 'compression'`**: Python older
  than 3.14.
