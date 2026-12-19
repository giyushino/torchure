# torchure documentation

The manual. Everything here describes the code as it is; for the dated
record of how it got there and what was measured when, see
[`notes/`](../notes/README.md).

## Start here

| page | what it covers |
|---|---|
| [../README.md](../README.md) | what torchure is, quick start, headline numbers |
| [install.md](install.md) | Python, uv, CUDA build and driver requirements, optional extras |
| [compatibility.md](compatibility.md) | supported torch / CUDA / driver / hardware combinations |
| [gpu-status.md](gpu-status.md) | **what has actually run on GPUs**, what is CPU-tested only, known open issues, compositions the validator refuses |

## Using it

| page | what it covers |
|---|---|
| [config.md](config.md) | every config key, inheritance, validation |
| [data.md](data.md) | sources, mixes, token shards, replay, shuffling |
| [operations.md](operations.md) | launching, resuming, preemption, debugging hangs |
| [run-records.md](run-records.md) | per-launch manifests and JSONL metrics, wandb sync, `--stop-after`, held-out evaluation |
| [sft.md](sft.md) | `init_from`, conversation fine-tuning, chat templates, HF export, lm-eval |
| [inference.md](inference.md) | export, perplexity, chat, KV cache, samplers |
| [models.md](models.md) | the models in the registry and their options |

## Understanding and extending it

| page | what it covers |
|---|---|
| [architecture.md](architecture.md) | mesh and rank layout, collectives, how each engine hooks into the model, the fixed application order, checkpoints and resharding, the loader, objectives |
| [adding-a-model.md](adding-a-model.md) | the model contract, worked through Qwen3 and Llama 3 |
| [adding-a-parallelism.md](adding-a-parallelism.md) | the engine interface and every place a new engine must be wired in |
| [testing.md](testing.md) | the test scripts, what each covers, how CI runs them |

## Project

| page | what it covers |
|---|---|
| [../CHANGELOG.md](../CHANGELOG.md) | release-level changes |
| [../AGENTS.md](../AGENTS.md) | working conventions for automated and human contributors |
| [../notes/ROADMAP_2027.md](../notes/ROADMAP_2027.md) | the current roadmap |
| [../notes/README.md](../notes/README.md) | index of the lab notebook |
| [../notes/ORDERING_STUDY.md](../notes/ORDERING_STUDY.md) | the row-ordering study and what it implies for loader defaults |
