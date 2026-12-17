I'd like you to audit the torchure repo at /home/allanz/torchure, find the things that are wrong or suboptimal in it, and fix them. I won't be available while you work, so this runs start to finish without input from me. Where you'd normally ask me a question, make the call yourself and write down what you decided and why.

## What the repo is

torchure is a from-scratch PyTorch training stack for transformer LLMs (about 12.7k lines under torchure/). It implements its own device mesh, collectives, and six kinds of parallelism (DDP, FSDP2, tensor, context, expert, pipeline), plus streaming dataloaders, sharded async checkpoints, several model architectures, and inference tools. It has two purposes: to be readable enough that someone can learn how distributed training works from it, and to train 0.6B-7B models fast (it currently beats torchtitan on throughput). Both matter when you judge a change: a fix that buys speed by making the code much harder to follow is a bad trade, and so is a "cleanup" that costs throughput.

Read README.md first, then notes/DEEP_DIVE.md, notes/CHANGES.md and notes/DEV_LOG.md. The notes record a lot of past optimization work and deliberate design decisions, with measurements. Check them before you conclude something is a mistake: a thing that looks odd may have been tried the other way and measured to be slower.

## What I'm looking for

Two kinds of problems, anywhere in the codebase:

1. Performance: wasted work in the training hot path (per-step allocations, redundant syncs or host-device transfers, recomputation of things that don't change, missed fusion or compile opportunities, communication that could overlap with compute), dataloader and prefetch throughput, checkpoint save/load time, startup time, memory use.
2. Code quality: actual bugs, latent bugs (edge cases that are wrong but untested), duplicated logic that has drifted or will drift, dead code, misleading names or comments, error handling that hides failures, config validation gaps, tests that don't test what they claim, and docs that no longer match the code.

Prioritize by real impact. One correctness bug in the gradient sync or the checkpoint resharding is worth more than twenty style fixes, and I'd rather have ten well-verified, meaningful fixes than a hundred cosmetic ones. Skip pure style churn (renames for taste, reformatting, reordering imports); pyproject.toml says explicitly not to add formatting churn retroactively.

Look at the whole codebase before you start fixing, so you can order the work by importance instead of fixing things in the order you happen to find them.

## How to verify

Every fix needs evidence that it works and that it broke nothing.

- Tests are standalone scripts in tests/, run with `uv run tests/<name>.py`. .github/workflows/ci.yml has the full list with the right arguments (for example `--world-size 4`). Most run on CPU with gloo; prefix them with `CUDA_VISIBLE_DEVICES=` so their workers stay off the GPUs. tests/trainer.py takes about 15 minutes, context and pipeline parallel about 4, so run the tests relevant to a change as you go and the full list at the end.
- tests/fused_linear_ce.py needs CUDA and isn't in CI. Run it on this machine if you touch the loss.
- Lint with `uvx ruff@0.14.0 check .`.
- If you add a test file, name it in ci.yml (run it or list it as excluded); the lint job fails otherwise.
- When you fix a bug, write a test that fails before the fix and passes after it, where that's practical.

For performance changes, a claim counts only if you measured it. This machine has 4 H100 NVLs. Check `nvidia-smi` first, and if other jobs are using the GPUs, don't disturb them: use only idle GPUs, or wait. The standard benchmark is `uv run -m torchure.train.train --config <config> --steps N`, which skips checkpointing and prints throughput and peak memory. Under torchrun it runs multi-GPU (see the README). Measure before and after on the same GPUs with the same config, ignore warmup steps, and repeat runs enough to know the run-to-run noise. If the difference is inside the noise, say so and revert the change unless it's worth keeping for other reasons. Also confirm the loss trajectory is unchanged, since a speedup that changes numerics is a different kind of change and needs to be called out as one. tests/bench_dataloader.py, tests/bench_eval_input.py and tests/bench_compare.py exist for the dataloader and eval paths.

If you believe something is a perf problem but can't measure it here (for example it only shows up multi-node), record it as a finding and leave the code alone.

## Constraints

- Work on a new git branch off the current HEAD. Make one commit per fix, with a message that says why, so I can review or revert each one separately. Don't push, and don't touch main.
- There are untracked config files in configs/ that are my in-progress work. Leave them as they are and don't commit them.
- Don't delete or modify anything in checkpoints/, wandb/, data/ or traces/. If a test or benchmark needs to write checkpoints, point it at a temporary directory.
- Keep existing checkpoints loadable and existing configs valid. If a fix would need a change to the checkpoint format, the config schema, or the default behavior of training, record it as a proposal for me; don't implement it.
- Don't add runtime dependencies. The small dependency list is a feature of the project.
- Match the existing code style, including the comment style (lowercase, explaining why something is the way it is).
- If you can't tell whether something is a bug or intended, and the notes don't settle it, take the conservative path: leave the behavior, and write up the question for me.

## The log

Keep a detailed record in notes/AUDIT.md. I'll read it afterwards without having watched any of the work, and I want to be able to understand each problem and judge each fix from the file alone. Update it as you go, after each fix, so that it's complete up to the last finished item even if the session is cut off.

For each issue, write:

- Where it is (file, function, line range) and what category it falls in.
- What the problem is, explained concretely enough that someone who hasn't read that code recently can follow it. Include the relevant snippet of the old code.
- How you found it and what evidence shows it's real: a failing test, a profile, a measurement, a reasoned trace through the code.
- Why it matters: what goes wrong or how much it costs.
- What you changed and why you chose that fix, including alternatives you considered and rejected.
- How you verified it: the exact commands you ran and their results, with before and after numbers for anything performance related, including the noise level.
- The commit hash.

Be exact about how well each thing is established. "Measured 3% faster over five runs each" and "should be faster, couldn't measure" are different statements, and the file should make clear which one applies.

Besides the fixed issues, the file should have:

- A summary at the top: a table of every issue with its severity, status and one-line description, ordered by importance.
- A section for things you found but did not fix, with the reason (too risky, needs my decision, can't be verified here, not worth the complexity).
- A section for decisions you made where you'd otherwise have asked me.
- A section for things you investigated that turned out to be fine, so I know what was covered and nobody re-audits it.

## When you're done

Run the full CI test list and ruff one last time on the final branch state. Then give me a short final message: the branch name, how many issues were fixed, the three or four most important ones, anything that failed or was left unverified, and what needs my decision. The detail belongs in notes/AUDIT.md.
