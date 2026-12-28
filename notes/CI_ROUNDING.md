# CI failures from amplified rounding (2026-12-28)

`tests/looped_depth.py` (jobs `test (3.12)`, `test (3.14)`) and
`tests/context_parallel.py` (job `test-composition`) failed on GitHub at
`9aa6e9e` and `54b9ca1` while passing on the dev box. GitHub's logs need a
login and were not read: this is from reproducing the failures with CPU torch
and `ATEN_CPU_CAPABILITY`, which picks the CPU kernels. That GitHub's runners
use the AVX2 ones is an assumption.

## Cause

Both tests train a tiny model with AdamW at lr 1e-2 and compare the result
with a reference. At Adam's default eps (1e-8) a near-zero gradient still gets
a step of about lr, so rounding noise in it becomes a visible weight change.

The control is DDP resumed as the same DDP layout, with only the CPU kernels
changed: its loss moved by up to 0.0084, over the test's 0.002 tolerance, with
no layout change. At eps 1e-8 the only `context_parallel` failure was
`olmo3 ddp dp=1 x cp=2 + doc mask` (trained weights off by 1.3e-3, limit about
1e-3; losses and grads matched).

## Fix

- `ADAM_EPS = 5e-4` in both tests, then in `tests/pipeline_parallel.py` (below). Tolerances, steps and lr are unchanged.
- CI installs the lockfile's torch (2.14.1). It was installing the newest
  (2.16.0). Pinning alone is not a fix: 2.14.1 with AVX2 kernels drifted by up
  to 0.0086 at eps 1e-8.
- CI test steps run even if an earlier one failed. 9 steps had been skipped
  behind these two failures.

## A third test, uncovered by the fix

With `context_parallel` passing (`ce58fff`), `tests/pipeline_parallel.py` ran
on CI again and failed at `olmo3 1f1b pp=2 m=4 x cp=2`: two trained weights off
by 1.37e-3 and 1.69e-3 (limit about 1e-3), losses and grads fine. Here it
passed on AVX2 and AVX512 kernels and failed only with
`ATEN_CPU_CAPABILITY=default` (1.72e-3, torch 2.14.1). Same fix: at 5e-4 all 47
scenarios pass on the four setups tried (2.14.1 with default, AVX2 and AVX512;
2.16.0 with AVX2), and the trained-weight check still catches the deliberate
bugs below in each scenario tried that they apply to. A check for this kind of
failure should therefore include the `default` kernels, not only AVX2.

## A different one: `tests/models.py`

On `ce58fff` it also failed in `test (3.14)` and passed in `test (3.12)`, same
torch, at the logit softcap grad check in `test_inkling_moe_and_softcap`
(`blocks.0.attn.o_proj.weight`, the same weight as in the run here). No optimizer is involved: two fp32 backward
passes were compared at rtol 1e-3, atol 1e-6, about the size of their rounding.
With the test's own seed the error was 0.54x to 1.23x the limit over four CPU
kernel settings here, and it was the only assert in the file above 0.2x over 12
seeds. The test passed 60 of 60 plain runs here, as the failing setting needs
AVX512 kernels with 2 threads.

The model now runs in fp64 for that check (the losses compute in fp32 either
way), with the limits unchanged: 0.15x to 0.2x over the same settings. A
softcap wrong by 0.1% is off by 585x the limit.

## Choosing eps (`looped_depth`, tolerance 0.002)

Worst loss difference over the layouts. "drift" is correct code, over four
torch / kernel combinations. The other columns are deliberate bugs,
injected in the resumed run only (torch 2.14.1, AVX512): one param's grad
doubled, zeroed or left unreduced (ddp only), and `TP.sync` skipped.

| eps | drift | doubled | zeroed | unreduced | no tp sync |
|---|---|---|---|---|---|
| 1e-8 | 0.0095 | 0.0647 | 0.0792 | 0.0788 | 0.1454 |
| 1e-4 | 0.0051 | 0.0332 | 0.0598 | 0.1138 | 0.1293 |
| 2e-4 | 0.0001 | 0.0127 | 0.0292 | 0.0100 | 0.0159 |
| 3e-4 | 0.0000 | 0.0105 | 0.0248 | 0.0134 | 0.0133 |
| **5e-4** | 0.0000 | 0.0193 | 0.0504 | 0.0079 | 0.0225 |
| 1e-3 | 0.0000 | 0.0113 | 0.0150 | 0.0031 | 0.0230 |
| 1e-2 | 0.0000 | 0.0005 | 0.0005 | 0.0001 | 0.0126 |

The cost: a larger eps shrinks what a small bug does to the loss, so at 5e-4 a
bug on one param is not caught by every layout (zeroed: 0.0504 under fsdp,
0.0015 under pp x ddp, which is below the tolerance). Each of the four was
caught by at least one layout.

In `context_parallel` at 5e-4 the trained-weight check caught all four bugs in
every scenario tried that they apply to (4 scenarios), as did the gradient
check that runs before it.

`tests/trainer.py` has the same lr, tolerance and default eps. It passes on CI
and was left alone; if it starts failing by a few 1e-3, start here.
