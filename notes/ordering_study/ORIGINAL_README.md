# DCLM ordering study

Started 2026-12-18 08:42 UTC. The nine-hour target is 17:42 UTC.
This is a local, git-ignored experiment; no remote logging. The two GPU
workers and CPU analysis/report run independently in detached tmux sessions.
See RESULTS.md (regenerated every minute for up to ten hours), worker-2.log,
worker-3.log, measure.log, and report.log. Python log timestamps are local
time (UTC-8); shell job headers use UTC. An experiment is complete only
when its result file appears. A running large job logs every 100 steps and
publishes events.json at the end of each 763-step pass-equivalent.

## 297M

Frozen transfer code 81c36d3. Seeds 42/43/44, 50M target tokens per pass,
8 passes, 6,104 optimizer updates, 16 x 4,096 positions, microbatch 8,
original cosine AdamW recipe. Each row carries its original labels, including
the mask on the short last row of each pass. Normalization is by valid targets.
`original` retains the original packed order. `within` permutes rows separately
in each pass, `global` permutes all 97,664 rows, `rolling` replaces random slots
in a 1,526-row buffer across all passes, then drains without replacement.
Within each seed the same eight document permutations are used for every arm.
`events.json` includes online loss, pre-clip norm, LR, valid token count, periodic
fixed train/dev losses (32K positions each) and full dev every 763 steps.
The best checkpoint is selected only on full dev. Full test is scored at the
end and at that checkpoint. The scale comparison also changes sequence length,
token budget, schedule and batch size versus 13M; it is not a size-only ablation.

## 13M

Frozen Torchure 66220d7 and saved packed rows from `loss-smoke-66220d7/replicas`.
Seeds 67/68/69. The reference `original` is document order. `epoch` is the
previous within-pass row shuffle. A/B freeze consecutive rows into batches,
C/D freeze the `epoch` rows into batches. A/C use the same batch-index
permutation within passes; B/D use the same batch-index permutation globally.
This holds membership fixed for A vs B and C vs D, not all temporal effects.
The two references also run with clipping 0.5, 2.0, and None. The 1.0 controls
are rerun in the same harness. JSON trace columns: loss and pre-clip norm;
fixed columns: train and validation every 16 steps. The final held-out set is
262K positions and includes the 16K periodic validation subset.

Exposure uses the seed-67 original trajectory at 256, 512, 896. Each cut has
32 paired batches of 16 targets, repeated across cuts. A and B are adjacent
nonoverlapping 512-token passages of long web documents. Exclude repeated
64-token document prefixes and prefixes present in the cached training pool.
Compare one update on B, A, or another batch's A, then evaluate on B after
0/1/2/4/8/16/32/64/128 shared intervening updates. Control text is random
different-document, not guaranteed topically unrelated. Reuse of the same
targets across cuts and shared optimizer histories limit independence.
The exposure branch at 896 extends one update past the reference horizon;
the reference LR is constant after warmup. No branch is used as a reference
training checkpoint. Each output stores per-target scores and pre-update loss.

## Diagnostics and restart

`measure.py` computes exact within-row 5-gram overlap over the preceding 64
or half-pass (64 small, 382 large) updates, excluding same-step occurrences.
Large measurements use valid target rows; small ones use the original 512-token
input rows. Document counts and shares use the same positions. The .npy next
to each CSV stores the flat permutation used to measure it. Report generation
cross-checks these arrays against the saved training orders.

If interrupted, first verify GPU availability and tmux session state. From
this directory, run `bash worker.sh 2` or `bash worker.sh 3` in a persistent
shell on the same machine. A per-GPU lock prevents duplicate workers. Finished
runs are skipped; large jobs restore their last completed epoch and small jobs
restart the interrupted condition or trial. Workers retry once then log failures
to failures.txt. CPU diagnostics can be restarted with the Torchure venv Python
and `CUDA_VISIBLE_DEVICES=''` using `measure.py`. Rebuild grams.so if needed
with `g++ -O3 -std=c++17 -fPIC -shared grams.cpp -o grams.so`. For a one-off
report after the monitor exits, run `python -c 'import report; report.report()'`.
