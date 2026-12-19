#!/bin/bash
# slurm template for a preemptible / time-limited single-node run.
#
#   CONFIG=configs/my_run.json sbatch scripts/slurm_train.sbatch
#   CONFIG=configs/my_run.json sbatch --gres=gpu:8 --time=12:00:00 scripts/slurm_train.sbatch
#   TRAIN_ARGS="--stop-after 20000" CONFIG=... sbatch scripts/slurm_train.sbatch
#
# the config must say `"checkpointing": {"resume": "auto"}`: the requeued
# job then continues from the checkpoint the signal produced (a first
# launch with no checkpoint starts fresh).
#
# written against torchrun's and the trainer's signal handling and tested by
# running this file with bash and sending it SIGTERM (cpu, 2 ranks). it has
# NOT been submitted to a slurm cluster: check the #SBATCH lines against
# yours.
#
#SBATCH --job-name=torchure
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%j.out
#SBATCH --open-mode=append
#SBATCH --requeue
#
# the lead time. slurm sends SIGTERM to this batch shell (B:) this many
# seconds before the time limit; a preemption sends it with the partition's
# GraceTime instead, which you do not control. what has to fit inside:
#
#     stop_check_every x seconds per step   until every rank sees the request
#   + one checkpoint save                   on all ranks, to the shared disk
#   + margin
#
# the trainer only looks for the signal every `checkpointing.stop_check_every`
# steps (default: log_every), so at 2 s/step and log_every 100 the first
# term alone is 200 s: lower stop_check_every rather than raising this.
# when the limit itself arrives slurm signals every process again, and a
# second SIGTERM more than 5 s after the first makes the trainer exit at
# once, mid-save or not: the lead time must cover the whole save.
#SBATCH --signal=B:TERM@600

set -uo pipefail
: "${CONFIG:?set CONFIG to the train config json}"
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

# the scheduler chose the gpus (CUDA_VISIBLE_DEVICES); don't second-guess it
export ALLOW_BUSY="${ALLOW_BUSY:-1}"
# torchrun forwards the SIGTERM to the ranks and SIGKILLs whatever is left
# after this many seconds. keep it under the lead time above, and over the
# worst-case stop + save, or it cuts the checkpoint short
export SHUTDOWN_TIMEOUT="${SHUTDOWN_TIMEOUT:-480}"

# in the background + wait: bash runs a trap only between foreground
# commands, so a foreground torchrun would never see the signal
# shellcheck disable=SC2086
scripts/launch.sh "$CONFIG" ${TRAIN_ARGS:-} &
pid=$!
signalled=0
forward() {
    signalled=1
    echo "slurm_train: SIGTERM at $(date +%T), forwarding to torchrun ($pid)"
    kill -TERM "$pid" 2>/dev/null
}
trap forward TERM
wait "$pid"; code=$?
# wait returns early when the trap fires: wait again for the real exit
while kill -0 "$pid" 2>/dev/null; do wait "$pid"; code=$?; done
trap - TERM

if (( signalled )); then
    # torchrun exits non-zero after a signal even when every rank
    # checkpointed and exited cleanly; the trainer's own line is the proof
    echo "slurm_train: torchrun exited $code after SIGTERM; look for 'SIGTERM: checkpointed step N' above"
    # a preempted job is requeued by slurm itself (--requeue). a job that hit
    # its time limit is not: REQUEUE=1 resubmits it from here
    if [[ ${REQUEUE:-0} == 1 && -n ${SLURM_JOB_ID:-} ]]; then
        scontrol requeue "$SLURM_JOB_ID"
    fi
fi
exit "$code"

# two nodes: --nodes=2 --ntasks-per-node=1, and replace the launch line with
#
#   head="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)"
#   srun --ntasks-per-node=1 env RDZV_ID="$SLURM_JOB_ID" \
#       scripts/launch_two_node.sh "$head:29400" "$CONFIG" ${TRAIN_ARGS:-} &
#
# srun passes the SIGTERM on to its tasks. untested here.
