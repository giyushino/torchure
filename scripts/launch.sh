#!/usr/bin/env bash
# single-node launcher: one rank per gpu, the rank count read from the
# config's mesh.
#
#   scripts/launch.sh configs/experiments/qwen3_dense_climbmix_ddp_h100.json
#   GPUS=2,3 scripts/launch.sh my_2gpu.json --stop-after 2000
#   scripts/launch.sh my.json --steps 60 --warmup-steps 20     # benchmark mode
#   GPUS= scripts/launch.sh tiny_cpu.json                      # cpu / gloo
#   DRY_RUN=1 scripts/launch.sh my.json                        # print, launch nothing
#   NNODES=2 RDZV_ENDPOINT=node0:29400 scripts/launch.sh my.json   # on each node,
#                                                 see scripts/launch_two_node.sh
#
# everything after the config goes to torchure.train.train unchanged
# (--stop-after, --steps, --warmup-steps, --flex-cp, --backend).
#
# environment:
#   GPUS          nvidia-smi indices to use, e.g. 2,3. unset: CUDA_VISIBLE_DEVICES
#                 as it is, else gpus 0..N-1. empty: no gpus (cpu, gloo, fp32)
#   ALLOW_BUSY=1  launch even if a gpu already has memory in use
#   SHUTDOWN_TIMEOUT  seconds torchrun waits after forwarding a signal before it
#                 SIGKILLs the ranks (default 300; torchrun's own default is 30)
#   DEBUG=1       nccl / process-group tracing for a hang (docs/operations.md)
#   NNODES        nodes in the job (default 1). > 1 needs RDZV_ENDPOINT=host:port,
#                 the same on every node (the host is one of the nodes), and
#                 optionally RDZV_ID, a name unique to this job
#   PYTHON        interpreter (default: .venv/bin/python, else python3)
#   DRY_RUN=1     print the command and environment, launch nothing
#
# the rank count is the product of the mesh sizes (config.validate refuses
# anything else), so a config never needs a matching --nproc-per-node.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -lt 1 || $1 == -h || $1 == --help ]]; then
    sed -n '2,30p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    [[ $# -ge 1 ]] && exit 0 || exit 2
fi
config="$1"; shift
[[ -f $config ]] || { echo "launch.sh: no such config: $config" >&2; exit 2; }

python="${PYTHON:-}"
if [[ -z $python ]]; then
    if [[ -x $root/.venv/bin/python ]]; then python="$root/.venv/bin/python"; else python=python3; fi
fi
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"

# load_config resolves `base` chains and rejects unknown keys before any
# rank starts. hidden from cuda: this helper must not open a gpu context
read -r ranks uses_a2a <<<"$(CUDA_VISIBLE_DEVICES='' "$python" - "$config" <<'PY'
import math
import sys

from torchure.config import load_config

cfg = load_config(sys.argv[1])
mesh = cfg["mesh"]
a2a = int(
    mesh.get("ep", 1) > 2
    or (
        cfg["parallelism"] == "fsdp"
        and cfg["optimizer"]["name"] == "muon"
        and mesh.get("dp_shard", 1) > 2
    )
)
print(math.prod(mesh.values()), a2a)
PY
)"

nodes="${NNODES:-1}"
if (( ranks % nodes != 0 )); then
    echo "launch.sh: the mesh needs $ranks ranks, which $nodes nodes cannot share equally" >&2
    exit 2
fi
world=$ranks
ranks=$((world / nodes))   # from here on: ranks on this node
if (( nodes > 1 )) && [[ -z ${RDZV_ENDPOINT:-} ]]; then
    echo "launch.sh: NNODES=$nodes needs RDZV_ENDPOINT=host:port (the same on every node)" >&2
    exit 2
fi

if [[ -n ${GPUS+set} ]]; then
    export CUDA_VISIBLE_DEVICES="$GPUS"
fi
if [[ -n ${CUDA_VISIBLE_DEVICES+set} && -z $CUDA_VISIBLE_DEVICES ]]; then
    device=cpu
else
    device=cuda
    if [[ -n ${CUDA_VISIBLE_DEVICES:-} ]]; then
        gpus="$CUDA_VISIBLE_DEVICES"
    else
        gpus="$(seq -s, 0 $((ranks - 1)))"
    fi
    visible="$(tr ',' '\n' <<<"$gpus" | grep -c .)"
    if (( visible < ranks )); then
        echo "launch.sh: the mesh needs $ranks ranks but only $visible gpus are selected ($gpus)" >&2
        exit 2
    fi
    # the first $ranks of them are the ones torchrun's LOCAL_RANK picks
    used="$(tr ',' '\n' <<<"$gpus" | head -n "$ranks" | paste -sd, -)"
    if [[ ${ALLOW_BUSY:-0} != 1 ]]; then
        "$python" "$root/scripts/gpu_check.py" "$used" --check-only || {
            echo "launch.sh: not launching on a gpu that is in use (ALLOW_BUSY=1 overrides)" >&2
            exit 2
        }
    fi
fi

# one OpenMP thread per rank: the ranks share the cores, and the measured
# runs in notes/H100_TRAINING_LOG.md were made this way
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
# p2p at any topology distance helps ring all_reduce/all_gather on PCIe boxes
# (notes/DDP.md), but collapses >2-rank all_to_all by 10x on hybrid NVLink+PCIe
# hosts; leave NCCL's default policy for EP>2 / sharded Muon unless overridden
if [[ -z ${NCCL_P2P_LEVEL+set} && $uses_a2a == 0 ]]; then
    export NCCL_P2P_LEVEL=SYS
fi
# a SIGTERM stop waits for the next stop check and then for the save;
# torchrun's 30 s default can SIGKILL the ranks mid-save
# (notes/ROADMAP.md, known correctness debt)
export TORCH_ELASTIC_SHUTDOWN_TIMEOUT="${SHUTDOWN_TIMEOUT:-300}"
if [[ ${DEBUG:-0} == 1 ]]; then
    # what found the A40 topology problem (notes/DDP.md)
    export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
    # torch's nccl flight recorder: the last collectives of every rank,
    # dumped when the process-group watchdog times out (notes/ROADMAP.md T3)
    export TORCH_NCCL_TRACE_BUFFER_SIZE="${TORCH_NCCL_TRACE_BUFFER_SIZE:-2000}"
    export TORCH_NCCL_DUMP_ON_TIMEOUT="${TORCH_NCCL_DUMP_ON_TIMEOUT:-1}"
    export TORCH_NCCL_DEBUG_INFO_TEMP_FILE="${TORCH_NCCL_DEBUG_INFO_TEMP_FILE:-/tmp/torchure_nccl_trace_rank_}"
fi

if (( nodes == 1 )); then
    rendezvous=(--standalone)
else
    # c10d: the agent on the endpoint's host serves the store, the others
    # join it. ranks are numbered node by node, so the first mesh axis is
    # the one that spans nodes
    rendezvous=(--nnodes "$nodes" --rdzv-backend c10d --rdzv-endpoint "$RDZV_ENDPOINT"
                --rdzv-id "${RDZV_ID:-torchure}")
fi
cmd=("$python" -m torch.distributed.run "${rendezvous[@]}" --nproc-per-node "$ranks"
     -m torchure.train.train --config "$config" "$@")
echo "launch.sh: $ranks rank(s) on $device${used:+ (gpus $used)}, $world in the job"
for name in CUDA_VISIBLE_DEVICES OMP_NUM_THREADS NCCL_P2P_LEVEL TORCH_ELASTIC_SHUTDOWN_TIMEOUT \
            NCCL_DEBUG TORCH_NCCL_TRACE_BUFFER_SIZE TORCH_NCCL_DUMP_ON_TIMEOUT TORCH_NCCL_DEBUG_INFO_TEMP_FILE; do
    [[ -n ${!name+set} ]] && echo "  $name=${!name}"
done
printf '  '; printf '%q ' "${cmd[@]}"; echo
[[ ${DRY_RUN:-0} == 1 ]] && exit 0
# exec: a SIGTERM sent to this script's pid reaches torchrun itself
cd "$root"
exec "${cmd[@]}"
