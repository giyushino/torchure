#!/usr/bin/env bash
# two-node example: run this same command on BOTH nodes (ssh, pdsh, two
# terminals). each node starts half of the mesh's ranks and they meet at
# torchrun's c10d rendezvous on the head node.
#
#   # on node0 and on node1:
#   scripts/launch_two_node.sh node0:29400 configs/my_16gpu.json [train.py args]
#
#   # or from one shell
#   for host in node0 node1; do
#       ssh "$host" "cd $PWD && RDZV_ID=run42 scripts/launch_two_node.sh node0:29400 configs/my_16gpu.json" &
#   done; wait
#
# HEAD:PORT is one of the two nodes, by a name both resolve, and a free
# port on it. set RDZV_ID to something unique per job when several jobs
# share the head node. GPUS, ALLOW_BUSY, SHUTDOWN_TIMEOUT, DEBUG, PYTHON and
# DRY_RUN mean what they mean in scripts/launch.sh, per node.
#
# what both nodes must share:
#   - the same checkout (commit) and environment
#   - checkpointing.dir on a filesystem both mount: every rank writes its
#     files and a done marker into one attempt directory, renamed to
#     `published` when the last marker lands (checkpoint/checkpointer.py).
#     not yet exercised on a shared filesystem across nodes
#     (notes/ROADMAP.md, known correctness debt)
#   - the data: the same local path, or a hub / http source
#
# layout: ranks are numbered node by node and the mesh is row-major in the
# fixed order pp, dp_replicate, dp_shard, cp, tp, ep (core/mesh.py), so the
# first of those in the config spans the nodes. {"dp_replicate": 2, "dp_shard": 8} is
# hsdp with one shard group per node; {"dp_shard": 16} shards across both.
#
# stopping: SIGTERM the torchrun on BOTH nodes. one is enough for the
# checkpoint (the ranks vote in a collective, so all of them save the same
# step and exit 0), but the agent that was not signalled then sits in
# torchrun's exit barrier for 300 s before it exits (docs/operations.md).
#
# verified on one host over cpu / gloo (two agents, one rank each: same
# losses as the standalone launch, and the SIGTERM behaviour above). not
# run on two real nodes: the multi-node numbers in the README came from a
# launcher that is not in this checkout.
set -euo pipefail

if [[ $# -lt 2 || $1 == -h || $1 == --help ]]; then
    sed -n '2,39p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    [[ $# -ge 1 ]] && exit 0 || exit 2
fi
endpoint="$1"; shift
if [[ $endpoint != *:* ]]; then
    echo "launch_two_node.sh: the first argument is HEAD:PORT, got $endpoint" >&2
    exit 2
fi
export NNODES=2 RDZV_ENDPOINT="$endpoint"
exec "$(dirname "${BASH_SOURCE[0]}")/launch.sh" "$@"
