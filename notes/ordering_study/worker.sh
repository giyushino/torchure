#!/bin/bash
set -eu
cd /home/allanz/torchure/checkpoints/ordering-9h
export CUDA_VISIBLE_DEVICES="$1" OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=4
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1
unset PYTHONPATH
py=/home/allanz/torchure/.venv/bin/python
exec >> "worker-$1.log" 2>&1
exec 9>"gpu-$1.lock"
flock -n 9 || exit 1
job() {
    echo "$(date -u) $*"
    for attempt in 1 2; do
        if "$py" -u "$@"; then return 0; fi
        echo "$(date -u) attempt $attempt FAILED: $*"
        sleep 15
    done
    echo "$*" >> failures.txt
}
if [[ $1 == 2 ]]; then
    job large/run_large.py 42 original
    job large/run_large.py 42 global
    job large/run_large.py 43 within
    job large/run_large.py 43 rolling
    job large/run_large.py 44 global
    job large/run_large.py 44 within
elif [[ $1 == 3 ]]; then
    job large/run_large.py 42 within
    if [[ -f small/ready ]]; then job small/study.py; fi
    job large/run_large.py 42 rolling
    job large/run_large.py 43 original
    job large/run_large.py 43 global
    job large/run_large.py 44 rolling
    job large/run_large.py 44 original
    if [[ ! -f small/complete && -f small/ready ]]; then job small/study.py; fi
fi
echo "$(date -u) worker complete"
