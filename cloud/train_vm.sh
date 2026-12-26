#!/usr/bin/env bash
# step 3: training on the VM.
#   cloud/train_vm.sh test   [config] [out_dir]   200 iters + resume to 300 in <out_dir>-test (minutes, foreground)
#   cloud/train_vm.sh full   [config] [out_dir]   one full run in the background
#   cloud/train_vm.sh queue [config:out_dir ...]  several runs one after another, in the background
#                                                 (no list: the architecture comparison A, B, C)
#   cloud/train_vm.sh status                      last lines of every run, GPU usage, whether something is running
# defaults: config/train_tinystories_gpu.py and out-tinystories
set -euo pipefail
cd "$(dirname "$0")/.."
source cloud/config.sh

PY=".venv/bin/python -u"   # -u: unbuffered output, so the log file is always up to date
CFG="${2:-config/train_tinystories_gpu.py}"
OUT="${3:-out-tinystories}"
# the three runs of the architecture comparison (config:out_dir), in order
QUEUE="config/arch_a_baseline.py:out-arch-a config/arch_b_wide.py:out-arch-b config/arch_c_wide_ctx512.py:out-arch-c"
# a pid file tells whether a background run is still going
RUNNING='for p in run.pid queue.pid; do [ -f $p ] && kill -0 $(cat $p) 2>/dev/null && exit 0; done; exit 1'

case "${1:-}" in
test)
    # eval_interval=100 so that a checkpoint exists at 100 and 200, then resume from it
    vm_ssh "cd $REMOTE_DIR && \
        $PY train.py $CFG --out_dir=$OUT-test --max_iters=200 --eval_interval=100 --eval_iters=20 && \
        echo '== ripresa da checkpoint' && \
        $PY train.py $CFG --out_dir=$OUT-test --init_from=resume --max_iters=300 --eval_interval=100 --eval_iters=20"
    ;;
full)
    # nohup + all streams redirected: the run keeps going after ssh disconnects; the log is appended
    vm_ssh "cd $REMOTE_DIR || exit 1
        if bash -c '$RUNNING'; then echo 'un training è già in corso'; exit 1; fi
        mkdir -p $OUT
        nohup $PY train.py $CFG --out_dir=$OUT >> $OUT/train.log 2>&1 < /dev/null &
        echo \$! > run.pid
        sleep 10
        tail -n 5 $OUT/train.log"
    echo
    echo "Training avviato ($CFG -> $OUT). Controlla con: cloud/train_vm.sh status"
    ;;
queue)
    ITEMS="${*:2}"
    ITEMS="${ITEMS:-$QUEUE}"
    vm_ssh "cd $REMOTE_DIR || exit 1
        if bash -c '$RUNNING'; then echo 'un training è già in corso'; exit 1; fi
        nohup bash cloud/remote/run_queue.sh $ITEMS > /dev/null 2>&1 < /dev/null &
        echo \$! > queue.pid
        sleep 10
        cat queue.log"
    echo
    echo "Coda avviata: $ITEMS. Controlla con: cloud/train_vm.sh status"
    ;;
status)
    vm_ssh "cd $REMOTE_DIR || exit 1
        [ -f queue.log ] && { echo '== coda'; cat queue.log; echo; }
        for log in out-*/train.log; do
            [ -f \$log ] || continue
            echo \"== \$(dirname \$log)\"
            grep -E '^step ' \$log | tail -n 2
            tail -n 1 \$log
        done
        echo
        nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv
        if bash -c '$RUNNING'; then echo 'stato: IN CORSO'; else echo 'stato: NESSUN TRAINING IN CORSO'; fi"
    ;;
*)
    echo "uso: cloud/train_vm.sh test|full [config] [out_dir]  |  queue [config:out_dir ...]  |  status"
    exit 1
    ;;
esac
