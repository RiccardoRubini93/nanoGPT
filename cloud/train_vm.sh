#!/usr/bin/env bash
# step 3: training on the VM.
#   cloud/train_vm.sh test    200 iters + resume to 300 in out-test (a few minutes, in the foreground)
#   cloud/train_vm.sh full    full 24000-iter run in the background, survives the end of the ssh session
#   cloud/train_vm.sh status  last lines of the log, GPU usage and whether the run is still going
set -euo pipefail
cd "$(dirname "$0")/.."
source cloud/config.sh

PY=".venv/bin/python -u"   # -u: unbuffered output, so the log file is always up to date
CFG="config/train_tinystories_gpu.py"
LOG="out-tinystories/train.log"
PID="out-tinystories/train.pid"   # pid of the background run, to know if it is still going
RUNNING="[ -f $PID ] && kill -0 \$(cat $PID) 2>/dev/null"

case "${1:-}" in
test)
    # eval_interval=100 so that a checkpoint exists at 100 and 200, then resume from it
    vm_ssh "cd $REMOTE_DIR && \
        $PY train.py $CFG --out_dir=out-test --max_iters=200 --eval_interval=100 --eval_iters=20 && \
        echo '== ripresa da checkpoint' && \
        $PY train.py $CFG --out_dir=out-test --init_from=resume --max_iters=300 --eval_interval=100 --eval_iters=20"
    ;;
full)
    # nohup + all streams redirected: the run keeps going after ssh disconnects; the log is appended
    vm_ssh "cd $REMOTE_DIR || exit 1
        mkdir -p out-tinystories
        if $RUNNING; then echo 'training già in corso'; exit 1; fi
        nohup $PY train.py $CFG >> $LOG 2>&1 < /dev/null &
        echo \$! > $PID
        sleep 10
        tail -n 5 $LOG"
    echo
    echo "Training avviato. Controlla con: cloud/train_vm.sh status"
    ;;
status)
    vm_ssh "cd $REMOTE_DIR || exit 1
        tail -n 15 $LOG; echo
        nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv
        if $RUNNING; then echo 'stato: IN CORSO'; else echo 'stato: TERMINATO'; fi"
    ;;
*)
    echo "uso: cloud/train_vm.sh test|full|status"
    exit 1
    ;;
esac
