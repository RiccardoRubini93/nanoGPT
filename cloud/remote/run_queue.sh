#!/usr/bin/env bash
# runs ON THE VM (launched in the background by cloud/train_vm.sh queue):
# trains several configs one after another, each in its own out_dir.
# usage: bash cloud/remote/run_queue.sh config/a.py:out-a config/b.py:out-b ...
# progress: queue.log (one line per start/end) and <out_dir>/train.log for each run
cd "$HOME/LLM-lab" || exit 1

for item in "$@"; do
    cfg=${item%%:*}
    out=${item##*:}
    mkdir -p "$out"
    echo "$(date '+%F %T') start $cfg -> $out" >> queue.log
    .venv/bin/python -u train.py "$cfg" --out_dir="$out" >> "$out/train.log" 2>&1
    code=$?
    echo "exit=$code" >> "$out/train.log"
    echo "$(date '+%F %T') end   $cfg exit=$code" >> queue.log
done
echo "$(date '+%F %T') queue finished" >> queue.log
