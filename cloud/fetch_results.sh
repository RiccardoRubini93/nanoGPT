#!/usr/bin/env bash
# step 4: copy checkpoints and logs from the VM to the Mac.
# every remote <out_dir> goes to <out_dir>-gcp on the Mac (so nothing trained locally gets overwritten)
# usage: cloud/fetch_results.sh                                   out-tinystories -> out-tinystories-gcp
#        cloud/fetch_results.sh out-arch-a out-arch-b out-arch-c  the architecture comparison
set -euo pipefail
cd "$(dirname "$0")/.."
source cloud/config.sh

DIRS=("$@")
[[ ${#DIRS[@]} -eq 0 ]] && DIRS=(out-tinystories)

for d in "${DIRS[@]}"; do
    mkdir -p "$d-gcp"
    echo "== $d -> $d-gcp"
    gcloud compute scp "$VM:$REMOTE_DIR/$d/ckpt.pt" "$VM:$REMOTE_DIR/$d/train.log" "$d-gcp/" "${GC[@]}" "${SSH_OPTS[@]}" --quiet
    ls -la "$d-gcp"
done

echo
echo "Prova sul Mac: .venv/bin/python sample.py --out_dir=${DIRS[0]}-gcp --num_samples=2 --max_new_tokens=200 --start='Once upon a time'"
echo "Poi cancella la VM: cloud/delete_vm.sh"
