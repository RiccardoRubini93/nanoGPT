#!/usr/bin/env bash
# step 4: copy checkpoint and log from the VM to the Mac, in out-tinystories-gcp/
# (a separate folder, so nothing trained locally on the Mac gets overwritten).
# usage: cloud/fetch_results.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source cloud/config.sh

mkdir -p "$LOCAL_RESULTS"
gcloud compute scp "$VM:$REMOTE_DIR/out-tinystories/ckpt.pt" "$VM:$REMOTE_DIR/out-tinystories/train.log" \
    "$LOCAL_RESULTS/" "${GC[@]}" --quiet
ls -la "$LOCAL_RESULTS"

echo
echo "Prova sul Mac: .venv/bin/python sample.py --out_dir=$LOCAL_RESULTS --num_samples=2 --max_new_tokens=200 --start='Once upon a time'"
echo "Poi cancella la VM: cloud/delete_vm.sh"
