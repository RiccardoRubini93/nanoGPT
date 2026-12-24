#!/usr/bin/env bash
# step 5: delete the VM together with its disk, so nothing is billed anymore.
# everything still on the VM is lost: run cloud/fetch_results.sh first.
# usage: cloud/delete_vm.sh [-y]
set -euo pipefail
cd "$(dirname "$0")/.."
source cloud/config.sh
[[ "${1:-}" == "-y" ]] && ASSUME_YES=1

if ! gcloud compute instances describe "$VM" "${GC[@]}" --format="value(status)" >/dev/null 2>&1; then
    echo "La VM $VM non esiste in $ZONE."
else
    [[ -f "$LOCAL_RESULTS/ckpt.pt" ]] || echo "ATTENZIONE: $LOCAL_RESULTS/ckpt.pt non c'è sul Mac (fetch_results.sh non eseguito?)"
    confirm "Cancello la VM $VM e il suo disco: i file sulla VM andranno persi."
    gcloud compute instances delete "$VM" "${GC[@]}" --delete-disks=all --quiet
fi

# check that no VM or disk of this project is left behind
echo "== VM e dischi rimasti nel progetto $PROJECT"
gcloud compute instances list --project="$PROJECT" --format="table(name,zone.basename(),status)"
gcloud compute disks list --project="$PROJECT" --format="table(name,zone.basename(),sizeGb)"
