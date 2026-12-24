#!/usr/bin/env bash
# step 1: create the GPU VM (g2-standard-4 with 1x L4) from a Deep Learning VM image.
# billing starts as soon as the VM exists: remember cloud/delete_vm.sh at the end.
# usage: cloud/create_vm.sh [-y]
set -euo pipefail
cd "$(dirname "$0")/.."
source cloud/config.sh
[[ "${1:-}" == "-y" ]] && ASSUME_YES=1

# a VM with a GPU can't be created while the global GPU quota is 0
quota=$(gcloud compute project-info describe --project="$PROJECT" --flatten=quotas \
    --format="csv[no-heading](quotas.metric,quotas.limit)" | awk -F, '$1=="GPUS_ALL_REGIONS"{print int($2)}')
if [[ "${quota:-0}" -lt 1 ]]; then
    echo "Quota GPUS_ALL_REGIONS = ${quota:-0}: serve almeno 1. Richiesta ancora in attesa?"
    exit 1
fi

if gcloud compute instances describe "$VM" "${GC[@]}" --format="value(status)" >/dev/null 2>&1; then
    echo "La VM $VM esiste già in $ZONE."
    exit 1
fi

confirm "Creo la VM $VM ($MACHINE, 1x L4, disco $DISK_SIZE) in $ZONE: costa ~0,68 EUR/h finché esiste."

gcloud compute instances create "$VM" "${GC[@]}" \
    --machine-type="$MACHINE" \
    --image-project="$IMAGE_PROJECT" \
    --image-family="$IMAGE_FAMILY" \
    --boot-disk-size="$DISK_SIZE" \
    --boot-disk-type=pd-balanced \
    --maintenance-policy=TERMINATE \
    --metadata=install-nvidia-driver=True \
    --labels=purpose=nanogpt-lab
# GPU VMs can't live-migrate, hence --maintenance-policy=TERMINATE
# install-nvidia-driver=True: the image installs the driver at first boot (a few minutes)

echo
echo "VM creata. Prossimo passo: cloud/setup_vm.sh"
