# shared settings for the cloud/*.sh scripts (sourced, not run directly)
# every gcloud command passes --project/--zone explicitly, so the default
# gcloud configuration of this Mac is never used or changed

PROJECT="d-one-deploy-mark1"
ZONE="europe-west4-a"                 # L4 is also available in europe-west4-b and -c
VM="nanogpt-l4"
MACHINE="g2-standard-4"               # 1x NVIDIA L4 (24 GB), 4 vCPU, 16 GB RAM, ~0.68 EUR/h on-demand
IMAGE_PROJECT="deeplearning-platform-release"
IMAGE_FAMILY="common-cu129-ubuntu-2404-nvidia-580"   # Deep Learning VM: NVIDIA driver 580, CUDA 12.9
DISK_SIZE="100GB"

REMOTE_DIR="LLM-lab"                  # relative to the home directory on the VM
LOCAL_RESULTS="out-tinystories-gcp"   # where fetch_results.sh puts checkpoint and log on the Mac

GC=(--project="$PROJECT" --zone="$ZONE")

# run a command on the VM over ssh
vm_ssh() {
    gcloud compute ssh "$VM" "${GC[@]}" --quiet --command="$1"
}

# ask for an explicit "si" unless the script was called with -y
confirm() {
    if [[ "${ASSUME_YES:-0}" == 1 ]]; then return 0; fi
    read -r -p "$1 Digita 'si' per continuare: " answer
    [[ "$answer" == "si" ]] || { echo "Annullato."; exit 1; }
}
