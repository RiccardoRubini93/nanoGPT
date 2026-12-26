#!/usr/bin/env bash
# step 2: copy the code to the VM (an archive, no git push) and run cloud/remote/setup.sh there:
# NVIDIA driver check, .venv from requirements.txt, TinyStories download + tokenization (~10-15 min).
# usage: cloud/setup_vm.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source cloud/config.sh

# archive the files git knows about (tracked + new, not ignored): no .venv, data or checkpoints
archive="$(mktemp -d)/LLM-lab.tar.gz"
git ls-files -z --cached --others --exclude-standard \
    | COPYFILE_DISABLE=1 tar --no-mac-metadata --null -T - -czf "$archive"
echo "archivio del codice: $(du -h "$archive" | cut -f1)"

gcloud compute scp "$archive" "$VM:LLM-lab.tar.gz" "${GC[@]}" "${SSH_OPTS[@]}" --quiet
rm -f "$archive"

# unpack over the existing copy (keeps .venv and data on the VM), then run the remote setup
vm_ssh "mkdir -p $REMOTE_DIR && tar -xzf LLM-lab.tar.gz -C $REMOTE_DIR && rm LLM-lab.tar.gz && bash $REMOTE_DIR/cloud/remote/setup.sh"

echo
echo "Setup completato. Prossimo passo: cloud/train_vm.sh test"
