#!/usr/bin/env bash
# runs ON THE VM (copied and launched by cloud/setup_vm.sh):
# waits for the NVIDIA driver, creates .venv with Python 3.12 from requirements.txt,
# checks that torch sees the GPU and prepares TinyStories.
set -euo pipefail
cd "$HOME/LLM-lab"

# the Deep Learning VM image installs the driver at first boot: wait for it
echo "== attendo il driver NVIDIA"
for i in $(seq 1 60); do
    nvidia-smi >/dev/null 2>&1 && break
    sleep 10
done
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

# torch.compile (Triton) builds a small C module and needs the Python headers (Python.h);
# uv reuses the image's Python 3.12, whose -dev package is not installed by default
echo "== header di Python per torch.compile"
if ! dpkg -s python3.12-dev >/dev/null 2>&1; then
    sudo apt-get update -q  # the image's package index can be stale (404 on the .deb files)
    sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q python3.12-dev
fi

# uv installs Python 3.12 independently of the Python shipped with the image
echo "== ambiente Python"
if ! command -v uv >/dev/null 2>&1 && [[ ! -x "$HOME/.local/bin/uv" ]]; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"
[[ -d .venv ]] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

.venv/bin/python -c "
import torch
print('torch', torch.__version__, 'cuda', torch.version.cuda)
assert torch.cuda.is_available(), 'torch does not see the GPU'
print('gpu', torch.cuda.get_device_name(0), 'bf16', torch.cuda.is_bf16_supported())
"

echo "== dati TinyStories"
if [[ -f data/tinystories/train.bin && -f data/tinystories/val.bin ]]; then
    echo "train.bin e val.bin già presenti"
else
    .venv/bin/python data/tinystories/prepare.py
fi
ls -la data/tinystories/
df -h "$HOME" | tail -1
