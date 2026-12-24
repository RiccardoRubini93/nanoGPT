"""
Save an untrained model: same architecture as an existing checkpoint, random weights
(the initialization of model.py: normal with std 0.02), iteration 0.

Useful as a baseline: what does a GPT "know" before seeing any data? Nothing: its next-token
distribution is almost uniform over the 50257 tokens (~1/50257 each, entropy ~15.6 bit,
loss ~ln(50257) = 10.8). train.py never saves at iteration 0, hence this script.

usage:
$ python experiments/random_init.py --like=out-tinystories-mac --out_dir=out-random
then: python experiments/webui/server.py  (or probe.py --out_dir=out-random)
The checkpoint can also be trained: python train.py config/... --out_dir=out-random --init_from=resume
"""
import os
import sys
import argparse
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) # repo root, for model.py
from model import GPTConfig, GPT

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--like', default='out-tinystories-mac', help='checkpoint folder to copy the architecture from')
parser.add_argument('--out_dir', default='out-random')
parser.add_argument('--seed', type=int, default=1337)
parser.add_argument('--force', action='store_true', help='overwrite out_dir/ckpt.pt if it exists')
args = parser.parse_args()

dst_path = os.path.join(args.out_dir, 'ckpt.pt')
if os.path.exists(dst_path) and not args.force:
    sys.exit(f"{dst_path} exists already: use --force to overwrite it")

src = torch.load(os.path.join(args.like, 'ckpt.pt'), map_location='cpu')
model_args = src['model_args']

torch.manual_seed(args.seed)
model = GPT(GPTConfig(**model_args)) # random weights, as at the start of training
optimizer = model.configure_optimizers(weight_decay=1e-1, learning_rate=6e-4, betas=(0.9, 0.95), device_type='cpu')

config = dict(src.get('config', {}))
config['random_init_seed'] = args.seed
os.makedirs(args.out_dir, exist_ok=True)
torch.save({
    'model': model.state_dict(),
    'optimizer': optimizer.state_dict(),
    'model_args': model_args,
    'iter_num': 0,
    'best_val_loss': 1e9,
    'config': config,
}, dst_path)
print(f"modello non addestrato (seed {args.seed}, architettura di {args.like}) salvato in {dst_path}")
