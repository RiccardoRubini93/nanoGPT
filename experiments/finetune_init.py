"""
Prepare a checkpoint to fine-tune a trained model with train.py, without changing train.py.

train.py can start from a local checkpoint only with --init_from=resume, which continues the
old run: iter_num (e.g. 24000, so the lr schedule is already at min_lr and there is no warmup),
the optimizer state and best_val_loss (with always_save_checkpoint=False a fine-tune whose val
loss starts higher than the old one would never save). This script copies only the weights:

    src_dir/ckpt.pt  ->  dst_dir/ckpt.pt  with iter_num=0, best_val_loss=1e9, fresh optimizer

then fine-tune with: python train.py config/finetune_yoda.py

usage:
$ python experiments/finetune_init.py --src_dir=out-tinystories-gcp --dst_dir=out-yoda
"""
import os
import sys
import argparse
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) # repo root, for model.py
from model import GPTConfig, GPT

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--src_dir', default='out-tinystories-gcp', help='folder with the trained ckpt.pt')
parser.add_argument('--dst_dir', default='out-yoda', help='folder for the fine-tuning (out_dir in the config)')
parser.add_argument('--dataset', default='yoda', help='dataset name stored in the new checkpoint config')
parser.add_argument('--force', action='store_true', help='overwrite dst_dir/ckpt.pt if it exists')
args = parser.parse_args()

src_path = os.path.join(args.src_dir, 'ckpt.pt')
dst_path = os.path.join(args.dst_dir, 'ckpt.pt')
if os.path.exists(dst_path) and not args.force:
    sys.exit(f"{dst_path} exists already: use --force to overwrite it")

checkpoint = torch.load(src_path, map_location='cpu')

# keys get an '_orig_mod.' prefix when the model was trained with compile=True
state_dict = {k.removeprefix('_orig_mod.'): v for k, v in checkpoint['model'].items()}
model = GPT(GPTConfig(**checkpoint['model_args']))
model.load_state_dict(state_dict) # also checks that weights and model_args match

# a fresh optimizer: same parameter groups train.py builds, with an empty state (no momentum)
# weight_decay and betas are train.py defaults; the learning rate is set by train.py every iteration
optimizer = model.configure_optimizers(weight_decay=1e-1, learning_rate=1e-4, betas=(0.9, 0.95), device_type='cpu')

config = dict(checkpoint.get('config', {}))
config['dataset'] = args.dataset
config['finetuned_from'] = src_path

os.makedirs(args.dst_dir, exist_ok=True)
torch.save({
    'model': model.state_dict(),
    'optimizer': optimizer.state_dict(),
    'model_args': checkpoint['model_args'],
    'iter_num': 0,
    'best_val_loss': 1e9,
    'config': config,
}, dst_path)

print(f"{src_path} (iter {checkpoint['iter_num']}, val loss {float(checkpoint['best_val_loss']):.4f})")
print(f"  -> {dst_path} (iter 0, fresh optimizer)")
