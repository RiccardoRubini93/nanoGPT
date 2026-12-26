"""
Compare several training runs (e.g. the architecture and batch experiments run on the VM).

    curves    val loss against tokens seen and against GPU time, read from each run's train.log
    position  average loss at each position of the context, on the same val.bin windows for every
              model: shows how much a longer context helps, and makes models with different
              block_size comparable (compare them on the positions they both have)
    samples   the same prompt and seed for every model

usage:
$ python experiments/compare_runs.py curves   out-arch-a-gcp out-arch-b-gcp out-arch-c-gcp
$ python experiments/compare_runs.py position out-arch-b-gcp out-arch-c-gcp --windows=200
$ python experiments/compare_runs.py samples  out-arch-a-gcp out-arch-c-gcp --prompt="Once upon a time"
"""
import os
import re
import sys
import argparse
import statistics

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lm as L

OUTPUTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs')


def read_log(out_dir):
    """Evaluations (iter, train loss, val loss), tokens per iteration and median ms per iteration."""
    text = open(os.path.join(out_dir, 'train.log')).read()
    tokens_per_iter = int(re.search(r"tokens per iteration will be: ([\d,]+)", text).group(1).replace(',', ''))
    evals = [(int(i), float(t), float(v))
             for i, t, v in re.findall(r"step (\d+): train loss ([\d.]+), val loss ([\d.]+)", text)]
    # iterations that include an evaluation (or the compile of the first step) are much slower: the
    # median ignores them
    ms = [float(m) for m in re.findall(r"iter \d+: loss [\d.]+, time ([\d.]+)ms", text)]
    return dict(name=os.path.basename(os.path.normpath(out_dir)), evals=evals,
                tokens_per_iter=tokens_per_iter, ms_per_iter=statistics.median(ms))


def curves(out_dirs, plot):
    import matplotlib.pyplot as plt
    runs = [read_log(d) for d in out_dirs]
    print(f"{'run':18s} {'token/iter':>10s} {'ms/iter':>8s} {'token/s':>8s} {'GPU min':>8s} {'val finale':>10s}")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for r in runs:
        it = np.array([e[0] for e in r['evals']])
        val = np.array([e[2] for e in r['evals']])
        tokens = it * r['tokens_per_iter']
        minutes = it * r['ms_per_iter'] / 60000 # training steps only, evaluations excluded
        print(f"{r['name']:18s} {r['tokens_per_iter']:10,d} {r['ms_per_iter']:8.1f} "
              f"{r['tokens_per_iter'] / r['ms_per_iter'] * 1000:8.0f} {minutes[-1]:8.1f} {val[-1]:10.4f}")
        ax1.plot(tokens[1:] / 1e6, val[1:], marker='.', label=r['name'])
        ax2.plot(minutes[1:], val[1:], marker='.', label=r['name'])
    ax1.set(xscale='log', xlabel='token visti (milioni, scala log)', ylabel='val loss', title='loss contro dati')
    ax2.set(xlabel='minuti di GPU (solo training)', title='loss contro tempo')
    ax1.set_ylim(top=min(4, ax1.get_ylim()[1]))
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
    ax2.legend()
    fig.tight_layout()
    fig.savefig(plot, dpi=120)
    print(f"\ngrafico: {plot}")


@torch.no_grad()
def position_loss(lm, data, starts, batch_size=8):
    """Average cross-entropy (nats) at each position 0..block_size-1, over windows starting at starts."""
    T = lm.block_size
    total = torch.zeros(T)
    for b in range(0, len(starts), batch_size):
        s = starts[b:b + batch_size]
        x = torch.stack([torch.from_numpy(data[i:i + T].astype(np.int64)) for i in s]).to(lm.device)
        y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + T].astype(np.int64)) for i in s]).to(lm.device)
        logits, _ = lm.model(x, targets=y) # with targets the model returns every position
        ce = F.cross_entropy(logits.transpose(1, 2), y, reduction='none') # (batch, T)
        total += ce.sum(0).float().cpu()
    return total / len(starts)


def position(out_dirs, windows, seed, device, plot):
    import matplotlib.pyplot as plt
    data = np.memmap(os.path.join(L.REPO, 'data', 'tinystories', 'val.bin'), dtype=np.uint16, mode='r')
    lms = [L.load('resume', out_dir=d, device=device) for d in out_dirs]
    longest = max(m.block_size for m in lms)
    # the same windows for every model: each model reads the first block_size tokens of each window
    starts = np.random.default_rng(seed).integers(0, len(data) - longest - 1, windows)
    shortest = min(m.block_size for m in lms)
    print(f"{windows} finestre di val.bin (seed {seed}), loss media per tratto di contesto\n")
    ranges = [(0, 16), (16, 64), (64, 128), (128, shortest)] + ([(shortest, longest)] if longest > shortest else [])
    print(f"{'modello':18s}" + ''.join(f"{f'{a}-{b - 1}':>10s}" for a, b in ranges)
          + f"{f'media 0-{shortest - 1}':>13s}")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for m in lms:
        loss = position_loss(m, data, starts)
        cells = ''.join(f"{loss[a:b].mean():10.3f}" if b <= m.block_size else f"{'-':>10s}" for a, b in ranges)
        print(f"{m.name:18s}{cells}{loss[:shortest].mean():13.4f}")
        # a moving average over 8 positions makes the curve readable
        smooth = np.convolve(loss.numpy(), np.ones(8) / 8, mode='valid')
        ax.plot(np.arange(len(smooth)) + 4, smooth, label=f"{m.name} (block {m.block_size})")
        del m.model
    ax.set(xlabel='posizione nel contesto (token già visti)', ylabel='loss media (nats)',
           title='quanto aiuta il contesto: loss per posizione', ylim=(1.2, 3.0))
    ax.axvline(shortest, color='grey', ls=':', lw=1)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot, dpi=120)
    print(f"\ngrafico: {plot}")


def samples(out_dirs, prompt, n_tokens, seed, device):
    for d in out_dirs:
        m = L.load('resume', out_dir=d, device=device)
        text = ''.join(step['text'] for step in m.generate(prompt, max_new_tokens=n_tokens, seed=seed))
        print(f"== {m.name}\n{prompt}{text}\n")
        del m


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=['curves', 'position', 'samples'])
    parser.add_argument('out_dirs', nargs='+', help="run folders (each with train.log, and ckpt.pt for position/samples)")
    parser.add_argument('--windows', type=int, default=200, help="position: how many val windows")
    parser.add_argument('--prompt', default="Once upon a time", help="samples: the prompt (\\n becomes a newline)")
    parser.add_argument('--tokens', type=int, default=120, help="samples: tokens to generate")
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', default=None)
    parser.add_argument('--plot', default=None, help="png path (default: experiments/outputs/compare_<command>.png)")
    args = parser.parse_args()
    plot = args.plot or os.path.join(OUTPUTS, f"compare_{args.command}.png")
    os.makedirs(os.path.dirname(os.path.abspath(plot)), exist_ok=True)
    if args.command == 'curves':
        curves(args.out_dirs, plot)
    elif args.command == 'position':
        position(args.out_dirs, args.windows, args.seed, args.device, plot)
    else:
        samples(args.out_dirs, args.prompt.replace('\\n', '\n'), args.tokens, args.seed, args.device)


if __name__ == '__main__':
    main()
