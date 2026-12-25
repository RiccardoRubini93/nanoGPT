"""
Which earlier tokens each attention head looks at, for a given prompt.

model.py computes attention with scaled_dot_product_attention, which returns the output but not
the weights. Here a forward pre-hook captures the input of every attention module (the output of
ln_1) during one normal forward pass, and the weights are recomputed from it with the module's own
c_attn layer: softmax(q·kᵀ / √head_size) with the causal mask. The forward pass is not changed.

usage:
$ python experiments/attention.py "Lily went to the park with her dog. She" --out_dir=out-tinystories-mac --layer=0 --head=3
$ python experiments/attention.py "Once upon a time" --layer=5 --head=all --plot=attention.png
$ python experiments/attention.py --stats --out_dir=out-tinystories-mac   # what kind of head is each one
"""
import os
import sys
import math
import argparse

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lm as L


@torch.no_grad()
def attention_weights(lm, ids):
    """Attention weights for every layer and head: tensor (n_layer, n_head, T, T), on the cpu.

    Row i of [layer, head] = how much token i looks at each token j (j <= i); every row sums to 1."""
    lm.check_length(len(ids))
    blocks = lm.model.transformer.h
    inputs = [None] * len(blocks)
    hooks = []
    for i, block in enumerate(blocks):
        def capture(module, args, i=i):
            inputs[i] = args[0] # the input x of CausalSelfAttention.forward
        hooks.append(block.attn.register_forward_pre_hook(capture))
    try:
        lm.model(torch.tensor([ids], dtype=torch.long, device=lm.device))
    finally:
        for h in hooks:
            h.remove()
    return torch.stack([recompute(block.attn, x) for block, x in zip(blocks, inputs)]).float().cpu()


def recompute(attn, x):
    """The same steps as CausalSelfAttention.forward up to the softmax (model.py, manual branch)."""
    B, T, C = x.size()
    q, k, _ = attn.c_attn(x).split(attn.n_embd, dim=2)
    hs = C // attn.n_head
    q = q.view(B, T, attn.n_head, hs).transpose(1, 2) # (B, nh, T, hs)
    k = k.view(B, T, attn.n_head, hs).transpose(1, 2)
    att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(hs))
    future = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
    att = att.masked_fill(future, float('-inf')) # a token never sees the ones after it
    return torch.softmax(att, dim=-1)[0] # (nh, T, T), batch of one


SENTENCES = [
    "Lily went to the park with her dog. She was very happy.",
    "Tom had a big red ball. He liked to play with it every day.",
    "Once upon a time, there was a little cat named Max. Max loved to sleep in the sun.",
    "The girl saw a bird in the tree. The bird sang a song and the girl smiled.",
]


def head_stats(lm, sentences=SENTENCES):
    """Average behaviour of every head over some sentences, each a tensor (n_layer, n_head):
    share of attention on itself, on the previous token, on the first token, and the relative
    entropy of the row (1 = uniform over the visible tokens, 0 = all on one token).
    Positions 0 and 1 are skipped: with one or two visible tokens there is hardly a choice."""
    totals, n = None, 0
    for s in sentences:
        ids = lm.prompt_ids(s)
        att = attention_weights(lm, ids)
        if totals is None:
            totals = torch.zeros(4, *att.shape[:2])
        for i in range(2, len(ids)):
            row = att[:, :, i, :i + 1]
            p = row.clamp_min(1e-12)
            totals[0] += row[..., i]
            totals[1] += row[..., i - 1]
            totals[2] += row[..., 0]
            totals[3] += -(p * p.log2()).sum(-1) / math.log2(i + 1)
            n += 1
    self_, prev, first, entropy = totals / n
    return dict(self=self_, previous=prev, first=first, entropy=entropy)


@torch.no_grad()
def induction_test(lm, length=20, seed=0):
    """A random sequence of `length` tokens, repeated twice. A model that copies from its context
    predicts the second copy much better than the first; an induction head, in the second copy,
    looks at the token right AFTER the earlier occurrence of the current token (i - length + 1).
    Returns the loss on each copy and, per head, the mean attention on that position."""
    g = torch.Generator().manual_seed(seed)
    seq = torch.randint(1000, 10000, (length,), generator=g).tolist() # ordinary tokens, no specials
    ids = [lm.tok.eot] + seq + seq
    logp = torch.log_softmax(lm.logits(ids), dim=-1)
    nll = [-logp[i - 1, ids[i]].item() for i in range(1, len(ids))]
    first, second = nll[1:length], nll[length + 1:] # skip the first token of each copy
    att = attention_weights(lm, ids)
    rows = range(length + 2, 2 * length + 1)
    score = torch.stack([att[:, :, i, i - length + 1] for i in rows]).mean(0) # (n_layer, n_head)
    return dict(loss_first=sum(first) / len(first), loss_second=sum(second) / len(second), score=score)


def head_kind(st, l, h):
    if st['previous'][l, h] > 0.4:
        return 'token precedente'
    if st['self'][l, h] > 0.4:
        return 'se stesso'
    if st['first'][l, h] > 0.4:
        return 'primo token'
    if st['entropy'][l, h] > 0.8:
        return 'diffusa'
    return 'selettiva'


def print_stats(lm):
    st = head_stats(lm)
    ind = induction_test(lm)
    n_layer, n_head = st['self'].shape
    print(f"statistiche medie su {len(SENTENCES)} frasi (sorgente: SENTENCES in attention.py)\n")
    print("layer head  se_stesso  precedente  primo_tok  entropia  induzione  tipo")
    for l in range(n_layer):
        for h in range(n_head):
            print(f"{l:>5} {h:>4}  {st['self'][l, h]:9.2f}  {st['previous'][l, h]:10.2f}  {st['first'][l, h]:9.2f}"
                  f"  {st['entropy'][l, h]:8.2f}  {ind['score'][l, h]:9.2f}  {head_kind(st, l, h)}")
    print(f"\nentropia relativa media {st['entropy'].mean():.3f} (1 = attenzione uniforme)")
    best = [(float(st[k].max()), k, divmod(int(st[k].argmax()), n_head)) for k in ('previous', 'self', 'first')]
    for v, k, (l, h) in best:
        print(f"testa con più attenzione su '{k}': layer {l} head {h} ({v:.2f})")
    l, h = divmod(int(ind['score'].argmax()), n_head)
    print(f"\ntest di induzione (sequenza casuale di 20 token ripetuta due volte):")
    print(f"  loss sulla prima copia {ind['loss_first']:.2f}, sulla seconda {ind['loss_second']:.2f}"
          f" (molto più bassa = il modello copia dal contesto)")
    print(f"  testa più 'induttiva': layer {l} head {h}, {ind['score'][l, h]:.2f} di attenzione sul token giusto"
          f" (a caso sarebbe circa {1 / 30:.2f})")


def plot_heads(lm, ids, att, layer, heads, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    labels = [L.show(lm.token_text(i)).replace(' ', '·') for i in ids]
    T, n = len(ids), len(heads)
    cols = min(n, 4)
    rows = math.ceil(n / cols)
    size = max(3.2, 0.32 * T + 1.5)
    fig, axes = plt.subplots(rows, cols, figsize=(size * cols, size * rows), squeeze=False)
    for ax in axes.flat[n:]:
        ax.axis('off')
    for ax, h in zip(axes.flat, heads):
        a = att[layer, h].numpy()
        shown = np.ma.masked_where(np.triu(np.ones_like(a, dtype=bool), k=1), a) # future: left blank
        ax.imshow(shown, cmap='Blues', vmin=0, vmax=1)
        ax.set_xticks(range(T), labels, rotation=90, fontsize=8)
        ax.set_yticks(range(T), labels, fontsize=8)
        ax.set_title(f"layer {layer} · head {h}", loc='left', fontsize=10)
        if T <= 14 and n == 1: # few tokens: write the weights in the cells
            for i in range(T):
                for j in range(i + 1):
                    ax.text(j, i, f"{a[i, j]:.2f}", ha='center', va='center', fontsize=7,
                            color='white' if a[i, j] > 0.5 else 'black')
        ax.set_xlabel("token guardato (key)", fontsize=8)
        ax.set_ylabel("token che guarda (query)", fontsize=8)
    fig.suptitle(f"{lm.name}: pesi di attention, ogni riga somma a 1", x=0.01, ha='left', fontsize=11)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"\nheatmap salvata in {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('prompt', nargs='?', help="the sentence to read (\\n becomes a newline)")
    parser.add_argument('--stats', action='store_true', help="instead of a heatmap: classify every head over a few sentences + induction test")
    parser.add_argument('--layer', type=int, default=0, help="block index, from 0")
    parser.add_argument('--head', default='0', help="head index from 0, or 'all' for every head of the layer")
    parser.add_argument('--init_from', default='resume', help="'resume' (checkpoint in --out_dir) or 'gpt2'")
    parser.add_argument('--out_dir', default='out-tinystories-gcp')
    parser.add_argument('--device', default=None)
    parser.add_argument('--plot', default=None, help="png path (default: experiments/outputs/attention_<model>_L<layer>_H<head>.png)")
    args = parser.parse_args()

    if args.init_from == 'resume' and not os.path.exists(os.path.join(args.out_dir, 'ckpt.pt')):
        sys.exit(f"non trovo {os.path.join(args.out_dir, 'ckpt.pt')}: indica il modello con --out_dir=...")
    lm = L.load(args.init_from, out_dir=args.out_dir, device=args.device)
    if args.stats:
        print(f"modello: {lm.name}\n")
        print_stats(lm)
        return
    if not args.prompt:
        sys.exit("errore: serve un prompt (oppure --stats)")
    n_layer, n_head = lm.model.config.n_layer, lm.model.config.n_head
    if not 0 <= args.layer < n_layer:
        sys.exit(f"errore: --layer deve essere tra 0 e {n_layer - 1}")
    heads = list(range(n_head)) if args.head == 'all' else [int(args.head)]
    if not all(0 <= h < n_head for h in heads):
        sys.exit(f"errore: --head deve essere tra 0 e {n_head - 1}, oppure 'all'")

    try:
        ids = lm.prompt_ids(args.prompt.replace('\\n', '\n'))
        att = attention_weights(lm, ids)
    except ValueError as e:
        sys.exit(f"errore: {e}")

    print(f"modello: {lm.name}, {n_layer} layer × {n_head} teste, prompt di {len(ids)} token\n")
    for h in heads:
        print(f"layer {args.layer} · head {h}: per ogni token, il token che guarda di più")
        for i, tid in enumerate(ids):
            j = int(att[args.layer, h, i].argmax())
            print(f"  {i:>3} {L.show(lm.token_text(tid)):<16} → {j:>3} {L.show(lm.token_text(ids[j])):<16} {att[args.layer, h, i, j]:.2f}")
        print()

    name = 'all' if args.head == 'all' else str(heads[0])
    path = args.plot or os.path.join(L.REPO, 'experiments', 'outputs', f"attention_{lm.name}_L{args.layer}_H{name}.png")
    plot_heads(lm, ids, att, args.layer, heads, path)


if __name__ == '__main__':
    main()
