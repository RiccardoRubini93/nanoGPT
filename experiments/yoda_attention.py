"""
What the attention heads do while a model writes a Yoda answer, on the val examples of data/yoda/val.jsonl.

Every example is read with its reference answer (teacher forcing): "English: <source>\\nYoda: <answer>".
For each layer and head, averaged over the answer positions of all examples:

    source    share of attention that answer tokens put on the English sentence (or the question)
    copy      at answer position i, attention on the source token equal to the NEXT answer token: the head
              "points at the word to write now", wherever it is in the source. Yoda reorders the words,
              so this is the head that has to do the reordering
    induction at answer position i, attention on the source token AFTER the current one: the plain
              "continue the sentence as it was" copy, which is wrong as soon as Yoda changes the order
    jump      copy, only at the positions where the next word is NOT the one after the current word in the
              source (e.g. "On the tin tray," -> "the"): inside a moved chunk copy and induction point at
              the same token, here they don't, so this is the reordering alone
    change    how much the fine-tuning changed the head's weights (q, k, v and output projection),
              relative to the model in --base

Figures in experiments/outputs/: yoda_attn_scores.png (heads x models), yoda_attn_change.png, and
yoda_attn_full_<model>.png (the whole matrix of that head, with that block outlined) and
yoda_attn_example_<model>.png (answer x source for the best jump head: the reordering made visible).

usage:
$ python experiments/yoda_attention.py out-arch-b-gcp out-yoda-b out-yoda-b-mix --base=out-arch-b-gcp
"""
import os
import sys
import json
import argparse

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lm as L
from attention import attention_weights
from compare_runs import OUTPUTS


def segments(lm, prompt, answer):
    """Token ids of 'Kind: <source>\\nYoda: <answer>' and the positions of source and answer."""
    kind, rest = prompt.split(':', 1)
    source = rest.removesuffix('\nYoda:').strip()
    head, src, mid, ans = (lm.encode(kind + ':'), lm.encode(' ' + source), lm.encode('\nYoda:'),
                           lm.encode(' ' + answer))
    ids = head + src + mid + ans
    s0 = len(head)
    a0 = s0 + len(src) + len(mid)
    return ids, range(s0, s0 + len(src)), range(a0, len(ids))


@torch.no_grad()
def scores(lm, examples):
    """Per head (n_layer, n_head): source share, copy and induction attention, and their chance levels."""
    n_layer, n_head = lm.model.config.n_layer, lm.model.config.n_head
    tot = {k: torch.zeros(n_layer, n_head) for k in ('source', 'copy', 'induction', 'jump')}
    cnt = dict(source=0, copy=0, induction=0, jump=0)
    chance = dict(copy=0.0, induction=0.0, jump=0.0)
    for ex in examples:
        ids, src, ans = segments(lm, ex['prompt'], ex['answer'])
        if len(ids) > lm.block_size:
            continue
        att = attention_weights(lm, ids)
        src_ids = [ids[j] for j in src]
        once = lambda t: src_ids.count(t) == 1 and lm.token_text(t).strip().isalpha()
        for i in list(ans)[:-1]: # position i predicts token i + 1
            tot['source'] += att[:, :, i, src.start:src.stop].sum(-1)
            cnt['source'] += 1
            nxt, cur = ids[i + 1], ids[i]
            if once(nxt): # the word about to be written appears once in the source
                tot['copy'] += att[:, :, i, src.start + src_ids.index(nxt)]
                cnt['copy'] += 1
                chance['copy'] += 1 / (i + 1)
                follows = cur in src_ids and src_ids.index(cur) + 1 < len(src_ids) and src_ids[src_ids.index(cur) + 1] == nxt
                if not follows:
                    tot['jump'] += att[:, :, i, src.start + src_ids.index(nxt)]
                    cnt['jump'] += 1
                    chance['jump'] += 1 / (i + 1)
            if once(cur) and src_ids.index(cur) + 1 < len(src_ids):
                tot['induction'] += att[:, :, i, src.start + src_ids.index(cur) + 1]
                cnt['induction'] += 1
                chance['induction'] += 1 / (i + 1)
    out = {k: tot[k] / max(cnt[k], 1) for k in tot}
    out['chance'] = {k: chance[k] / max(cnt[k], 1) for k in chance}
    out['counts'] = cnt
    return out


@torch.no_grad()
def weight_change(lm, base):
    """Relative change of each head's weights, (n_layer, n_head): ||W - W_base|| / ||W_base|| over the
    head's slices of q, k, v (rows of c_attn) and of the output projection (columns of c_proj)."""
    cfg = lm.model.config
    hs = cfg.n_embd // cfg.n_head
    out = torch.zeros(cfg.n_layer, cfg.n_head)
    for l, (b1, b0) in enumerate(zip(lm.model.transformer.h, base.model.transformer.h)):
        wa, wa0 = b1.attn.c_attn.weight.cpu(), b0.attn.c_attn.weight.cpu() # (3C, C): q, k, v stacked
        wp, wp0 = b1.attn.c_proj.weight.cpu(), b0.attn.c_proj.weight.cpu() # (C, C): head h -> columns
        for h in range(cfg.n_head):
            rows = torch.cat([torch.arange(h * hs, (h + 1) * hs) + k * cfg.n_embd for k in range(3)])
            cols = torch.arange(h * hs, (h + 1) * hs)
            d = torch.cat([(wa[rows] - wa0[rows]).flatten(), (wp[:, cols] - wp0[:, cols]).flatten()])
            w = torch.cat([wa0[rows].flatten(), wp0[:, cols].flatten()])
            out[l, h] = d.norm() / w.norm()
    return out


def plot_grid(results, keys, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(keys), len(results), figsize=(3.2 * len(results), 3.0 * len(keys)), squeeze=False)
    for r, key in enumerate(keys):
        vmax = max(float(res[key].max()) for _, res in results)
        for c, (name, res) in enumerate(results):
            ax = axes[r, c]
            im = ax.imshow(res[key].numpy(), cmap='Blues', vmin=0, vmax=vmax)
            ax.set_title(f"{name}\n{key}", fontsize=9, loc='left')
            ax.set_xlabel('head', fontsize=8)
            ax.set_ylabel('layer', fontsize=8)
            l, h = divmod(int(res[key].argmax()), res[key].shape[1])
            ax.text(h, l, f"{res[key][l, h]:.2f}", ha='center', va='center', fontsize=7, color='white')
        fig.colorbar(im, ax=axes[r].tolist(), shrink=0.8)
    fig.savefig(path, dpi=130, bbox_inches='tight')
    plt.close(fig)
    print(f"grafico: {path}")


def plot_example(lm, ex, layer, head, path):
    """Answer rows x source columns of one head: row i is labelled with the token it is about to write."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ids, src, ans = segments(lm, ex['prompt'], ex['answer'])
    att = attention_weights(lm, ids)[layer, head]
    rows = list(ans)[:-1]
    sub = att[rows][:, src.start:src.stop].numpy()
    fig, ax = plt.subplots(figsize=(0.45 * len(src) + 2.5, 0.4 * len(rows) + 1.8))
    ax.imshow(sub, cmap='Blues', vmin=0, vmax=max(0.3, float(sub.max())))
    ax.set_xticks(range(len(src)), [L.show(lm.token_text(ids[j])) for j in src], rotation=90, fontsize=9)
    ax.set_yticks(range(len(rows)), [f"→{L.show(lm.token_text(ids[i + 1]))}" for i in rows], fontsize=9)
    ax.set_xlabel('frase inglese (token guardato)')
    ax.set_ylabel('risposta Yoda (token da scrivere)')
    ax.set_title(f"{lm.name} · layer {layer} head {head}", loc='left', fontsize=10)
    fig.savefig(path, dpi=140, bbox_inches='tight')
    plt.close(fig)
    print(f"grafico: {path}")


def plot_full(lm, ex, layer, head, path):
    """The whole (lower triangular) matrix of the same head, with the block drawn by plot_example outlined:
    rows = answer positions, columns = source sentence. Here rows are labelled with their own token."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    ids, src, ans = segments(lm, ex['prompt'], ex['answer'])
    att = attention_weights(lm, ids)[layer, head].numpy()
    T = len(ids)
    block = att[ans.start:ans.stop - 1, src.start:src.stop]
    shown = np.ma.masked_where(np.triu(np.ones_like(att, dtype=bool), k=1), att) # the future: left blank
    fig, ax = plt.subplots(figsize=(0.32 * T + 2.5, 0.32 * T + 2))
    cmap = plt.get_cmap('Blues').copy()
    cmap.set_bad('#eeeeee') # masked cells (future tokens) in light grey
    ax.imshow(shown, cmap=cmap, vmin=0, vmax=max(0.3, float(block.max()))) # same scale as plot_example
    labels = [L.show(lm.token_text(i)) for i in ids]
    ax.set_xticks(range(T), labels, rotation=90, fontsize=8)
    ax.set_yticks(range(T), labels, fontsize=8)
    for b in (src.start, src.stop, ans.start): # borders between "English:", sentence, "\nYoda:", answer
        ax.axhline(b - 0.5, color='grey', lw=0.6)
        ax.axvline(b - 0.5, color='grey', lw=0.6)
    ax.add_patch(plt.Rectangle((src.start - 0.5, ans.start - 0.5), len(src), len(ans) - 1,
                               fill=False, edgecolor='red', lw=2))
    ax.set_xlabel('token guardato (key)')
    ax.set_ylabel('token che guarda (query)')
    ax.set_title(f"{lm.name} · layer {layer} head {head}: matrice completa (grigio = futuro, mascherato)\n"
                 f"in rosso il blocco risposta x frase inglese del grafico yoda_attn_example", loc='left', fontsize=10)
    fig.savefig(path, dpi=140, bbox_inches='tight')
    plt.close(fig)
    print(f"grafico: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('out_dirs', nargs='+')
    parser.add_argument('--base', default='out-arch-b-gcp', help="model the fine-tunings started from (for 'change')")
    parser.add_argument('--example', type=int, default=0, help="index of the translation example to draw")
    parser.add_argument('--device', default=None)
    args = parser.parse_args()

    with open(os.path.join(L.REPO, 'data', 'yoda', 'val.jsonl')) as f:
        val = [json.loads(line) for line in f]
    translations = [r for r in val if r['prompt'].startswith('English:')]
    questions = [r for r in val if r['prompt'].startswith('Question:')]
    os.makedirs(OUTPUTS, exist_ok=True)
    base = L.load('resume', out_dir=args.base, device='cpu')

    results = []
    for d in args.out_dirs:
        m = L.load('resume', out_dir=d, device=args.device)
        res = scores(m, translations)
        res['source (domande)'] = scores(m, questions)['source']
        res['change'] = weight_change(m, base)
        results.append((m.name, res))
        n_head = res['copy'].shape[1]
        print(f"\n== {m.name}  ({len(translations)} traduzioni, {res['counts']['copy']} posizioni 'copy', "
               f"{res['counts']['induction']} 'induction', {res['counts']['jump']} 'jump'; {len(questions)} domande)")
        for key in ('copy', 'induction', 'jump'):
            top = torch.topk(res[key].flatten(), 3)
            heads = ', '.join(f"L{i // n_head}H{i % n_head} {v:.2f}" for v, i in zip(top.values.tolist(), top.indices.tolist()))
            print(f"  {key:9s} migliori teste: {heads}   (a caso: {res['chance'][key]:.3f})")
        print(f"  attenzione media sulla frase sorgente, per layer: "
              + ' '.join(f"{v:.2f}" for v in res['source'].mean(1).tolist()))
        print(f"  attenzione media sulla domanda, per layer:        "
              + ' '.join(f"{v:.2f}" for v in res['source (domande)'].mean(1).tolist()))
        if d != args.base:
            print(f"  cambiamento dei pesi per layer (relativo):      "
                  + ' '.join(f"{v:.3f}" for v in res['change'].mean(1).tolist()))
        l, h = divmod(int(res['jump'].argmax()), n_head)
        plot_example(m, translations[args.example], l, h, os.path.join(OUTPUTS, f"yoda_attn_example_{m.name}.png"))
        plot_full(m, translations[args.example], l, h, os.path.join(OUTPUTS, f"yoda_attn_full_{m.name}.png"))
        del m

    plot_grid(results, ['copy', 'induction', 'jump', 'source', 'source (domande)'], os.path.join(OUTPUTS, 'yoda_attn_scores.png'))
    plot_grid([r for r in results if r[0] != base.name], ['change'], os.path.join(OUTPUTS, 'yoda_attn_change.png'))


if __name__ == '__main__':
    main()
