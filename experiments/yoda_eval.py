"""
How well a model speaks like Yoda, and how much TinyStories it forgot, on data/yoda/val.jsonl:

    nll        average loss (nats per token) of the reference answers, per source: lower = the model
               finds Yoda's answers more likely
    generated  answers generated for a fixed sample of val prompts (saved in experiments/outputs/)
    judge      with --judge, Claude (`claude -p`, as in data/yoda/generate.py) reads each generated
               answer and says whether it has Yoda's word order and whether it fits the prompt
    tinystories average loss on 200 TinyStories val windows (first 256 positions): how much of the
               original language the fine-tuning destroyed

usage:
$ python experiments/yoda_eval.py out-arch-b-gcp out-yoda out-yoda-b --judge
"""
import os
import sys
import json
import argparse
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lm as L
from compare_runs import position_loss, OUTPUTS

sys.path.insert(0, os.path.join(L.REPO, 'data', 'yoda'))
from generate import claude, json_lines

JUDGE = """Below are numbered prompts given to a small language model, each with the model's answer.
For each one judge:
- yoda: 1 if the answer is mostly in Yoda's word order (object or complement first, "Happy, she was."), else 0
- fits: 1 if the answer is a sensible translation of the English sentence or a sensible reply to the question, else 0
Output exactly one JSON object per line, nothing else: {{"i": <number>, "yoda": 0 or 1, "fits": 0 or 1}}

{items}"""


def load_val():
    with open(os.path.join(L.REPO, 'data', 'yoda', 'val.jsonl')) as f:
        return [json.loads(line) for line in f]


def sample_prompts(val, per_source, seed=0):
    rng = np.random.default_rng(seed)
    by_source = defaultdict(list)
    for r in val:
        by_source[r['source']].append(r)
    out = []
    for source in sorted(by_source):
        rows = by_source[source]
        out += [rows[i] for i in sorted(rng.choice(len(rows), min(per_source, len(rows)), replace=False))]
    return out


def judge(rows, model='sonnet'):
    items = '\n\n'.join(f"{i + 1}. PROMPT: {r['prompt'].removesuffix(chr(10) + 'Yoda:')}\n   ANSWER: {r['generated']}"
                        for i, r in enumerate(rows))
    for v in json_lines(claude(JUDGE.format(items=items), model)):
        if isinstance(v.get('i'), int) and 1 <= v['i'] <= len(rows):
            rows[v['i'] - 1].update(yoda=v.get('yoda'), fits=v.get('fits'))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('out_dirs', nargs='+')
    parser.add_argument('--per_source', type=int, default=20, help="generated answers per source")
    parser.add_argument('--judge', action='store_true', help="have Claude judge the generated answers")
    parser.add_argument('--device', default=None)
    args = parser.parse_args()

    val = load_val()
    prompts = sample_prompts(val, args.per_source)
    tiny = np.memmap(os.path.join(L.REPO, 'data', 'tinystories', 'val.bin'), dtype=np.uint16, mode='r')
    tiny_starts = np.random.default_rng(0).integers(0, len(tiny) - 600, 200)
    sources = sorted({r['source'] for r in val})
    results = []
    for d in args.out_dirs:
        m = L.load('resume', out_dir=d, device=args.device)
        nll = defaultdict(list)
        for r in val:
            nll[r['source']].append(-m.score(r['prompt'], ' ' + r['answer'])['mean_logprob'])
        gen = []
        for r in prompts:
            text = ''.join(s['text'] for s in m.generate(r['prompt'], max_new_tokens=60, temperature=0.7, seed=0))
            gen.append(dict(r, generated=text.replace('<|endoftext|>', '').strip()))
        if args.judge:
            judge(gen)
        tiny_loss = float(position_loss(m, tiny, tiny_starts)[:256].mean())
        path = os.path.join(OUTPUTS, f"yoda_eval_{m.name}.jsonl")
        os.makedirs(OUTPUTS, exist_ok=True)
        with open(path, 'w') as f:
            for g in gen:
                f.write(json.dumps(g, ensure_ascii=False) + '\n')
        results.append((m.name, {s: np.mean(nll[s]) for s in sources}, gen, tiny_loss))
        del m

    print(f"\nNLL delle risposte di riferimento (nats/token, più basso = meglio), {len(val)} esempi di val")
    print(f"{'modello':22s}" + ''.join(f"{s:>10s}" for s in sources) + f"{'TinyStories':>13s}")
    for name, nll, _, tiny_loss in results:
        print(f"{name:22s}" + ''.join(f"{nll[s]:10.3f}" for s in sources) + f"{tiny_loss:13.3f}")
    if args.judge:
        print(f"\nrisposte generate giudicate da Claude ({args.per_source} per sorgente): stile Yoda / pertinente")
        for name, _, gen, _ in results:
            cells = []
            for s in sources:
                g = [x for x in gen if x['source'] == s and x.get('yoda') is not None]
                cells.append(f"{s} {sum(x['yoda'] for x in g)}/{len(g)} {sum(x['fits'] for x in g)}/{len(g)}")
            print(f"{name:22s}  " + '   '.join(cells))
    print(f"\nrisposte generate in {OUTPUTS}/yoda_eval_<modello>.jsonl")


if __name__ == '__main__':
    main()
