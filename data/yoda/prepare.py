# builds a small "speak like Yoda" dataset for fine-tuning, from:
#   dvgodoy/yoda_sentences  (720 sentence -> Yoda translation, Apache-2.0)
#   Xamxl/yoda_speak_v1     (120 sentence -> Yoda translation)
#   synthetic/*.jsonl       (TinyStories sentences -> Yoda, child questions -> Yoda answers,
#                            generated with Claude by data/yoda/generate.py; skipped if missing)
#   Hassan9/dolly-yoda-qa   (question -> Yoda answer, MIT; only questions without a context
#                            passage and with a short answer) only with use_dolly = True:
#                            general-knowledge questions a TinyStories model cannot answer
# every example becomes one text, followed by <|endoftext|>:
#   English: <sentence>\nYoda: <translation>
#   Question: <question>\nYoda: <answer>
# so at inference time a prompt ending with "\nYoda:" asks the model to answer as Yoda.
# output: train.bin / val.bin (uint16 GPT-2 tokens, like the other datasets) and
# val.jsonl (the validation prompts with their reference answers, to compare models later)
# with --replay=0.5 the output goes to data/yoda_mix/ instead, and half of the training tokens are
# whole TinyStories train stories shuffled among the Yoda examples: seeing the original data during
# the fine-tuning limits how much of it the model forgets. val.bin stays Yoda only.

import os
import glob
import argparse
import json
import hashlib
import numpy as np
import tiktoken
from datasets import load_dataset # huggingface datasets

max_answer_tokens = 60  # keep only Hassan9 answers up to this length
use_dolly = False       # True rebuilds the dataset used for out-yoda and out-yoda-600
val_fraction = 0.1
block_size = 256        # context of the TinyStories model: longer examples are dropped

enc = tiktoken.get_encoding("gpt2")
n_tokens = lambda s: len(enc.encode_ordinary(s))

def normalize(s):
    return " ".join(s.lower().split())

def is_val(prompt):
    # deterministic split on the prompt text: the same question never ends up in both splits
    h = int(hashlib.md5(normalize(prompt).encode()).hexdigest(), 16)
    return (h % 1000) < val_fraction * 1000

def tinystories_stories(n_tokens_wanted, seed=0):
    """Whole stories (token lists ending with <|endoftext|>) from TinyStories train.bin."""
    data = np.memmap(os.path.join(os.path.dirname(__file__), '..', 'tinystories', 'train.bin'), dtype=np.uint16, mode='r')
    rng = np.random.default_rng(seed)
    stories, total = [], 0
    while total < n_tokens_wanted:
        i = int(rng.integers(0, len(data) - 2048))
        chunk = data[i:i + 2048].tolist()
        eots = [j for j, t in enumerate(chunk) if t == enc.eot_token]
        for a, b in zip(eots, eots[1:]): # only stories with both ends inside the chunk
            stories.append(chunk[a + 1:b + 1])
            total += b - a
    return stories

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--replay', type=float, default=0.0,
                        help="fraction of training tokens taken from TinyStories (output in data/yoda_mix)")
    args = parser.parse_args()
    examples = [] # (source, prompt, answer)

    for r in load_dataset("dvgodoy/yoda_sentences")['train']:
        # translation_extra is the same as translation, sometimes with an extra "Yes, hrrrm."
        examples.append(('dvgodoy', f"English: {r['sentence']}", r['translation_extra']))

    for r in load_dataset("Xamxl/yoda_speak_v1")['train']:
        examples.append(('xamxl', f"English: {r['input']}", r['output']))

    for path in sorted(glob.glob(os.path.join(os.path.dirname(__file__), 'synthetic', '*.jsonl'))):
        for line in open(path):
            r = json.loads(line)
            if r['kind'] == 'translation':
                examples.append(('synth_t', f"English: {r['english']}", r['yoda']))
            else:
                examples.append(('synth_q', f"Question: {r['question']}", r['yoda']))

    hassan = load_dataset("Hassan9/dolly-yoda-qa") if use_dolly else {}
    for split in hassan: # train/validation/test: we make our own split below
        for r in hassan[split]:
            if r['context']: # needs a reference text the small model can't use well
                continue
            if n_tokens(r['yoda_answer']) > max_answer_tokens:
                continue
            examples.append(('hassan9', f"Question: {r['question']}", r['yoda_answer']))

    # clean up whitespace, drop duplicate prompts and examples longer than the context
    seen, kept = set(), []
    for source, prompt, answer in examples:
        prompt, answer = " ".join(prompt.split()), " ".join(answer.split())
        text = f"{prompt}\nYoda: {answer}"
        if normalize(prompt) in seen or n_tokens(text) + 1 > block_size:
            continue
        seen.add(normalize(prompt))
        kept.append((source, prompt, answer, text))
    print(f"{len(examples)} examples downloaded, {len(kept)} kept after removing duplicates and too long ones")

    out_dir = os.path.dirname(os.path.abspath(__file__))
    if args.replay > 0:
        out_dir = os.path.join(os.path.dirname(out_dir), 'yoda_mix')
        os.makedirs(out_dir, exist_ok=True)
    for split in ['train', 'val']:
        rows = [k for k in kept if is_val(k[1]) == (split == 'val')]
        docs = [enc.encode_ordinary(text) + [enc.eot_token] for _, _, _, text in rows]
        by_source = {s: sum(r[0] == s for r in rows) for s in sorted({k[0] for k in kept})}
        if split == 'train' and args.replay > 0:
            yoda_tokens = sum(len(d) for d in docs)
            stories = tinystories_stories(yoda_tokens * args.replay / (1 - args.replay))
            by_source['tinystories'] = len(stories)
            docs += stories
            # shuffled at the level of whole documents, so every training window mixes both kinds
            docs = [docs[i] for i in np.random.default_rng(0).permutation(len(docs))]
        ids = [t for d in docs for t in d]
        np.array(ids, dtype=np.uint16).tofile(os.path.join(out_dir, f'{split}.bin'))
        print(f"{split}: {len(docs)} documents {by_source}, {len(ids):,} tokens")
        if split == 'val':
            with open(os.path.join(out_dir, 'val.jsonl'), 'w') as f:
                for source, prompt, answer, _ in rows:
                    f.write(json.dumps({'source': source, 'prompt': f"{prompt}\nYoda:", 'answer': answer}) + "\n")

    print("\nexample of a training text:")
    print(kept[0][3] + "<|endoftext|>")
