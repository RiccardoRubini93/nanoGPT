# builds a small "speak like Yoda" dataset for fine-tuning, from three Hugging Face datasets:
#   dvgodoy/yoda_sentences  (720 sentence -> Yoda translation, Apache-2.0)
#   Xamxl/yoda_speak_v1     (120 sentence -> Yoda translation)
#   Hassan9/dolly-yoda-qa   (question -> Yoda answer, MIT; only questions without a context
#                            passage and with a short answer, to suit a small model)
# every example becomes one text, followed by <|endoftext|>:
#   English: <sentence>\nYoda: <translation>
#   Question: <question>\nYoda: <answer>
# so at inference time a prompt ending with "\nYoda:" asks the model to answer as Yoda.
# output: train.bin / val.bin (uint16 GPT-2 tokens, like the other datasets) and
# val.jsonl (the validation prompts with their reference answers, to compare models later)

import os
import json
import hashlib
import numpy as np
import tiktoken
from datasets import load_dataset # huggingface datasets

max_answer_tokens = 60  # keep only Hassan9 answers up to this length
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

if __name__ == '__main__':
    examples = [] # (source, prompt, answer)

    for r in load_dataset("dvgodoy/yoda_sentences")['train']:
        # translation_extra is the same as translation, sometimes with an extra "Yes, hrrrm."
        examples.append(('dvgodoy', f"English: {r['sentence']}", r['translation_extra']))

    for r in load_dataset("Xamxl/yoda_speak_v1")['train']:
        examples.append(('xamxl', f"English: {r['input']}", r['output']))

    hassan = load_dataset("Hassan9/dolly-yoda-qa")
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

    out_dir = os.path.dirname(__file__)
    for split in ['train', 'val']:
        rows = [k for k in kept if is_val(k[1]) == (split == 'val')]
        ids = []
        for _, _, _, text in rows:
            ids.extend(enc.encode_ordinary(text))
            ids.append(enc.eot_token)
        np.array(ids, dtype=np.uint16).tofile(os.path.join(out_dir, f'{split}.bin'))
        by_source = {s: sum(r[0] == s for r in rows) for s in ['dvgodoy', 'xamxl', 'hassan9']}
        print(f"{split}: {len(rows)} examples {by_source}, {len(ids):,} tokens")
        if split == 'val':
            with open(os.path.join(out_dir, 'val.jsonl'), 'w') as f:
                for source, prompt, answer, _ in rows:
                    f.write(json.dumps({'source': source, 'prompt': f"{prompt}\nYoda:", 'answer': answer}) + "\n")

    print("\nexample of a training text:")
    print(kept[0][3] + "<|endoftext|>")
