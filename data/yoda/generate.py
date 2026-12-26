# generates synthetic "speak like Yoda" examples with Claude, in the same simple language as TinyStories,
# so the fine-tuned model learns Yoda's style without also having to learn new words:
#   translations  real sentences taken from TinyStories train.bin, rewritten by Claude as Yoda
#   questions     questions a child could ask about everyday topics, answered by Claude as Yoda
# Claude is called through the Claude Code CLI (`claude -p`, the user's subscription), no API key.
# every batch is saved as data/yoda/synthetic/<kind>_<n>.jsonl and skipped if it already exists,
# so the script can be stopped and restarted. Then run data/yoda/prepare.py.
# $ python data/yoda/generate.py                       # everything (~80 calls, ~15 minutes)
# $ python data/yoda/generate.py --kinds=translations --batches=2   # a quick try

import os
import re
import json
import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import tiktoken

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'synthetic')

SYSTEM = "You are a data generator. Output only what is asked, no commentary, no code fences."

TRANSLATE = """Rewrite each numbered sentence the way Yoda from Star Wars would say it.
Rules:
- keep the meaning and the names
- use Yoda's word order: put the object or the complement first ("Happy, Lily was." "To the park, they went.")
- use only simple words a small child knows
- sometimes, about one time in five, add a short Yoda sound such as "Hmm." or "Yes, hrrm."
- one or two short sentences
Output exactly one JSON object per line, one for every input sentence, nothing else:
{{"i": <number>, "yoda": "<text>"}}

{sentences}"""

QUESTIONS = """Write {n} different short exchanges in which a child asks Yoda from Star Wars a question about: {topic}.
Rules:
- question: simple, as a child of 4 to 8 would ask it; vary the kind (why, how, what, can I, should I, ...); no two alike
- answer: Yoda's voice, 1 to 3 short sentences, under 40 words, kind and wise
- answer: only simple words a small child knows; Yoda's word order in most sentences
- mention the Force or the Jedi only rarely
Output exactly one JSON object per line, nothing else:
{{"q": "<question>", "a": "<answer>"}}"""

TOPICS = [
    "friendship", "sharing toys", "being afraid of the dark", "pets", "dogs and cats", "birds", "the sea",
    "rain and weather", "snow and winter", "the sun and the moon", "stars at night", "trees and flowers",
    "gardens and growing plants", "eating vegetables", "cooking with grown-ups", "birthdays", "toys",
    "playing games", "school", "learning to read", "making mistakes", "being brave", "feeling sad",
    "feeling angry", "saying sorry", "family", "brothers and sisters", "grandparents", "bedtime and dreams",
    "helping others", "being patient", "trying again after failing", "telling the truth", "being kind",
    "making new friends", "moving to a new house", "the park", "cleaning up", "music and singing",
    "drawing and painting", "running and sports", "losing something", "getting lost", "being sick",
    "growing up", "bugs and small animals", "the forest", "going on a trip",
]


def claude(prompt, model):
    # CLAUDECODE is unset so the CLI also works when started from inside a Claude Code session
    env = {k: v for k, v in os.environ.items() if k != 'CLAUDECODE'}
    r = subprocess.run(['claude', '-p', '--model', model, '--tools', '', '--no-session-persistence',
                        '--strict-mcp-config', '--system-prompt', SYSTEM],
                       input=prompt, capture_output=True, text=True, env=env, timeout=600)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip() or r.stdout.strip())
    return r.stdout


def json_lines(text):
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith('{'):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass # a broken line is dropped, the rest of the batch is kept
    return rows


def tinystories_sentences(n, seed=0):
    """n distinct sentences from TinyStories train.bin: plain ASCII, 5 to 20 words, balanced quotes."""
    data = np.memmap(os.path.join(HERE, '..', 'tinystories', 'train.bin'), dtype=np.uint16, mode='r')
    enc = tiktoken.get_encoding('gpt2')
    rng = np.random.default_rng(seed)
    found, seen = [], set()
    while len(found) < n:
        i = int(rng.integers(0, len(data) - 400))
        for story in enc.decode(data[i:i + 400].tolist()).split('<|endoftext|>')[1:-1]: # whole stories only
            for s in re.split(r'(?<=[.!?])\s+', story.strip()):
                s = ' '.join(s.split())
                ok = (s.isascii() and 5 <= len(s.split()) <= 20 and s[-1] in '.!?' and s[0].isupper()
                      and s.count('"') % 2 == 0)
                if ok and s.lower() not in seen:
                    seen.add(s.lower())
                    found.append(s)
            if len(found) >= n:
                break
    return found[:n]


def translation_batch(k, sentences, model):
    numbered = '\n'.join(f"{i + 1}. {s}" for i, s in enumerate(sentences))
    rows = json_lines(claude(TRANSLATE.format(sentences=numbered), model))
    out = []
    for r in rows:
        i = r.get('i')
        if isinstance(i, int) and 1 <= i <= len(sentences) and r.get('yoda'):
            out.append({'kind': 'translation', 'english': sentences[i - 1], 'yoda': r['yoda']})
    return out


def question_batch(k, topic, n, model):
    rows = json_lines(claude(QUESTIONS.format(n=n, topic=topic), model))
    return [{'kind': 'question', 'topic': topic, 'question': r['q'], 'yoda': r['a']}
            for r in rows if r.get('q') and r.get('a')]


def run(job):
    name, fn, args = job
    path = os.path.join(OUT, f"{name}.jsonl")
    if os.path.exists(path):
        return name, 'già presente', 0
    rows, err = [], 'nessuna riga valida'
    for attempt in range(2): # a failed call is retried once, then left for the next run
        try:
            rows = fn(*args)
        except Exception as e:
            err = str(e)[:200]
        if rows:
            break
    if not rows:
        return name, f"FALLITO: {err}", 0
    with open(path, 'w') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    return name, 'ok', len(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--kinds', default='translations,questions')
    parser.add_argument('--translations', type=int, default=2000, help="sentences to translate")
    parser.add_argument('--per_batch', type=int, default=50, help="sentences per call")
    parser.add_argument('--per_topic', type=int, default=35, help="questions per topic (one call per topic)")
    parser.add_argument('--batches', type=int, default=None, help="only the first N batches of each kind (for a try)")
    parser.add_argument('--model', default='sonnet')
    parser.add_argument('--workers', type=int, default=4, help="calls running at the same time")
    args = parser.parse_args()
    os.makedirs(OUT, exist_ok=True)

    jobs = []
    if 'translations' in args.kinds:
        sentences = tinystories_sentences(args.translations)
        batches = [sentences[i:i + args.per_batch] for i in range(0, len(sentences), args.per_batch)]
        jobs += [(f"translations_{k:03d}", translation_batch, (k, b, args.model))
                 for k, b in enumerate(batches[:args.batches])]
    if 'questions' in args.kinds:
        jobs += [(f"questions_{k:03d}", question_batch, (k, t, args.per_topic, args.model))
                 for k, t in enumerate(TOPICS[:args.batches])]

    total = 0
    with ThreadPoolExecutor(args.workers) as pool:
        for name, status, n in pool.map(run, jobs):
            total += n
            print(f"{name}: {status}" + (f", {n} esempi" if n else ''), flush=True)
    print(f"\n{total} nuovi esempi in {OUT}")
