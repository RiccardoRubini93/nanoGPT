"""
Shared core of the experiments: load a GPT (local checkpoint or OpenAI GPT-2) and ask it
for probabilities. Used by probe.py (command line) and webui/server.py (browser).

The model is never modified: everything here is built on top of GPT.forward.

    lm = load('gpt2')                                    # or load('resume', out_dir='out-yoda')
    lm.next_token(lm.encode("Once upon a"))              # top tokens after the prompt
    lm.score("The cat sat on the", " mat")               # log-probability of a continuation
    for step in lm.generate("Once upon a time"): ...     # generation, one token at a time
"""
import os
import sys
import math
import pickle

import torch
import tiktoken

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO) # for model.py
from model import GPTConfig, GPT

LN2 = math.log(2)


def default_device():
    if torch.cuda.is_available():
        return 'cuda'
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


class Tokenizer:
    """GPT-2 BPE (tiktoken), or the character vocabulary of a meta.pkl (e.g. shakespeare_char)."""

    def __init__(self, meta=None):
        if meta is None:
            self.enc = tiktoken.get_encoding('gpt2')
            self.n_vocab = self.enc.n_vocab   # 50257
            self.eot = self.enc.eot_token     # 50256, <|endoftext|>
        else:
            self.enc = None
            self.stoi, self.itos = meta['stoi'], meta['itos']
            self.n_vocab = len(self.itos)
            self.eot = None

    def encode(self, text):
        if self.enc is not None:
            return self.enc.encode(text, allowed_special={'<|endoftext|>'})
        unknown = sorted(set(text) - set(self.stoi))
        if unknown:
            raise ValueError(f"caratteri non presenti nel vocabolario del modello: {unknown}")
        return [self.stoi[c] for c in text]

    def decode(self, ids):
        if self.enc is not None:
            return self.enc.decode(ids)
        return ''.join(self.itos[i] for i in ids)


def show(text):
    """A token as a quoted string, so that leading spaces and newlines are visible: ' time', '\\n'."""
    return repr(text)


class LM:
    """A GPT plus its tokenizer, with the probability queries used by the experiments."""

    def __init__(self, model, tokenizer, device='cpu', name='model'):
        self.model = model.to(device).eval()
        self.tok = tokenizer
        self.device = device
        self.name = name
        self.block_size = model.config.block_size
        # GPT-2 checkpoints trained with nanoGPT have vocab_size 50304 (50257 rounded up for speed):
        # the extra outputs are not real tokens, so all distributions are restricted to the tokenizer's
        self.n_vocab = min(tokenizer.n_vocab, model.config.vocab_size)
        self._word_continuation = None

    # --- tokens -------------------------------------------------------------------------------

    def encode(self, text):
        return self.tok.encode(text)

    def decode(self, ids):
        return self.tok.decode(ids)

    def token_text(self, token_id):
        return self.tok.decode([token_id])

    def prompt_ids(self, prompt):
        """Token ids of a prompt; an empty prompt becomes <|endoftext|>, i.e. 'start of a document'."""
        ids = self.encode(prompt)
        if not ids:
            if self.tok.eot is None:
                raise ValueError("il prompt è vuoto")
            ids = [self.tok.eot]
        return ids

    def check_length(self, n):
        if n > self.block_size:
            raise ValueError(f"il testo è lungo {n} token, ma il modello ne vede al massimo "
                             f"{self.block_size} (block_size): accorcia prompt o continuazione")

    # --- raw model outputs --------------------------------------------------------------------

    @torch.no_grad()
    def logits(self, ids):
        """Logits at every position, shape (len(ids), n_vocab): row i predicts token i+1."""
        self.check_length(len(ids))
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        # GPT.forward without targets returns only the last position: passing targets makes it
        # compute all of them. The loss it returns is ignored.
        logits, _ = self.model(x, targets=x)
        return logits[0, :, :self.n_vocab].float().cpu()

    @torch.no_grad()
    def last_logits(self, ids):
        """Logits for the token after ids (cheaper than logits(): only the last position)."""
        self.check_length(len(ids))
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        logits, _ = self.model(x)
        return logits[0, -1, :self.n_vocab].float().cpu()

    def word_continuation_mask(self):
        """True for tokens that continue the current word (start with a letter or digit, no space)."""
        if self._word_continuation is None:
            mask = torch.zeros(self.n_vocab, dtype=torch.bool)
            for i in range(self.n_vocab):
                t = self.token_text(i)
                mask[i] = bool(t) and t[0].isalnum()
            self._word_continuation = mask
        return self._word_continuation

    # --- queries ------------------------------------------------------------------------------

    def next_token(self, ids, top_k=10, temperature=1.0):
        """The top_k most likely next tokens: list of dicts (id, text, prob, cumulative)."""
        probs = torch.softmax(self.last_logits(ids) / temperature, dim=-1)
        top = torch.topk(probs, min(top_k, self.n_vocab))
        rows, cum = [], 0.0
        for rank, (p, i) in enumerate(zip(top.values.tolist(), top.indices.tolist()), start=1):
            cum += p
            rows.append(dict(rank=rank, id=i, text=self.token_text(i), prob=p, cumulative=cum))
        return rows, probs

    def score(self, prompt, continuation):
        """Probability of continuation given prompt, token by token.

        The text is tokenized as prompt and continuation separately, then concatenated
        (the continuation should normally start with a space: ' mat', not 'mat')."""
        p_ids = self.prompt_ids(prompt)
        c_ids = self.encode(continuation)
        if not c_ids:
            raise ValueError("la continuazione è vuota")
        ids = p_ids + c_ids
        logp = torch.log_softmax(self.logits(ids), dim=-1)
        tokens = []
        for j, tid in enumerate(c_ids):
            row = logp[len(p_ids) + j - 1] # the distribution that predicted this token
            lp = row[tid].item()
            tokens.append(dict(id=tid, text=self.token_text(tid), logprob=lp, prob=math.exp(lp),
                               rank=int((row > row[tid]).sum().item()) + 1))
        total = sum(t['logprob'] for t in tokens)
        # how much of the probability goes on to make a longer word (' cat' -> ' cats', ' catch'...)
        p_next = logp[-1].exp()
        p_longer = p_next[self.word_continuation_mask()].sum().item()
        return dict(continuation=continuation, tokens=tokens, n_tokens=len(tokens),
                    logprob=total, prob=math.exp(total), mean_logprob=total / len(tokens),
                    p_word_continues=p_longer)

    def surprisal(self, text):
        """For every token from the second: probability, surprisal in bits, rank among all tokens."""
        ids = self.encode(text)
        if len(ids) < 2:
            raise ValueError("servono almeno 2 token")
        logp = torch.log_softmax(self.logits(ids), dim=-1)
        rows = []
        for i in range(1, len(ids)):
            row = logp[i - 1]
            lp = row[ids[i]].item()
            rows.append(dict(position=i, id=ids[i], text=self.token_text(ids[i]), prob=math.exp(lp),
                             surprisal_bits=-lp / LN2, rank=int((row > row[ids[i]]).sum().item()) + 1))
        return dict(first=self.token_text(ids[0]), tokens=rows)

    def compare(self, prompt_a, prompt_b, top_k=10):
        """Next-token distributions after two prompts: the union of their top_k tokens, side by side."""
        pa = torch.softmax(self.last_logits(self.prompt_ids(prompt_a)), dim=-1)
        pb = torch.softmax(self.last_logits(self.prompt_ids(prompt_b)), dim=-1)
        ids = set(torch.topk(pa, top_k).indices.tolist()) | set(torch.topk(pb, top_k).indices.tolist())
        rows = []
        for i in ids:
            a, b = pa[i].item(), pb[i].item()
            rows.append(dict(id=i, text=self.token_text(i), prob_a=a, prob_b=b, diff=b - a,
                             log2_ratio=math.log2(b / a) if a > 0 and b > 0 else float('nan')))
        rows.sort(key=lambda r: -max(r['prob_a'], r['prob_b']))
        return dict(tokens=rows, entropy_a=entropy_bits(pa), entropy_b=entropy_bits(pb),
                    kl_a_b=kl_bits(pa, pb), kl_b_a=kl_bits(pb, pa))

    def temperatures(self, prompt, temperatures=(0.5, 1.0, 2.0), top_k=10):
        """The next-token distribution at several temperatures: entropy and top_k tokens for each."""
        logits = self.last_logits(self.prompt_ids(prompt))
        out = []
        for t in temperatures:
            if t <= 0:
                raise ValueError("la temperatura deve essere > 0")
            probs = torch.softmax(logits / t, dim=-1)
            top = torch.topk(probs, top_k)
            out.append(dict(temperature=t, entropy_bits=entropy_bits(probs),
                            tokens=[dict(id=i, text=self.token_text(i), prob=p)
                                    for p, i in zip(top.values.tolist(), top.indices.tolist())]))
        return out

    def generate(self, prompt, max_new_tokens=50, temperature=0.8, top_k=200, seed=None,
                 stop_at_eot=True, n_alternatives=5):
        """Sample one token at a time and yield, for each one, what the model thought of it:
        prob is the model's probability (temperature 1, no top_k), sample_prob the probability
        actually used for sampling. temperature=0 means greedy (always the most likely token)."""
        ids = self.prompt_ids(prompt)
        self.check_length(len(ids)) # the prompt must fit; generated text beyond block_size slides the window
        gen = torch.Generator().manual_seed(seed) if seed is not None else None
        for _ in range(max_new_tokens):
            logits = self.last_logits(ids[-self.block_size:]) # crop the context like GPT.generate
            probs = torch.softmax(logits, dim=-1)
            if temperature == 0:
                tid = int(torch.argmax(logits))
                sample_probs = torch.zeros_like(probs)
                sample_probs[tid] = 1.0
            else:
                l = logits / temperature
                if top_k:
                    kth = torch.topk(l, min(top_k, l.numel())).values[-1]
                    l = l.masked_fill(l < kth, float('-inf'))
                sample_probs = torch.softmax(l, dim=-1)
                tid = int(torch.multinomial(sample_probs, 1, generator=gen))
            top = torch.topk(probs, n_alternatives)
            yield dict(id=tid, text=self.token_text(tid), prob=probs[tid].item(),
                       sample_prob=sample_probs[tid].item(),
                       rank=int((probs > probs[tid]).sum().item()) + 1,
                       alternatives=[dict(id=i, text=self.token_text(i), prob=p)
                                     for p, i in zip(top.values.tolist(), top.indices.tolist())])
            ids.append(tid)
            if stop_at_eot and tid == self.tok.eot:
                break


def entropy_bits(probs):
    p = probs[probs > 0]
    return float(-(p * p.log2()).sum())


def kl_bits(p, q):
    """KL(p || q) in bits: how surprised, on average, you are using q when the truth is p."""
    mask = p > 0
    return float((p[mask] * (p[mask].log2() - q[mask].clamp_min(1e-30).log2())).sum())


def load(init_from='gpt2', out_dir='out', device=None):
    """'gpt2' (or gpt2-medium, ...) for OpenAI weights, 'resume' for out_dir/ckpt.pt."""
    device = device or default_device()
    if init_from == 'resume':
        ckpt_path = os.path.join(out_dir, 'ckpt.pt')
        checkpoint = torch.load(ckpt_path, map_location='cpu')
        model = GPT(GPTConfig(**checkpoint['model_args']))
        # keys get an '_orig_mod.' prefix when the model was trained with compile=True
        model.load_state_dict({k.removeprefix('_orig_mod.'): v for k, v in checkpoint['model'].items()})
        # character-level datasets have a meta.pkl with their vocabulary, the others use GPT-2 BPE
        meta = None
        dataset = checkpoint.get('config', {}).get('dataset')
        meta_path = os.path.join(REPO, 'data', dataset, 'meta.pkl') if dataset else None
        if meta_path and os.path.exists(meta_path):
            with open(meta_path, 'rb') as f:
                meta = pickle.load(f)
        name = os.path.basename(os.path.normpath(out_dir))
    elif init_from.startswith('gpt2'):
        model = GPT.from_pretrained(init_from, dict(dropout=0.0))
        meta, name = None, init_from
    else:
        raise ValueError(f"init_from deve essere 'resume' o 'gpt2*', non {init_from!r}")
    return LM(model, Tokenizer(meta), device=device, name=name)
