"""
Look at the data a model is trained on: the train.bin / val.bin files of data/<name>/.

The files are a flat sequence of uint16 token ids; documents (stories, Yoda examples...) are
separated by <|endoftext|>. This module finds the document boundaries and computes a few
statistics, reading the file in chunks so that even TinyStories (~474M tokens) fits in memory.
Used by webui/server.py (the "Dataset" page).

    ds = DatasetSplit('yoda', 'val')
    ds.stats()        # tokens, documents, length distribution, most frequent tokens
    ds.document(3)    # the 4th document, token by token
"""
import os
import pickle

import numpy as np

from lm import REPO, Tokenizer

DATA_ROOT = os.path.join(REPO, 'data')
CHUNK = 10_000_000 # tokens read at a time (np.bincount makes an int64 copy: ~80MB per chunk)
BLOCK = 256        # datasets without separators are shown in blocks of this size (the model's context)
SPLITS = ('train', 'val')


def list_datasets(root=DATA_ROOT):
    """Folders of data/ that contain both train.bin and val.bin."""
    out = []
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if all(os.path.exists(os.path.join(d, f'{s}.bin')) for s in SPLITS):
            out.append(dict(name=name,
                            char_level=os.path.exists(os.path.join(d, 'meta.pkl')),
                            tokens={s: os.path.getsize(os.path.join(d, f'{s}.bin')) // 2 for s in SPLITS}))
    return out


class DatasetSplit:
    """One split (train or val) of one dataset, with its document boundaries and token counts."""

    def __init__(self, name, split, root=DATA_ROOT):
        if split not in SPLITS:
            raise ValueError(f"split deve essere 'train' o 'val', non {split!r}")
        d = os.path.join(root, name)
        path = os.path.join(d, f'{split}.bin')
        if not os.path.exists(path):
            raise ValueError(f"non trovo {path}")
        self.name, self.split = name, split
        self.data = np.memmap(path, dtype=np.uint16, mode='r')
        meta = None
        if os.path.exists(os.path.join(d, 'meta.pkl')): # character-level dataset
            with open(os.path.join(d, 'meta.pkl'), 'rb') as f:
                meta = pickle.load(f)
        self.tok = Tokenizer(meta)
        self._index()

    def _index(self):
        """One pass over the file: token frequencies and positions of <|endoftext|>."""
        n = len(self.data)
        counts = np.zeros(65536, dtype=np.int64)
        ends = []
        for start in range(0, n, CHUNK):
            chunk = np.asarray(self.data[start:start + CHUNK])
            counts += np.bincount(chunk, minlength=65536)
            if self.tok.eot is not None:
                ends.append(np.flatnonzero(chunk == self.tok.eot) + start)
        self.counts = counts
        ends = np.concatenate(ends) if ends else np.zeros(0, dtype=np.int64)
        if len(ends):
            # a document goes from the token after the previous <|endoftext|> up to its own one (included)
            self.separated = True
            self.starts = np.concatenate([[0], ends[:-1] + 1])
            self.stops = ends + 1
            if self.stops[-1] < n: # trailing text without a final separator
                self.starts = np.append(self.starts, self.stops[-1])
                self.stops = np.append(self.stops, n)
        else:
            # no separators (e.g. shakespeare, shakespeare_char): fixed blocks, like the training windows
            self.separated = False
            self.starts = np.arange(0, n, BLOCK)
            self.stops = np.minimum(self.starts + BLOCK, n)

    def __len__(self):
        return len(self.starts)

    def stats(self, n_bins=30, top_k=25):
        lengths = self.stops - self.starts
        # histogram up to the 99th percentile, so that a few very long documents don't squash it
        hi = max(int(np.percentile(lengths, 99)), 1)
        edges = np.linspace(0, hi, n_bins + 1)
        hist, _ = np.histogram(lengths, bins=edges) # longer documents fall outside and are counted in 'above'
        total = int(self.counts.sum())
        top = np.argsort(-self.counts)[:top_k]
        return dict(
            dataset=self.name, split=self.split, tokens=len(self.data), documents=len(self),
            separated=self.separated, block=None if self.separated else BLOCK,
            length=dict(mean=float(lengths.mean()), median=float(np.median(lengths)),
                        p10=float(np.percentile(lengths, 10)), p90=float(np.percentile(lengths, 90)),
                        min=int(lengths.min()), max=int(lengths.max())),
            # share of documents the model can never see whole: longer than its context of BLOCK tokens
            longer_than_context=float((lengths > BLOCK).mean()) if self.separated else None,
            histogram=dict(edges=edges.tolist(), counts=hist.tolist(), above=int((lengths > hi).sum())),
            vocab_size=self.tok.n_vocab, vocab_used=int((self.counts > 0).sum()),
            top_tokens=[dict(id=int(i), text=self.tok.decode([int(i)]), count=int(self.counts[i]),
                             share=float(self.counts[i] / total)) for i in top if self.counts[i] > 0],
        )

    def document(self, index, max_tokens=3000):
        if not 0 <= index < len(self):
            raise ValueError(f"il documento {index} non esiste: ce ne sono {len(self)} (da 0 a {len(self) - 1})")
        start, stop = int(self.starts[index]), int(self.stops[index])
        ids = [int(i) for i in self.data[start:min(stop, start + max_tokens)]]
        return dict(index=index, documents=len(self), start=start, length=stop - start,
                    truncated=stop - start > max_tokens,
                    tokens=[dict(id=i, text=self.tok.decode([i])) for i in ids])
