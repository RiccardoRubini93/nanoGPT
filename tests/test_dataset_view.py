"""
experiments/dataset_view.py on small fake datasets written to a temporary data/ folder.
"""
import os
import sys

import numpy as np
import pytest
import tiktoken

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'experiments'))
import dataset_view as DV

enc = tiktoken.get_encoding('gpt2')
STORIES = ["Once upon a time there was a cat.", "Tom had a red ball.", "The end."]


def write_split(folder, split, ids):
    os.makedirs(folder, exist_ok=True)
    np.array(ids, dtype=np.uint16).tofile(os.path.join(folder, f'{split}.bin'))


@pytest.fixture
def root(tmp_path):
    ids = []
    for s in STORIES:
        ids += enc.encode_ordinary(s) + [enc.eot_token]
    write_split(tmp_path / 'stories', 'train', ids)
    write_split(tmp_path / 'stories', 'val', ids[:5]) # a val split without any <|endoftext|>
    return tmp_path


def test_documents_are_split_at_endoftext(root):
    ds = DV.DatasetSplit('stories', 'train', root=str(root))
    assert len(ds) == len(STORIES)
    for i, story in enumerate(STORIES):
        doc = ds.document(i)
        assert ''.join(t['text'] for t in doc['tokens']) == story + '<|endoftext|>'
    s = ds.stats()
    assert s['separated'] and s['documents'] == 3
    assert s['tokens'] == sum(len(enc.encode_ordinary(x)) + 1 for x in STORIES)
    assert sum(s['histogram']['counts']) + s['histogram']['above'] == 3
    assert sum(t['count'] for t in s['top_tokens']) <= s['tokens']


def test_text_without_separators_is_shown_in_blocks(root):
    ds = DV.DatasetSplit('stories', 'val', root=str(root))
    s = ds.stats()
    assert not s['separated'] and s['documents'] == 1 and s['tokens'] == 5


def test_listing_and_errors(root):
    assert [d['name'] for d in DV.list_datasets(root=str(root))] == ['stories']
    ds = DV.DatasetSplit('stories', 'train', root=str(root))
    with pytest.raises(ValueError, match="non esiste"):
        ds.document(99)
    with pytest.raises(ValueError):
        DV.DatasetSplit('stories', 'test', root=str(root))
