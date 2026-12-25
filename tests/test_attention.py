"""
experiments/attention.py on a tiny GPT with random weights: the recomputed attention weights are
a proper causal distribution and reproduce the output of the attention module.
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'experiments'))
import lm as L
import attention as A
from model import GPTConfig, GPT

TINY = dict(n_layer=2, n_head=4, n_embd=32, block_size=32, vocab_size=50304, dropout=0.0, bias=False)


@pytest.fixture(scope='module')
def lm():
    torch.manual_seed(0)
    return L.LM(GPT(GPTConfig(**TINY)), L.Tokenizer(), device='cpu', name='tiny')


@pytest.fixture(scope='module')
def ids(lm):
    return lm.encode("Lily went to the park with her dog. She")


def test_shape_and_rows_sum_to_one(lm, ids):
    att = A.attention_weights(lm, ids)
    T = len(ids)
    assert att.shape == (TINY['n_layer'], TINY['n_head'], T, T)
    assert torch.allclose(att.sum(-1), torch.ones(TINY['n_layer'], TINY['n_head'], T), atol=1e-5)


def test_no_attention_to_the_future(lm, ids):
    att = A.attention_weights(lm, ids)
    future = torch.triu(torch.ones(len(ids), len(ids), dtype=torch.bool), diagonal=1)
    assert (att[..., future] == 0).all()
    assert (att[..., 0, 0] == 1).all() # the first token can only look at itself


def test_weights_reproduce_the_module_output(lm, ids):
    # att @ v, through c_proj, must give exactly what CausalSelfAttention.forward returned
    att = A.attention_weights(lm, ids)
    block = lm.model.transformer.h[1]
    seen = {}
    h1 = block.attn.register_forward_pre_hook(lambda m, a: seen.__setitem__('x', a[0]))
    h2 = block.attn.register_forward_hook(lambda m, a, out: seen.__setitem__('y', out))
    with torch.no_grad():
        lm.model(torch.tensor([ids]))
    h1.remove(); h2.remove()
    x, B, T, C = seen['x'], 1, len(ids), TINY['n_embd']
    _, _, v = block.attn.c_attn(x).split(C, dim=2)
    v = v.view(B, T, TINY['n_head'], C // TINY['n_head']).transpose(1, 2)
    y = (att[1].unsqueeze(0) @ v).transpose(1, 2).reshape(B, T, C)
    assert torch.allclose(block.attn.c_proj(y), seen['y'], atol=1e-5)
    assert not block.attn.attn_dropout.p # dropout 0: nothing random in the comparison


def test_hooks_are_removed(lm, ids):
    A.attention_weights(lm, ids)
    assert all(len(b.attn._forward_pre_hooks) == 0 for b in lm.model.transformer.h)


def test_head_stats_and_induction_test(lm):
    st = A.head_stats(lm, sentences=["Lily went to the park with her dog.", "Tom had a red ball."])
    for k in ('self', 'previous', 'first', 'entropy'):
        assert st[k].shape == (TINY['n_layer'], TINY['n_head'])
        assert ((st[k] >= 0) & (st[k] <= 1 + 1e-6)).all()
    assert (st['self'] + st['previous'] + st['first'] <= 1 + 1e-5).all() # three disjoint positions
    ind = A.induction_test(lm, length=10)
    assert ind['score'].shape == (TINY['n_layer'], TINY['n_head'])
    assert ind['loss_first'] > 0 and ind['loss_second'] > 0
