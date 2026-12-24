"""
Tests for experiments/lm.py on a tiny GPT with random weights (no downloads, CPU only).
Run with: .venv/bin/python -m pytest tests -q
"""
import os
import sys
import math

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'experiments'))
import lm as L
from model import GPTConfig, GPT

TINY = dict(n_layer=2, n_head=2, n_embd=32, block_size=32, vocab_size=50304, dropout=0.0, bias=False)


@pytest.fixture(scope='module')
def lm():
    torch.manual_seed(0)
    return L.LM(GPT(GPTConfig(**TINY)), L.Tokenizer(), device='cpu', name='tiny')


def test_next_token_probabilities_sum_to_one(lm):
    rows, probs = lm.next_token(lm.encode("Once upon a"), top_k=10)
    assert probs.shape == (50257,) # the 47 padding outputs of vocab_size 50304 are excluded
    assert probs.sum().item() == pytest.approx(1.0, abs=1e-5)
    assert len(rows) == 10
    assert all(a['prob'] >= b['prob'] for a, b in zip(rows, rows[1:]))
    assert rows[-1]['cumulative'] == pytest.approx(sum(r['prob'] for r in rows))


def test_score_matches_token_by_token(lm):
    prompt, continuation = "The cat sat on the", " big red mat"
    result = lm.score(prompt, continuation)
    # the same log-probability, one forward pass per token instead of one for the whole text
    ids, expected = lm.prompt_ids(prompt), 0.0
    for tid in lm.encode(continuation):
        expected += torch.log_softmax(lm.last_logits(ids), dim=-1)[tid].item()
        ids = ids + [tid]
    assert result['n_tokens'] == len(lm.encode(continuation))
    assert result['logprob'] == pytest.approx(expected, abs=1e-4)
    assert result['logprob'] == pytest.approx(sum(t['logprob'] for t in result['tokens']), abs=1e-6)
    assert result['mean_logprob'] == pytest.approx(expected / result['n_tokens'], abs=1e-4)
    assert 0.0 <= result['p_word_continues'] <= 1.0


def test_changing_a_future_token_does_not_change_earlier_logits(lm):
    ids = lm.encode("Once upon a time there was a little cat")
    changed = ids[:-1] + [(ids[-1] + 1) % lm.n_vocab]
    a, b = lm.logits(ids), lm.logits(changed)
    assert torch.allclose(a[:-1], b[:-1], atol=1e-5) # causality: positions before the change are identical
    # the last row is the prediction after the changed token, so it is expected to differ
    assert not torch.allclose(a[-1], b[-1])


def test_surprisal_is_minus_log2_probability(lm):
    result = lm.surprisal("Once upon a time there was a cat")
    assert len(result['tokens']) == len(lm.encode("Once upon a time there was a cat")) - 1
    for t in result['tokens']:
        assert t['surprisal_bits'] == pytest.approx(-math.log2(t['prob']), rel=1e-5)
        assert 1 <= t['rank'] <= lm.n_vocab


def test_text_longer_than_block_size_gives_a_clear_error(lm):
    with pytest.raises(ValueError, match="block_size"):
        lm.score("word " * 40, " end")


def test_temperature_changes_entropy_not_ranking(lm):
    cold, normal, hot = lm.temperatures("Once upon a", temperatures=(0.5, 1.0, 2.0), top_k=5)
    assert cold['entropy_bits'] < normal['entropy_bits'] < hot['entropy_bits']
    assert [t['id'] for t in cold['tokens']] == [t['id'] for t in hot['tokens']]


def test_compare_same_prompt_has_zero_divergence(lm):
    result = lm.compare("Once upon a", "Once upon a", top_k=5)
    assert result['kl_a_b'] == pytest.approx(0.0, abs=1e-6)
    assert all(r['diff'] == pytest.approx(0.0, abs=1e-7) for r in result['tokens'])


def test_generate_is_reproducible_and_greedy_picks_the_top_token(lm):
    run = lambda **kw: [s['id'] for s in lm.generate("Once upon a", max_new_tokens=8, stop_at_eot=False, **kw)]
    assert run(seed=1) == run(seed=1)
    greedy = list(lm.generate("Once upon a", max_new_tokens=3, temperature=0, stop_at_eot=False))
    assert all(s['rank'] == 1 for s in greedy)


def test_load_checkpoint_with_compile_prefix(tmp_path, lm):
    # a checkpoint saved by train.py with compile=True has keys like '_orig_mod.transformer.wte.weight'
    state = {'_orig_mod.' + k: v for k, v in lm.model.state_dict().items()}
    torch.save({'model': state, 'model_args': TINY, 'config': {'dataset': 'tinystories'}}, tmp_path / 'ckpt.pt')
    loaded = L.load('resume', out_dir=str(tmp_path), device='cpu')
    ids = lm.encode("Once upon a")
    assert torch.allclose(loaded.logits(ids), lm.logits(ids))
