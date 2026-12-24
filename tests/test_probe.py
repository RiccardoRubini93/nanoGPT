"""
Every probe.py command runs end to end on a tiny random checkpoint and writes its CSV and chart.
"""
import os
import sys
import subprocess

import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from model import GPTConfig, GPT

TINY = dict(n_layer=2, n_head=2, n_embd=32, block_size=32, vocab_size=50304, dropout=0.0, bias=False)

COMMANDS = {
    'next': ["Once upon a"],
    'score': ["The cat sat on the", " mat", " big red mat"],
    'surprisal': ["Lily went to the park."],
    'compare': ["The boy was", "The girl was"],
    'temperature': ["Once upon a", "--temperatures", "0.5", "1", "2"],
}


@pytest.fixture(scope='module')
def ckpt_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp('ckpt')
    torch.manual_seed(0)
    model = GPT(GPTConfig(**TINY))
    torch.save({'model': model.state_dict(), 'model_args': TINY, 'config': {'dataset': 'tinystories'}}, d / 'ckpt.pt')
    return d


@pytest.mark.parametrize('command', COMMANDS)
def test_probe_command(command, ckpt_dir, tmp_path):
    csv_path, png_path = tmp_path / 'out.csv', tmp_path / 'out.png'
    result = subprocess.run(
        [sys.executable, os.path.join(REPO, 'experiments', 'probe.py'), command, *COMMANDS[command],
         f'--out_dir={ckpt_dir}', '--device=cpu', f'--csv={csv_path}', f'--plot={png_path}'],
        capture_output=True, text=True, cwd=REPO)
    assert result.returncode == 0, result.stderr
    assert csv_path.stat().st_size > 0
    assert png_path.stat().st_size > 0


def test_prompt_too_long_is_a_clear_error(ckpt_dir):
    result = subprocess.run(
        [sys.executable, os.path.join(REPO, 'experiments', 'probe.py'), 'score', "word " * 40, " end",
         f'--out_dir={ckpt_dir}', '--device=cpu'], capture_output=True, text=True, cwd=REPO)
    assert result.returncode != 0
    assert 'block_size' in result.stderr
