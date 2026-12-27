"""Exercise exported weights without downloading the OpenAI backbone."""
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from torch import nn
from model.keyframes import Adapter, KeyframeClassifier


class MockVisual(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer = nn.Module()
        self.transformer.resblocks = nn.ModuleList([nn.Module()])
        self.transformer.resblocks[0].mlp = nn.Module()
        self.transformer.resblocks[0].mlp.c_proj = nn.Linear(3072, 768)
        self.ln_post = nn.LayerNorm(768)
        self.proj = nn.Parameter(torch.randn(768, 512)*.03)

    def forward(self, x):
        return self.ln_post(self.transformer.resblocks[0].mlp.c_proj(x)) @ self.proj


class KeyframeTests(unittest.TestCase):
    def test_merge(self):
        torch.manual_seed(121)
        for name in ('frozen', 'keyframes', 'multitask'):
            with self.subTest(name=name), torch.no_grad():
                visual = MockVisual().eval()
                path = Path('weights') / (name+'.pt')
                saved = torch.load(path, weights_only=True, map_location='cpu')
                adapter = Adapter().eval()
                adapter.load_state_dict(saved['adapter'])
                x = torch.randn(4, 3072)
                proj = visual.transformer.resblocks[0].mlp.c_proj(x)
                expected = adapter.head(visual.ln_post(proj+adapter.up(adapter.down(x))) @ visual.proj
                                        - saved.get('mean', 0))
                with patch('model.keyframes.load_visual', return_value=visual):
                    model = KeyframeClassifier(path)
                self.assertTrue(torch.allclose(model(x), expected, atol=1e-5))
                self.assertTrue(0 < model.threshold < 1)
