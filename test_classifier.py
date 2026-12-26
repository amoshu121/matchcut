"""Exercise the classifier boundary with a small stand-in for the CLIP weights."""
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import torch
from torch import nn
from model import FineTunedCLIP
from model.inference import HighlightGenerator
from app.backend import app


class DummyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = nn.Module()
        self.visual.transformer = nn.Module()
        self.visual.transformer.resblocks = nn.ModuleList([nn.Linear(2, 2) for _ in range(3)])

    def encode_image(self, images):
        return torch.zeros(len(images), 512)


class BoundaryTests(unittest.TestCase):
    def test_visual_freezing(self):
        encoder = DummyEncoder()
        fake = SimpleNamespace(load=lambda *args, **kwargs: (encoder, None))
        with patch.dict("sys.modules", clip=fake):
            net = FineTunedCLIP(unfreeze_layers=1)
        blocks = encoder.visual.transformer.resblocks
        self.assertEqual([b.weight.requires_grad for b in blocks], [False, False, True])
        self.assertEqual(net(torch.zeros(2, 3, 16, 16)).shape, (2, 1))

    def test_threshold_fallback(self):
        self.assertEqual(HighlightGenerator._load_threshold("missing/weights.pth"), 0.5)

    def test_server(self):
        self.assertEqual(app.test_client().get("/health").status_code, 200)
