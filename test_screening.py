import unittest
import numpy as np
import torch
from model.screening import fpr_limit
from model.joint import score
from research.select_cuts import classifier, score as predict


class ScreeningTests(unittest.TestCase):
    def test_ties_at_boundary_do_not_exceed_budget(self):
        y = np.array([1, 0, 0, 0, 0, 0])
        values = np.array([.95, .90, .80, .80, .60, .10], np.float32)
        threshold = fpr_limit(y, values, .4)
        self.assertEqual((values >= threshold).tolist(), [True, True, False, False, False, False])
        self.assertGreater(fpr_limit(y, values, 0), values[1])
        with self.assertRaises(ValueError):
            fpr_limit(y, values, 1.)

    def test_grouped_logit_handles_large_values(self):
        x = torch.tensor([[800., 799., 798., 795., 793., 796., 797.]])
        expected = x.softmax(1)[:, :2].sum(1)
        torch.testing.assert_close(score(x).sigmoid(), expected, atol=.00002, rtol=.00002)

    def test_pretrained_temporal_filter(self):
        net, weight, cut = classifier()
        self.assertTrue(0 <= weight <= 1 and np.isfinite(cut))
        z = predict(np.zeros((65, 512), dtype=np.float32), net, weight)
        self.assertEqual(z.shape, (33,))
        self.assertTrue(np.isfinite(z).all())
