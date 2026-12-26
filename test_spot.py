import json
import unittest
import numpy as np
from research.spot import design, matches, peaks, predict, MODEL, BASE


class TemporalTests(unittest.TestCase):
    def test_boundary_padding(self):
        x = np.ones((21, 512))
        z = design(x)
        self.assertEqual(z.shape, (11, 1152))
        np.testing.assert_allclose(z[:, :768], 1)
        np.testing.assert_allclose(z[:, 768:], 0)
        self.assertTrue(np.isfinite(predict(z, np.load(MODEL, allow_pickle=False))).all())

    def test_peak_selection(self):
        self.assertEqual(peaks([0, 3, 3, 2, 1], 2, spacing=2), [1, 3])
        self.assertEqual(matches([10, 12, 35], [13, 40]), [True, False, True])

    def test_saved_runs(self):
        runs = json.loads((BASE / "docs" / "scores.json").read_bytes())
        self.assertEqual(len(runs), 6)
        for run in runs:
            picked = sorted(peaks(run["scores"]))
            self.assertEqual(len(picked), 5)
            self.assertTrue(all(b-a >= 12 for a, b in zip(picked, picked[1:])))
