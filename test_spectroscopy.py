import unittest

import numpy as np
import torch
from sklearn.dummy import DummyRegressor

from demo import trace
from evaluation import predict_folds
from networks import autoencoder, large_cnn, small_cnn
from spectra import sg1_snv


class SpectroscopyTests(unittest.TestCase):
    def test_feature_widths(self):
        for length, width in [(331, 768), (1651, 4096)]:
            x = torch.zeros(2, 1, length)
            large = trace(large_cnn(length), x)
            self.assertIn(("Flatten", (width,)), large)
            self.assertEqual(large[-1][1], (1,))
            self.assertIn(("Flatten", (64,)), trace(small_cnn(), x))
            reconstruction = trace(autoencoder(length), x)
            self.assertIn(("Linear", (32,)), reconstruction)
            self.assertEqual(reconstruction[-1][1], (length,))

    def test_scale_and_offset(self):
        grid = np.arange(31)
        x = np.sin(grid / 8)
        a, b = sg1_snv([x, 5 * x + 1], grid)
        np.testing.assert_allclose(a, b, atol=1e-12)

    def test_query_label_is_excluded(self):
        grid = np.arange(31)
        scans = np.random.default_rng(0).normal(size=(21, len(grid)))
        y = np.arange(21, dtype=float)
        y[1] = np.nan
        first = predict_folds(scans, grid, y, DummyRegressor)
        y[3] += 100
        second = predict_folds(scans, grid, y, DummyRegressor)
        self.assertAlmostEqual(first[3], second[3])
        self.assertTrue(np.isnan(first[1]))
        self.assertEqual(np.isfinite(first).sum(), 20)
