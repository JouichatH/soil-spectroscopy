import unittest

import numpy as np
import torch

from benchmark import compare, metrics
from training import fit_network, predict


class TrainingTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.x = rng.normal(size=(20, 101))
        self.y = rng.normal(size=20)

    def test_transfer_paths(self):
        for labels in (None, self.y[:10]):
            source = fit_network(self.x[:10], labels, pretrain=True, epochs=1)
            fit = fit_network(self.x[10:], self.y[10:], source=source, freeze=True, epochs=1)
            for a, b in zip(source["net"][0].parameters(), fit["net"][0].parameters()):
                self.assertTrue(torch.equal(a, b))
                self.assertFalse(b.requires_grad)
            self.assertEqual(predict(fit, self.x).shape, (20,))

    def test_missing_labels_stay_missing(self):
        self.y[2] = np.nan
        p = compare(self.x, np.arange(101), self.y, ["SmallCNN"], epochs=1)["SmallCNN"]
        self.assertTrue(np.isnan(p[2]))
        self.assertEqual(metrics(self.y, p)["n"], 19)
