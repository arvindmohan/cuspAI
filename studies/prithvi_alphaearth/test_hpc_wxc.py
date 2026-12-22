import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from design_wxc import spatial_splits, TARGETS
from run_wxc import score, pool
from probes_wxc import lookup, indices, views, evaluate


class OfflineTests(unittest.TestCase):
    def test_grid(self):
        lat = np.linspace(-90, 90, 361)
        lon = np.arange(-180, 180, 0.625)
        points = [
            dict(lat=a, lon=b)
            for a, b in [(-90, -180), (90, 179.4), (0, 179.99), (0, -180.01)]
        ]
        np.testing.assert_array_equal(
            lookup(points, lat, lon), [[0, 0], [179, 287], [90, 0], [90, 0]]
        )
        grid = np.arange(180 * 288).reshape(180, 288)
        order = np.random.default_rng(42).permutation(216)
        windows = (
            grid.reshape(12, 15, 18, 16).transpose(0, 2, 1, 3).reshape(216, 240)[order]
        )
        coords = np.indices(grid.shape).reshape(2, -1).T
        np.testing.assert_array_equal(windows[indices(coords, order)], grid.ravel())

    @patch("socket.socket.connect", side_effect=AssertionError("network"))
    def test_offline(self, _):
        rng = np.random.default_rng(42)
        sites = [
            dict(id=str(i), lat=i // 16 * 20 - 70, lon=i % 16 * 22 - 170)
            for i in range(128)
        ]
        rows = [
            dict(
                id=s["id"],
                coverage=1.0,
                mean=rng.normal(size=64),
                **{k: s["lat"] if k == TARGETS[0] else None for k in TARGETS},
            )
            for s in sites
        ]
        splits = spatial_splits(sites, 42)
        bundle = dict(sites=sites, panels={2020: rows}, splits=splits)
        rc = np.array([[i, 0] for i in range(128)])
        shards = [
            dict(p=rng.normal(size=(3, 128, 40)), w=rng.normal(size=(2, 128, 5)))
            for _ in range(24)
        ]
        with self.assertRaises(ValueError):
            pool(shards[:-1])
        p, w = pool(shards)
        np.testing.assert_allclose(w[0, 0], np.mean([s["w"][:, 0, 0] for s in shards]))
        with self.assertRaises(ValueError):
            evaluate(
                sites, rows, splits, rc * 0, views(sites, rows, p[-1], w), TARGETS[0]
            )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            score(bundle, root, rc, shards)
            metrics = pd.read_csv(root / "metrics.csv")
            self.assertEqual(len(metrics), 11)
            self.assertTrue((metrics.n == 128).all())
            self.assertLess(metrics[metrics.view == "G"].mae.iloc[0], 1)
