"""Regression tests for src/models/collaborative.py (ALSModel).

Run from the repository root:
    python3 -m unittest tests.test_collaborative_als -v
or:
    python3 tests/test_collaborative_als.py
"""
import importlib.util
import os
import pickle
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

_MODULE_PATH = (Path(__file__).resolve().parents[1]
                / "src" / "models" / "collaborative.py")
_spec = importlib.util.spec_from_file_location("collaborative", _MODULE_PATH)
_collaborative = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("collaborative", _collaborative)
_spec.loader.exec_module(_collaborative)
ALSModel = _collaborative.ALSModel

# 6 users x 8 items; user 0 has seen items {0, 4, 5, 6, 7}.
MATRIX = np.array([
    [1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
    [0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    [1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0],
    [1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0],
])


class TestFitFactors(unittest.TestCase):
    def test_default_factors_fit_small_matrix(self):
        # factors=100 (the default) used to raise ValueError from
        # scipy svds on any matrix with a dimension <= 100.
        model = ALSModel().fit(MATRIX)
        self.assertEqual(model.user_factors.shape[0], 6)
        self.assertEqual(model.item_factors.shape[0], 8)
        # k clamped to min(shape) - 1 = 5
        self.assertEqual(model.user_factors.shape[1], 5)

    def test_invalid_factors_rejected(self):
        for bad in (0, -3, 2.5, "10"):
            with self.assertRaises(ValueError):
                ALSModel(factors=bad)

    def test_too_small_matrix_rejected_clearly(self):
        with self.assertRaises(ValueError):
            ALSModel(factors=1).fit(np.ones((1, 5)))

    def test_all_zero_matrix(self):
        model = ALSModel(factors=1).fit(np.zeros((4, 5)))
        self.assertEqual(model.global_mean, 0.0)
        self.assertTrue(np.isfinite(model.predict(0, 0)))


class TestRecommendBounds(unittest.TestCase):
    def setUp(self):
        self.model = ALSModel(factors=2).fit(MATRIX)

    def test_n_zero_returns_nothing(self):
        # argsort(scores)[-0:] is the whole array: n=0 used to
        # return every item.
        self.assertEqual(self.model.recommend(0, n=0), [])

    def test_negative_n_returns_nothing(self):
        self.assertEqual(self.model.recommend(0, n=-1), [])

    def test_n_larger_than_unseen_does_not_pad_with_seen(self):
        recs = self.model.recommend(0, n=100)
        seen = {0, 4, 5, 6, 7}
        self.assertEqual({idx for idx, _ in recs}, {1, 2, 3})
        self.assertTrue(all(np.isfinite(score) for _, score in recs))
        self.assertFalse(seen & {idx for idx, _ in recs})

    def test_scores_sorted_descending(self):
        recs = self.model.recommend(1, n=3, exclude_seen=False)
        scores = [score for _, score in recs]
        self.assertEqual(scores, sorted(scores, reverse=True))


class TestSaveLoad(unittest.TestCase):
    def test_loaded_model_can_recommend_excluding_seen(self):
        # interaction_matrix was not persisted: a loaded model
        # crashed in recommend() (exclude_seen=True by default).
        model = ALSModel(factors=2).fit(MATRIX)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "model.pkl")
            model.save(path)
            loaded = ALSModel.load(path)
        recs = loaded.recommend(0, n=100)
        self.assertEqual({idx for idx, _ in recs}, {1, 2, 3})

    def test_old_pickle_without_interaction_matrix_still_loads(self):
        model = ALSModel(factors=2).fit(MATRIX)
        legacy = {
            "user_factors": model.user_factors,
            "item_factors": model.item_factors,
            "global_mean": model.global_mean,
            "factors": model.factors,
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "legacy.pkl")
            with open(path, "wb") as f:
                pickle.dump(legacy, f)
            loaded = ALSModel.load(path)
        # No crash; seen items just cannot be excluded.
        self.assertEqual(len(loaded.recommend(0, n=3)), 3)


if __name__ == "__main__":
    unittest.main()
