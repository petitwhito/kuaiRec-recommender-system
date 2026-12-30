"""Regression tests for LightGBMModel categorical encoding (src/models/hybrid.py).

Before the fix, fit() and predict() each derived category codes from
their own frame via ``astype('category').cat.codes``: predicting on a
frame where a category was absent shifted the remaining codes (only
'b' present -> coded 0 instead of its training code 1), and an unseen
category collided with a known one's code. Also, with fewer than 5
rows ``int(0.2 * n) == 0`` made the train split empty
(``iloc[:-0]``) and the validation split the whole frame, and the
encoded columns were never declared categorical to LightGBM
(``select_dtypes(include=['category'])`` ran after encoding to int).

LightGBM is stubbed: the stub captures the frames handed to
``lgb.Dataset`` / ``Booster.predict`` so the encoding itself is what
is asserted. pandas is real; data is synthetic and deterministic.
"""
import importlib.util
import pickle
import sys
import tempfile
import types
import unittest
from pathlib import Path

import pandas as pd


class _FakeBooster:
    """Stand-in for a trained LightGBM booster."""

    def __init__(self, captured, model_file=None):
        self.captured = captured
        self.model_file = model_file

    def predict(self, X):
        self.captured["predict_X"] = X.copy()
        return [0.5] * len(X)

    def save_model(self, filepath):
        Path(filepath).write_text("fake booster\n")


def _make_fake_lightgbm(captured):
    fake = types.ModuleType("lightgbm")

    class FakeDataset:
        def __init__(self, data, label=None, reference=None,
                     categorical_feature=None):
            captured.setdefault("datasets", []).append(
                (data.copy(), categorical_feature))

    fake.Dataset = FakeDataset
    fake.train = lambda params, train_data, num_boost_round=1000, \
        valid_sets=None: _FakeBooster(captured)
    fake.Booster = lambda model_file=None: _FakeBooster(
        captured, model_file=model_file)
    return fake


def _load_hybrid_module(captured):
    sys.modules["lightgbm"] = _make_fake_lightgbm(captured)
    path = Path(__file__).resolve().parents[1] / "src" / "models" / "hybrid.py"
    spec = importlib.util.spec_from_file_location("hybrid_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _train_frame(n=10):
    return pd.DataFrame({
        "genre": ["a", "b"] * (n // 2),
        "x": range(n),
        "watch_ratio": [0.1 * i for i in range(n)],
    })


class TestHybridCategoryEncoding(unittest.TestCase):
    def setUp(self):
        self.captured = {}
        self.hybrid = _load_hybrid_module(self.captured)
        self.model = self.hybrid.LightGBMModel(params={}).fit(_train_frame())

    def test_fit_codes_and_categorical_declaration(self):
        train_X, categorical_feature = self.captured["datasets"][0]
        self.assertEqual(sorted(train_X["genre"].unique()), [0, 1])
        self.assertEqual(categorical_feature, ["genre"])

    def test_predict_subset_keeps_training_codes(self):
        # 'a' absent from the prediction frame: 'b' must stay code 1.
        self.model.predict(pd.DataFrame({"genre": ["b", "b"], "x": [1, 2]}))
        self.assertEqual(
            self.captured["predict_X"]["genre"].tolist(), [1, 1])

    def test_predict_unseen_category_gets_minus_one(self):
        # 'c' was never seen in fit: -1, not a collision with 'b' (1).
        self.model.predict(pd.DataFrame({"genre": ["c", "a"], "x": [1, 2]}))
        self.assertEqual(
            self.captured["predict_X"]["genre"].tolist(), [-1, 0])

    def test_small_frame_still_trains(self):
        captured = {}
        hybrid = _load_hybrid_module(captured)
        hybrid.LightGBMModel(params={}).fit(_train_frame(n=4))
        sizes = [len(data) for data, _ in captured["datasets"]]
        self.assertEqual(sizes, [3, 1])  # was [0, 4] before the fix

    def test_single_row_rejected(self):
        with self.assertRaises(ValueError):
            self.hybrid.LightGBMModel(params={}).fit(_train_frame(n=2).iloc[:1])

    def test_predict_and_save_before_fit_raise_clearly(self):
        fresh = self.hybrid.LightGBMModel(params={})
        with self.assertRaises(RuntimeError):
            fresh.predict(pd.DataFrame({"genre": ["a"], "x": [1]}))
        with self.assertRaises(RuntimeError):
            fresh.save("unused")

    def test_fit_does_not_mutate_caller_frame(self):
        df = _train_frame()
        self.hybrid.LightGBMModel(params={}).fit(df)
        self.assertEqual(df["genre"].tolist(), ["a", "b"] * 5)
        self.assertEqual(str(df["genre"].dtype), "object")

    def test_save_load_roundtrip_keeps_encoding(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = str(Path(tmp) / "hybrid")
            self.model.save(base)
            loaded = self.hybrid.LightGBMModel.load(base)
            loaded.predict(pd.DataFrame({"genre": ["b"], "x": [1]}))
            self.assertEqual(
                self.captured["predict_X"]["genre"].tolist(), [1])

    def test_load_old_format_still_works(self):
        # Pre-fix saves stored only the feature-name list.
        with tempfile.TemporaryDirectory() as tmp:
            base = str(Path(tmp) / "hybrid")
            Path(base + ".model").write_text("fake booster\n")
            with open(base + ".features", "wb") as f:
                pickle.dump(["genre", "x"], f)
            loaded = self.hybrid.LightGBMModel.load(base)
            self.assertEqual(loaded.feature_names, ["genre", "x"])


if __name__ == "__main__":
    unittest.main()
