"""Regression tests for SequentialRules refit behaviour.

Before the fix, ``fit()`` accumulated on top of the previous state:
refitting on identical data doubled every count, and refitting on data
with unseen sequences raised ``KeyError`` (support filtering had turned
``item_sequences`` into a plain dict). ``predict_next(k<0)`` also returned
almost every candidate instead of none.
"""
import importlib.util
import os
import tempfile
import unittest
from pathlib import Path

import pandas as pd

_MODULE_PATH = (
    Path(__file__).resolve().parents[1] / "src" / "models" / "sequence_aware.py"
)
_spec = importlib.util.spec_from_file_location("sequence_aware", _MODULE_PATH)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
SequentialRules = _module.SequentialRules


def make_df(sequences):
    rows = []
    for user_id, items in enumerate(sequences, start=1):
        for timestamp, video_id in enumerate(items, start=1):
            rows.append(
                {"user_id": user_id, "video_id": video_id, "timestamp": timestamp}
            )
    return pd.DataFrame(rows)


class TestSequentialRulesRefit(unittest.TestCase):
    def setUp(self):
        self.df = make_df([[10, 20, 30], [10, 20, 30]])

    def test_first_fit_counts(self):
        model = SequentialRules(max_sequence_length=3, min_support=1)
        model.fit(self.df)
        self.assertEqual(
            dict(model.item_sequences),
            {(10, 20): 2, (20, 30): 2, (10, 20, 30): 2},
        )
        self.assertEqual(
            {k: dict(v) for k, v in model.item_to_items.items()},
            {10: {20: 4}, 20: {30: 4}},
        )
        self.assertEqual(model.max_count, 4)
        self.assertEqual(model.predict_next([10, 20], k=5), [(30, 1.5)])

    def test_refit_same_data_is_idempotent(self):
        model = SequentialRules(max_sequence_length=3, min_support=1)
        model.fit(self.df)
        first_sequences = dict(model.item_sequences)
        first_transitions = {k: dict(v) for k, v in model.item_to_items.items()}
        first_prediction = model.predict_next([10, 20], k=5)

        model.fit(self.df)

        self.assertEqual(dict(model.item_sequences), first_sequences)
        self.assertEqual(
            {k: dict(v) for k, v in model.item_to_items.items()},
            first_transitions,
        )
        self.assertEqual(model.max_count, 4)
        self.assertEqual(model.predict_next([10, 20], k=5), first_prediction)

    def test_refit_new_data_replaces_state_without_keyerror(self):
        model = SequentialRules(max_sequence_length=3, min_support=1)
        model.fit(self.df)

        model.fit(make_df([[99, 88, 77]]))

        self.assertEqual(
            dict(model.item_sequences),
            {(99, 88): 1, (88, 77): 1, (99, 88, 77): 1},
        )
        self.assertEqual(model.predict_next([10, 20], k=5), [])
        self.assertEqual(model.predict_next([99, 88], k=5), [(77, 1.5)])

    def test_refit_after_load_replaces_state(self):
        model = SequentialRules(max_sequence_length=3, min_support=1)
        model.fit(self.df)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "model.pkl")
            model.save(path)
            loaded = SequentialRules.load(path)

        loaded.fit(make_df([[99, 88, 77]]))

        self.assertNotIn((10, 20), loaded.item_sequences)
        self.assertEqual(loaded.predict_next([99, 88], k=5), [(77, 1.5)])

    def test_predict_next_non_positive_k_returns_empty(self):
        model = SequentialRules(max_sequence_length=2, min_support=1)
        model.fit(make_df([[10, 20], [10, 30], [10, 40]]))
        self.assertEqual(len(model.predict_next([10], k=10)), 3)
        self.assertEqual(model.predict_next([10], k=0), [])
        self.assertEqual(model.predict_next([10], k=-1), [])
        self.assertEqual(model.predict_next([10], k=-2), [])

    def test_refit_keeps_min_support_filtering(self):
        model = SequentialRules(max_sequence_length=3, min_support=2)
        model.fit(self.df)
        # A single occurrence is below min_support=2: refitting on it must
        # not resurrect the previous counts.
        model.fit(make_df([[10, 20]]))
        self.assertEqual(dict(model.item_sequences), {})
        self.assertEqual(dict(model.item_to_items), {})
        self.assertEqual(model.predict_next([10], k=5), [])


if __name__ == "__main__":
    unittest.main()
