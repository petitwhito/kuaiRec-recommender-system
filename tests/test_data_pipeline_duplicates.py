"""Regression tests: duplicate interactions and per-user split.

Synthetic data only; no KuaiRec dataset required.
Run from the repo root: python -m pytest tests/test_data_pipeline_duplicates.py
(or python -m unittest discover -s tests)
"""
import os
import sys
import unittest

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from data_processing import create_train_test_split  # noqa: E402
from feature_engineering import build_interaction_matrix, create_user_features  # noqa: E402


class TestInteractionMatrixDuplicates(unittest.TestCase):
    def test_duplicate_pair_is_averaged_not_summed(self):
        df = pd.DataFrame({
            "user_id": [1, 1, 1],
            "video_id": [10, 10, 11],
            "watch_ratio": [0.8, 0.8, 0.5],
        })
        matrix, _, item_indices = build_interaction_matrix(df)
        # csr_matrix sums duplicate coordinates: this used to be 1.6.
        self.assertAlmostEqual(matrix[0, item_indices[10]], 0.8)
        self.assertAlmostEqual(matrix[0, item_indices[11]], 0.5)

    def test_no_duplicates_unchanged(self):
        df = pd.DataFrame({
            "user_id": [1, 2],
            "video_id": [10, 10],
            "watch_ratio": [0.3, 0.9],
        })
        matrix, user_indices, item_indices = build_interaction_matrix(df)
        self.assertAlmostEqual(matrix[user_indices[1], item_indices[10]], 0.3)
        self.assertAlmostEqual(matrix[user_indices[2], item_indices[10]], 0.9)


class TestUserFeaturesTiedCounts(unittest.TestCase):
    def test_identical_counts_do_not_raise(self):
        # Every user has exactly one interaction: qcut bin edges all equal,
        # which used to raise ValueError("Bin edges must be unique").
        df = pd.DataFrame({
            "user_id": range(10),
            "video_id": 1,
            "watch_ratio": 0.5,
            "play_duration": 5,
            "video_duration": 10,
        })
        features = create_user_features(df)
        self.assertEqual(len(features), 10)
        self.assertTrue(features["activity_level"].notna().all())


class TestTrainTestSplitByUser(unittest.TestCase):
    def _df(self):
        rows = [{"user_id": u, "video_id": v}
                for u in range(5) for v in range(10)]
        rows.append({"user_id": 99, "video_id": 0})
        return pd.DataFrame(rows)

    def test_users_do_not_share_the_same_permutation(self):
        _, test = create_train_test_split(self._df(), test_size=0.2,
                                         random_state=42)
        per_user = [tuple(sorted(g["video_id"]))
                    for uid, g in test.groupby("user_id") if uid != 99]
        # Same random_state per user used to give everyone test videos [3, 6].
        self.assertGreater(len(set(per_user)), 1)

    def test_single_interaction_user_stays_in_train(self):
        train, test = create_train_test_split(self._df(), test_size=0.2,
                                             random_state=42)
        self.assertIn(99, set(train["user_id"]))
        self.assertNotIn(99, set(test["user_id"]))

    def test_split_is_reproducible_and_complete(self):
        df = self._df()
        train1, test1 = create_train_test_split(df, random_state=7)
        train2, test2 = create_train_test_split(df, random_state=7)
        self.assertEqual(len(train1) + len(test1), len(df))
        self.assertEqual(sorted(test1["video_id"]), sorted(test2["video_id"]))


if __name__ == "__main__":
    unittest.main()
