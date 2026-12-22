"""Regression tests for the ranking metrics in ``src.evaluation``.

Duplicates used to break the [0, 1] invariant of these metrics:
``average_precision([1, 1, 1], [1])`` returned 3.0 and
``ndcg_at_k([1, 1, 1], [1])`` returned ~2.13, because every repeated
recommendation counted as a fresh hit.  Duplicated relevant items
(repeated interactions with the same video, as collected row by row
in ``evaluate_recommendations``) had the opposite effect, deflating
recall/AP/NDCG for a list that found every distinct item.  A
non-positive ``k`` either raised ``ZeroDivisionError`` (precision)
or silently truncated from the end (negative AP).

Synthetic data only: no dataset is needed.  Run from the repository
root:

    python -m unittest discover -s tests -v
"""

import math
import unittest

from src.evaluation import (
    average_precision,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)

ALL_METRICS = (precision_at_k, recall_at_k, average_precision, ndcg_at_k)


class TestDuplicateRecommendations(unittest.TestCase):
    def test_ap_and_ndcg_stay_at_one_for_repeated_hit(self):
        self.assertEqual(average_precision([1, 1, 1], [1]), 1.0)
        self.assertEqual(ndcg_at_k([1, 1, 1], [1]), 1.0)

    def test_duplicate_still_wastes_its_rank(self):
        # The duplicate at rank 2 pushes item 2 out of the top-2:
        # only the first hit counts, against 2 distinct relevant items.
        self.assertEqual(average_precision([1, 1, 2], [1, 2], k=2), 0.5)
        ideal = 1.0 + 1.0 / math.log2(3)
        self.assertAlmostEqual(ndcg_at_k([1, 1, 2], [1, 2], k=2), 1.0 / ideal)

    def test_precision_counts_duplicate_once_but_keeps_slot(self):
        self.assertAlmostEqual(precision_at_k([1, 1, 1], [1]), 1.0 / 3.0)
        self.assertEqual(recall_at_k([1, 1, 1], [1]), 1.0)


class TestDuplicateRelevantItems(unittest.TestCase):
    def test_finding_every_distinct_item_scores_one(self):
        for metric in ALL_METRICS:
            with self.subTest(metric=metric.__name__):
                self.assertEqual(metric([1], [1, 1, 1]), 1.0)

    def test_duplicate_relevant_does_not_change_scores(self):
        for metric in ALL_METRICS:
            with self.subTest(metric=metric.__name__):
                self.assertEqual(
                    metric([1, 2, 3], [1, 1, 3, 3]),
                    metric([1, 2, 3], [1, 3]),
                )


class TestNonPositiveK(unittest.TestCase):
    def test_zero_and_negative_k_raise_value_error(self):
        for metric in ALL_METRICS:
            for k in (0, -1):
                with self.subTest(metric=metric.__name__, k=k):
                    with self.assertRaises(ValueError):
                        metric([1, 2], [1, 2], k=k)


class TestUnchangedNormalBehaviour(unittest.TestCase):
    """Inputs without duplicates must score exactly as before."""

    def test_known_values(self):
        recommended, relevant = [1, 2, 3], [1, 3]
        self.assertAlmostEqual(precision_at_k(recommended, relevant), 2.0 / 3.0)
        self.assertEqual(recall_at_k(recommended, relevant), 1.0)
        # (1/1 + 2/3) / min(2, 10)
        self.assertAlmostEqual(
            average_precision(recommended, relevant), (1.0 + 2.0 / 3.0) / 2.0
        )
        dcg = 1.0 + 1.0 / math.log2(4)
        ideal = 1.0 + 1.0 / math.log2(3)
        self.assertAlmostEqual(ndcg_at_k(recommended, relevant), dcg / ideal)

    def test_empty_inputs_return_zero(self):
        for metric in ALL_METRICS:
            with self.subTest(metric=metric.__name__):
                self.assertEqual(metric([], [1]), 0.0)
                self.assertEqual(metric([1], []), 0.0)

    def test_cutoff_still_applies(self):
        self.assertEqual(precision_at_k([2, 1], [1], k=1), 0.0)
        self.assertEqual(recall_at_k([2, 1], [1], k=1), 0.0)
        self.assertEqual(ndcg_at_k([1, 2], [1], k=1), 1.0)


if __name__ == "__main__":
    unittest.main()
