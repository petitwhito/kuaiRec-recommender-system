"""Regression tests for the (not yet wired) hybrid model weight.

``KuaiRecRecommender.recommend()`` loads the LightGBM hybrid model but
never combines it: before this fix, a 'hybrid' weight was silently
ignored, so ``evaluate_per_model`` reported a "hybrid" row that was in
fact the other models' items with scores of 0.0. These tests pin the
honest behaviour: a positive hybrid weight raises ``NotImplementedError``,
the defaults and ``evaluate_per_model`` no longer mention hybrid, and the
collaborative/content/sequence combination is unchanged.

The sub-models are stubbed, so no dataset, trained model or LightGBM
install is needed. Run from the repository root:

    python -m unittest discover -s tests -v
"""

import sys
import types
import unittest


def _install_stubs():
    """Stub tqdm and the model modules so importing src.recommender
    does not require the trained-model dependencies."""
    if "tqdm" not in sys.modules:
        tqdm_stub = types.ModuleType("tqdm")
        tqdm_stub.tqdm = lambda iterable, **kwargs: iterable
        sys.modules["tqdm"] = tqdm_stub

    models_pkg = types.ModuleType("src.models")
    models_pkg.__path__ = []
    sys.modules.setdefault("src.models", models_pkg)
    for module_name, class_name in [
        ("src.models.collaborative", "ALSModel"),
        ("src.models.content_based", "ContentBasedModel"),
        ("src.models.sequence_aware", "SequentialRules"),
        ("src.models.hybrid", "LightGBMModel"),
    ]:
        if module_name not in sys.modules:
            module = types.ModuleType(module_name)
            setattr(module, class_name, type(class_name, (), {}))
            sys.modules[module_name] = module


_install_stubs()

import pandas as pd  # noqa: E402

from src.evaluation import evaluate_per_model  # noqa: E402
from src.recommender import KuaiRecRecommender  # noqa: E402


def make_recommender():
    """A recommender with deterministic stub sub-models, no __init__."""
    recommender = KuaiRecRecommender.__new__(KuaiRecRecommender)
    recommender.recommend_collaborative = lambda user_id, n=10: [
        ("cf1", 2.0),
        ("cf2", 1.0),
        ("shared", 1.0),
    ]
    recommender.recommend_content_based = lambda user_id, n=10: [
        ("ct1", 1.0),
        ("shared", 0.5),
    ]
    recommender.recommend_sequence = lambda user_id, n=10: [("sq1", 1.0)]
    return recommender


class HybridWeightTest(unittest.TestCase):
    def setUp(self):
        self.recommender = make_recommender()

    def test_hybrid_only_weight_raises(self):
        # The old evaluate_per_model "hybrid" row: used to return the
        # other models' items with 0.0 scores.
        with self.assertRaises(NotImplementedError):
            self.recommender.recommend(
                "u1",
                weights={
                    "collaborative": 0.0,
                    "content": 0.0,
                    "sequence": 0.0,
                    "hybrid": 1.0,
                },
            )

    def test_any_positive_hybrid_weight_raises(self):
        with self.assertRaises(NotImplementedError):
            self.recommender.recommend(
                "u1",
                weights={
                    "collaborative": 0.4,
                    "content": 0.3,
                    "sequence": 0.2,
                    "hybrid": 0.1,
                },
            )

    def test_hybrid_error_message_is_explicit(self):
        with self.assertRaises(NotImplementedError) as ctx:
            self.recommender.recommend("u1", weights={"hybrid": 0.5})
        self.assertIn("hybrid", str(ctx.exception))
        self.assertIn("not wired", str(ctx.exception))

    def test_explicit_zero_hybrid_weight_is_accepted(self):
        recs = self.recommender.recommend(
            "u1",
            weights={
                "collaborative": 1.0,
                "content": 0.0,
                "sequence": 0.0,
                "hybrid": 0.0,
            },
        )
        # Zero-weight models still contribute their items with score 0
        # (pre-existing behaviour); the collaborative items rank first.
        self.assertEqual(
            [item for item, _ in recs[:3]], ["cf1", "cf2", "shared"]
        )
        self.assertAlmostEqual(recs[0][1], 2.0)
        self.assertTrue(all(score == 0.0 for _, score in recs[3:]))


class CombinationTest(unittest.TestCase):
    def setUp(self):
        self.recommender = make_recommender()

    def test_default_weights_combine_three_models(self):
        # Defaults 0.4/0.3/0.2, normalised by their sum (0.9). The old
        # default also carried a nominal 0.1 hybrid weight that did
        # nothing; the ranking is unchanged, scores are scaled by 1/0.9.
        recs = dict(self.recommender.recommend("u1"))
        self.assertAlmostEqual(recs["cf1"], 2.0 * 0.4 / 0.9)
        self.assertAlmostEqual(recs["ct1"], 1.0 * 0.3 / 0.9)
        self.assertAlmostEqual(recs["sq1"], 1.0 * 0.2 / 0.9)
        # Items recommended by several models accumulate.
        self.assertAlmostEqual(recs["shared"], (1.0 * 0.4 + 0.5 * 0.3) / 0.9)

    def test_default_ranking(self):
        recs = self.recommender.recommend("u1")
        self.assertEqual(
            [item for item, _ in recs],
            ["cf1", "shared", "cf2", "ct1", "sq1"],
        )

    def test_partial_weights_default_missing_keys_to_zero(self):
        recs = self.recommender.recommend("u1", weights={"content": 1.0})
        self.assertEqual([item for item, _ in recs[:2]], ["ct1", "shared"])
        self.assertAlmostEqual(recs[0][1], 1.0)
        self.assertTrue(all(score == 0.0 for _, score in recs[2:]))

    def test_weights_are_normalised(self):
        recs = dict(
            self.recommender.recommend(
                "u1",
                weights={"collaborative": 4.0, "content": 3.0, "sequence": 2.0},
            )
        )
        self.assertAlmostEqual(recs["cf1"], 2.0 * 4.0 / 9.0)


class EvaluatePerModelTest(unittest.TestCase):
    def test_no_hybrid_row_and_no_hybrid_weights(self):
        seen_weights = []

        class RecordingRecommender:
            def recommend(self, user_id, n=10, weights=None):
                seen_weights.append(weights)
                return [("cf1", 1.0), ("ct1", 0.5)]

        test_interactions = pd.DataFrame(
            {"user_id": ["u1", "u1"], "video_id": ["cf1", "other"]}
        )
        results = evaluate_per_model(
            RecordingRecommender(), test_interactions, k_values=[10], n=10
        )

        self.assertEqual(
            list(results), ["collaborative", "content", "sequence", "combined"]
        )
        self.assertNotIn("hybrid", results)
        for weights in seen_weights:
            self.assertNotIn("hybrid", weights)
        # Sanity: metrics are still computed for the remaining models.
        self.assertAlmostEqual(results["combined"]["precision@10"], 0.5)


if __name__ == "__main__":
    unittest.main()
