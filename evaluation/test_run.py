import json
import unittest

from evaluation.run import FIXTURE, METHODS, Index, evaluate, fuse, recall, validate


class RetrievalEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))

    def test_partial_recall_and_duplicates(self):
        self.assertEqual(recall(["a", "a", "c"], ["a", "b"], k=2), 0.5)
        self.assertEqual(recall(["a", "c", "b"], ["a", "b"], k=3), 1.0)

    def test_rank_fusion_and_stable_tie_break(self):
        self.assertEqual(fuse(["b", "a"], ["a", "b"]), ["a", "b"])
        index = Index([{"id": "b", "text": "same"}, {"id": "a", "text": "same"}])
        for method in METHODS:
            self.assertEqual(getattr(index, method)("same"), ["a", "b"])

    def test_bad_labels_and_k_are_rejected(self):
        with self.assertRaises(ValueError):
            evaluate(self.fixture, k=0)
        self.fixture["queries"][0]["relevant"] = ["missing"]
        with self.assertRaises(ValueError):
            validate(self.fixture)

    def test_fixture_metrics_and_misses(self):
        report = evaluate(self.fixture, k=5, repeats=1)
        self.assertEqual(report["documents"], 18)
        self.assertEqual(report["queries"], 38)
        self.assertEqual(tuple(report["results"]), METHODS)
        for result in report["results"].values():
            self.assertGreater(result["recall@5"], 0)
            self.assertLessEqual(result["recall@5"], 1)
            self.assertGreaterEqual(result["p95_ms"], result["median_ms"])
            for miss in result["misses"]:
                self.assertEqual(len(miss["retrieved"]), 5)
                self.assertTrue(set(miss["missed"]).isdisjoint(miss["retrieved"]))


if __name__ == "__main__":
    unittest.main()
