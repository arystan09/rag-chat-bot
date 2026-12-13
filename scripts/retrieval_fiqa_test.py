import unittest

from scripts.retrieval_fiqa import guard, latency, paired, score


class FiqaTests(unittest.TestCase):
    def test_guard_pins_and_deduplicates_before_truncation(self):
        self.assertEqual(guard(["x", "skip"], ["a", "x", "b", "a", "c"], k=3),
                         ["x", "a", "b"])

    def test_guard_without_lexical_match(self):
        self.assertEqual(guard([], ["a", "b", "b"]), ["a", "b"])
        self.assertEqual(guard([], []), [])

    def test_guard_can_trade_away_fifth_result(self):
        relevant = {"y": 1}
        hybrid = ["a", "b", "c", "d", "y"]
        self.assertEqual(score(hybrid, relevant)["recall_at_5"], 1)
        self.assertEqual(score(guard(["x"], hybrid), relevant)["recall_at_5"], 0)

    def test_paired_comparison_direction(self):
        rows = [{"a": {"recall_at_5": a, "ndcg_at_10": a},
                 "b": {"recall_at_5": b, "ndcg_at_10": b}}
                for a, b in ((0, 1), (1, 0), (0, 0), (0, 1))]
        self.assertEqual(paired(rows, "a", "b"), {
            metric: {"better": 2, "tied": 1, "worse": 1}
            for metric in ("recall_at_5", "ndcg_at_10")})

    def test_latency_units_and_nearest_rank(self):
        self.assertEqual(latency(list(range(1, 21))), {"p50": 10.5, "p95": 19})
