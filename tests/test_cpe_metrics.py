import math
import unittest

from cpe import analyze, decision_metrics


def row(key, pick, a, b):
    return dict(decision_id=key, selected=pick, **decision_metrics(pick, 2, a, b))


class DecisionMetricsTests(unittest.TestCase):
    def test_costs_gains_and_regret(self):
        good = row("good", "A", 1, 5)
        for field, value in dict(O_A=-1, O_B=3, R=1, O_oracle=-1, O_selected=-1,
                                 G_rule=2, G_oracle=2, correct=1, regret=0, fraction=1).items():
            self.assertEqual(good[field], value)
        bad = row("bad", "B", 1, 5)
        self.assertEqual((bad["G_rule"], bad["regret"], bad["fraction"]), (-2, 4, -1))

    def test_ties_and_undefined_ratios(self):
        tied = row("t", "B", 1, 1)
        self.assertEqual(tied["oracle_choice"], "tie")
        self.assertEqual(tied["regret"], 0)
        for key in ("correct", "fraction"):
            self.assertIsNone(tied[key])
        results = analyze([tied])
        for key in ("accuracy", "mean_ratio", "ratio_of_sums"):
            self.assertIsNone(results["aggregate"][key])
        self.assertEqual(results["decision_loo"][0]["n"], 0)
        self.assertIsNone(results["decision_loo"][0]["mean_G"])

    def test_adjacent_costs_are_distinct(self):
        small = math.nextafter(1.0, 2.0)
        metrics = decision_metrics("B", 0, 1, small)
        self.assertEqual(metrics["correct"], 0)
        self.assertEqual(metrics["fraction"], -1)
        self.assertLess(metrics["G_rule"], 0)

    def test_weighting_and_influence(self):
        results = analyze([row("big", "A", 1, 5), row("small", "B", 1, 3), row("t", "A", 1, 1)])
        summary = results["aggregate"]
        self.assertEqual(summary["accuracy"], 0.5)
        self.assertEqual(summary["mean_ratio"], 0)
        self.assertAlmostEqual(summary["ratio_of_sums"], 1 / 3)
        drop_big = results["decision_loo"][0]
        self.assertEqual(drop_big["excluded"], "big")
        self.assertEqual(drop_big["ratio_of_sums"], -1)
        self.assertEqual(drop_big["mean_G"], -0.5)

    def test_invalid_or_inconsistent_rows(self):
        for args in [("C", 1, 2, 3), ("A", False, 2, 3), ("B", 1, math.nan, 3),
                     ("B", 1, 2, math.inf)]:
            with self.assertRaises(ValueError):
                decision_metrics(*args)
        valid = row("r", "A", 2, 3)
        for rows in ([], [valid, valid], [{"decision_id": "incomplete"}],
                     [dict(valid, G_rule=42)], [dict(valid, decision_id="")]):
            with self.assertRaises(ValueError):
                analyze(rows)

    def test_endpoint_order_survives_baseline_rounding(self):
        for a, b in ((0.5, 0.5000000000000001), (0, 1e-17)):
            metrics = decision_metrics("B", 2.0, a, b)
            self.assertEqual(metrics["O_A"], metrics["O_B"])
            self.assertEqual(metrics["oracle_choice"], "A")
            self.assertEqual(metrics["correct"], 0)
            self.assertEqual(metrics["G_rule"], -(b-a)/2)
            self.assertEqual(metrics["regret"], b-a)
            self.assertEqual(metrics["fraction"], -1)

    def test_unrepresentable_half_gap(self):
        unit = math.nextafter(0.0, 1.0)
        for gap in (unit, 3*unit):
            with self.assertRaisesRegex(ValueError, "nonzero endpoint half-gap"):
                decision_metrics("A", 2, 0, gap)
        self.assertEqual(decision_metrics("A", 2, 0, 2*unit)["G_oracle"], unit)

    def test_finite_medians_and_overflowing_totals(self):
        tied = dict(selected="A", L_full=1e308, L_omit_A=1e308, L_omit_B=1e308)
        result = analyze([dict(tied, decision_id=i) for i in ("one", "two")])
        self.assertEqual(result["decision_summary"][0]["median"], 1e308)
        wide = dict(selected="B", L_full=0, L_omit_A=0, L_omit_B=1.6e308)
        with self.assertRaisesRegex(ValueError, "aggregate gain total"):
            analyze([dict(wide, decision_id=i) for i in ("one", "two", "three")])
