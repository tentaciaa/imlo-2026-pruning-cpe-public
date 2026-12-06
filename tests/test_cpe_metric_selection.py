import csv
import json
import math
import tempfile
import unittest
from pathlib import Path

from cpe import analyze, decision_metrics, relative_metrics
from cpe.export import export_results
from cpe.metrics import FULL_FIELDS, plan_metrics


def relative_row(key, a, b, selected="A"):
    plan = plan_metrics(["ratio_of_sums"], ("omit_B", "full", "omit_A"))
    return dict(decision_id=key, selected=selected, L_omit_A=a, L_omit_B=b,
                plan=plan, executed_branches=plan["planned_branches"].copy())


class MetricSelectionTests(unittest.TestCase):
    def test_dependencies_and_order(self):
        order = ("omit_B", "full", "omit_A")
        for metric in FULL_FIELDS:
            self.assertEqual(plan_metrics([metric, "regret"], order)["planned_branches"], list(order))
        for metric in ("correct", "oracle_choice", "fraction", "absolute_choice_difference",
                       "G_rule", "G_oracle", "regret", "n", "scored", "accuracy", "sum_G",
                       "sum_g", "mean_G", "mean_g", "mean_regret", "mean_ratio",
                       "ratio_of_sums", "decision_loo", "L_omit_A", "L_omit_B"):
            self.assertEqual(plan_metrics(metric, order)["planned_branches"], ["omit_B", "omit_A"])
        plan = plan_metrics(["ratio_of_sums", "accuracy", "mean_ratio"])
        self.assertEqual(plan["row_dependencies"], ["G_rule", "G_oracle", "correct", "fraction"])
        self.assertEqual(plan_metrics(None, order)["planned_branches"], list(order))
        for invalid in ([], "", ["L_full", "missing"], [True], 42):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                plan_metrics(invalid)

    def test_relative_numeric_boundaries(self):
        unit = math.ulp(0.0)
        for bad in (unit, 3 * unit):
            with self.assertRaisesRegex(ValueError, "half-gap"):
                relative_metrics("A", 0, bad)
        for a, b in ((0, 2 * unit), (0.5, math.nextafter(0.5, 1)), (1, 1), (4, 2)):
            for selected in ("A", "B"):
                rel = relative_metrics(selected, a, b)
                full = decision_metrics(selected, 2, a, b)
                self.assertEqual(rel, {k: None if k in FULL_FIELDS else v for k, v in full.items()})
        self.assertEqual(relative_metrics("B", 0, 2*unit)["G_rule"], -unit)
        for value in (True, 2**54 + 1, 10**400, math.inf, math.nan):
            with self.subTest(value=value), self.assertRaises(ValueError):
                relative_metrics("A", 0, value)

    def test_panel_scope_and_recovery(self):
        rows = [relative_row("s", 1, 3, "B"), relative_row("tie", 2, 2),
                dict(decision_id="f", selected="A", L_full=0, L_omit_A=1, L_omit_B=5)]
        report = analyze(rows, metrics=["accuracy", "decision_loo"])
        agg = report["aggregate"]
        self.assertEqual((agg["n"], agg["scored"], agg["accuracy"]), (3, 2, 0.5))
        self.assertEqual(agg["mean_ratio"], 0)
        self.assertEqual(agg["ratio_of_sums"], 1/3)
        self.assertEqual(report["decision_loo"][-1]["ratio_of_sums"], -1)
        self.assertEqual(report["analysis_scope"]["missing_full"], ["s", "tie"])
        self.assertFalse(set(FULL_FIELDS).intersection(r["field"] for r in report["decision_summary"]))
        self.assertEqual(report["decisions"][-1]["O_A"], 1)
        for name in FULL_FIELDS:
            with self.assertRaisesRegex(ValueError, "s, tie"):
                analyze(rows, metrics=["accuracy", name])

    def test_lost_and_contradictory_plans(self):
        r = relative_row("r", 0, 0)
        for patch in ({"plan": None}, {"plan": plan_metrics(None)},
                      {"plan": dict(r["plan"], requested_metrics=["L_full"])},
                      {"executed_branches": ["omit_A", "omit_B"]},
                      {"executed_branches": ["full", "omit_A", "omit_B"]},
                      {"branches": {"omit_A": {"mean_ce": 0}}},
                      {"L_full": 0}, {"O_selected": 0}, {"G_rule": 1}):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                analyze([dict(r, **patch)])
        legacy = {k: v for k, v in r.items() if k not in ("plan", "executed_branches")}
        for patch in ({}, {"L_full": None}, {"L_full": 0, "branches": {}}):
            with self.assertRaises(ValueError):
                analyze([dict(legacy, **patch)])

    def test_relative_export_distinguishes_zero(self):
        report = analyze([relative_row("tie", 0, 0)])
        with tempfile.TemporaryDirectory() as tmp:
            dest = export_results(report, Path(tmp) / "report")
            data = json.loads((dest / "results.json").read_text())
            self.assertEqual(data["analysis_scope"]["missing_full"], ["tie"])
            with (dest / "decisions.csv").open(newline="") as handle:
                csv_row = next(csv.DictReader(handle))
            for name in FULL_FIELDS:
                self.assertIsNone(data["decisions"][0][name])
                self.assertEqual(csv_row[name], "")
            self.assertEqual(float(csv_row["regret"]), 0)
            self.assertEqual(data["decisions"][0]["L_omit_A"], 0)
