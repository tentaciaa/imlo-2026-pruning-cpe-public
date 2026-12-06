"""Read-only regression tests for the frozen Stage 2 comparison tables."""

import csv
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from cpe.archive import load_archive
from cpe.metrics import analyze


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "research/original_method/ayni_karar_20261203"
GOLD = ROOT / "research/nihai_teknik_konsolidasyon_20261204"


class ArchivedRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows, cls.costs = load_archive(ARCHIVE)
        cls.analysis = analyze(rows)

    def test_all_stage_two_tables(self):
        for name, count in (("decisions", 18), ("decision_summary", 14), ("decision_loo", 18)):
            with (GOLD / (name + ".csv")).open(newline="", encoding="utf8") as source:
                expected = list(csv.DictReader(source))
            actual = self.analysis[name]
            self.assertEqual(len(expected), count)
            self.assertEqual(len(actual), count)
            for idx, (reference, result) in enumerate(zip(expected, actual)):
                with self.subTest(table=name, row=idx):
                    self.assertEqual(result.keys(), reference.keys())
                    for key, value in result.items():
                        if type(value) is float:
                            self.assertAlmostEqual(value, float(reference[key]), delta=1e-12, msg=key)
                        else:
                            self.assertEqual(str(value), reference[key], key)

    def test_regression_anchors(self):
        aggregate = self.analysis["aggregate"]
        self.assertEqual((aggregate["correct"], aggregate["n"]), (8, 18))
        self.assertAlmostEqual(aggregate["mean_G"], 0.0012790499, places=10)
        self.assertAlmostEqual(aggregate["mean_ratio"], -0.1111111, places=7)
        self.assertAlmostEqual(aggregate["ratio_of_sums"], 0.3830911, places=7)
        minus_d11 = next(r for r in self.analysis["decision_loo"] if r["excluded"] == "D11")
        self.assertAlmostEqual(minus_d11["mean_G"], -0.0008030861, places=10)

    def test_historical_accounting(self):
        self.assertEqual(self.costs["optimizer_updates"], 180)
        self.assertEqual(self.costs["training_samples"], 23004)
        self.assertEqual(self.costs["validation_samples"], 13824)
        self.assertIsNone(self.costs["historical_selection_seconds"])
        self.assertIsNone(self.costs["historical_cpe_metric_seconds"])
        for row in self.costs["per_decision"]:
            self.assertEqual((row["scientific_horizon"], row["optimizer_updates"]), (4, 10))
            self.assertEqual(row["training_samples"], 1278)


class InvalidArchive(unittest.TestCase):
    """Temporary metadata copies let each check reach the intended invalid field."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        (self.base / "raw").mkdir()
        for name in ("allocation.json", "preregistration.sha256", "cost_receipt.json", "raw/D01.json"):
            shutil.copyfile(ARCHIVE / name, self.base / name)

    def mutate(self, change):
        path = self.base / "raw/D01.json"
        record = json.loads(path.read_bytes())
        change(record)
        data = json.dumps(record).encode()
        path.write_bytes(data)
        receipt_path = self.base / "cost_receipt.json"
        receipt = json.loads(receipt_path.read_bytes())
        receipt["raw_hashes"]["D01"] = hashlib.sha256(data).hexdigest()
        receipt_path.write_text(json.dumps(receipt))

    def test_tampered_payload(self):
        with (self.base / "raw/D01.json").open("a") as out:
            out.write(" ")
        with self.assertRaisesRegex(ValueError, "D01.*SHA-256"):
            load_archive(self.base)

    def test_incomplete_archive(self):
        with self.assertRaisesRegex(ValueError, "D02.*D02.json"):
            load_archive(self.base)

    def test_selection_checked_before_opening_outcomes(self):
        path = self.base / "allocation.json"
        allocation = json.loads(path.read_bytes())
        last = allocation["decisions"][-1]
        last["selected"] = "A" if last["selected"] == "B" else "B"
        data = json.dumps(allocation).encode()
        original_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        revised_sha = hashlib.sha256(data).hexdigest()
        path.write_bytes(data)
        for name in ("cost_receipt.json", "preregistration.sha256"):
            register = self.base / name
            register.write_text(register.read_text().replace(original_sha, revised_sha))
        with self.assertRaisesRegex(ValueError, "D18.*predecision selection"):
            load_archive(self.base)

    def test_wrong_validation_id_order(self):
        self.mutate(lambda r: r["val_ids"].reverse())
        with self.assertRaisesRegex(ValueError, "D01.*Validation ID/order"):
            load_archive(self.base)

    def test_incomplete_endpoint(self):
        self.mutate(lambda r: r["branches"]["omit_A"]["ce"].pop())
        with self.assertRaisesRegex(ValueError, "D01.*Incomplete per-image"):
            load_archive(self.base)

    def test_mismatched_continuation(self):
        self.mutate(lambda r: r["branches"]["omit_A"]["updates"][1]["augment_sha256"].reverse())
        with self.assertRaisesRegex(ValueError, "D01.*Unmatched augment"):
            load_archive(self.base)

    def test_nonfinite_loss(self):
        self.mutate(lambda r: r["branches"]["full"]["ce"].__setitem__(0, float("nan")))
        with self.assertRaisesRegex(ValueError, "D01.*finite"):
            load_archive(self.base)

    def test_unmatched_state(self):
        self.mutate(lambda r: r["branches"]["omit_B"]["restored"].pop("rng"))
        with self.assertRaisesRegex(ValueError, "D01.*branch start"):
            load_archive(self.base)


if __name__ == "__main__":
    unittest.main()
