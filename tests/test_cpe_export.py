import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from cpe import analyze
from cpe.export import export_results


class ExportTests(unittest.TestCase):
    def test_files_roundtrip_and_non_overwrite(self):
        data = analyze([dict(decision_id="toy", selected="B", L_full=1, L_omit_A=2, L_omit_B=2)])
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "new"
            costs = {"selection_time": {"status": "unavailable", "value": None}}
            export_results(data, dest, costs=costs)
            self.assertEqual(json.loads((dest / "results.json").read_text()), dict(data, costs=costs))
            for name, rows in data.items():
                with (dest / (name + ".csv")).open(newline="") as f:
                    observed = list(csv.DictReader(f))
                self.assertEqual(len(observed), len(rows) if isinstance(rows, list) else 1)
            self.assertEqual(observed[0]["excluded"], "toy")
            before = (dest / "results.json").read_bytes()
            with self.assertRaises(FileExistsError):
                export_results(data, dest)
            self.assertEqual(before, (dest / "results.json").read_bytes())
            with self.assertRaises(ValueError):
                export_results(data, dest / "sub", protected_dirs=(dest,))
            with (dest / "costs.csv").open(newline="") as f:
                self.assertEqual(json.loads(next(csv.DictReader(f))["record"]), costs["selection_time"])

    def test_project_artifact_trees_are_protected(self):
        root = Path(__file__).resolve().parents[1]
        for tree in ("research", "results/iwildcam_main", "experiments", "data"):
            dest = root / tree / "cpe-output-rejection-test"
            with self.subTest(tree=tree), self.assertRaisesRegex(ValueError, "protected archive"):
                export_results({}, dest)
            self.assertFalse(dest.exists())

    def test_archive_cli_standard_library_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "exports"
            root = Path(__file__).resolve().parents[1]
            result = subprocess.run([sys.executable, "-B", "-S", "-m", "cpe", "archive",
                                     "--output", str(dest)], cwd=root, text=True,
                                    capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads((dest / "results.json").read_text())
            self.assertEqual(len(report["decisions"]), 18)
            self.assertEqual(report["aggregate"]["correct"], 8)
