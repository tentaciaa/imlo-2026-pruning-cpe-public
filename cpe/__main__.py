"""Archive-only CPE command-line interface."""

import argparse
from pathlib import Path

from .archive import load_archive
from .export import export_results
from .metrics import analyze


def main(argv=None):
    parser = argparse.ArgumentParser(description="Counterfactual Pruning Evaluator")
    commands = parser.add_subparsers(dest="command", required=True)
    archive = commands.add_parser("archive", help="analyze frozen allocation and branch records")
    default = Path(__file__).resolve().parents[1] / "research/original_method/ayni_karar_20261203"
    archive.add_argument("--archive", type=Path, default=default, help="archived experiment directory")
    archive.add_argument("--output", type=Path, required=True, help="new directory for CSV and JSON")
    args = parser.parse_args(argv)
    try:
        rows, costs = load_archive(args.archive)
        analysis = analyze(rows)
        destination = export_results(analysis, args.output, costs=costs, protected_dirs=(args.archive,))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"CPE: {exc}\n")
    summary = analysis["aggregate"]
    print(f"{summary['n']} decisions, {summary['correct']}/{summary['scored']} correct. {destination}")


if __name__ == "__main__":
    main()
