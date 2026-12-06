"""Non-overwriting CSV and strict JSON export for CPE results."""

import csv
import io
import json
from pathlib import Path


_PROJECT = Path(__file__).resolve().parents[1]
_ARCHIVES = tuple(_PROJECT / name for name in ("research", "results", "experiments", "data"))


def _csv(rows):
    fields = dict.fromkeys(key for row in rows for key in row)
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        writer.writerow({k: json.dumps(v, ensure_ascii=False, allow_nan=False)
                         if isinstance(v, (list, tuple, dict)) else v for k, v in row.items()})
    return stream.getvalue()


def export_results(analysis, output, *, costs=None, protected_dirs=()):
    """Write a new directory. JSON preserves nulls, nested costs and optional metadata."""
    dest = Path(output).resolve()
    for directory in (*_ARCHIVES, *protected_dirs):
        source = Path(directory).resolve()
        if dest == source or source in dest.parents:
            raise ValueError(f"output would be inside a protected archive: {source}")

    report = dict(analysis, costs=costs)
    files = {"results.json": json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"}
    for stem in ("decisions", "decision_summary", "decision_loo"):
        files[stem + ".csv"] = _csv(analysis[stem])
    files["aggregate.csv"] = _csv([analysis["aggregate"]])
    if costs is not None:
        files["costs.csv"] = _csv([dict(component=key, record=value)
                                  for key, value in costs.items() if key != "per_decision"])
        if "per_decision" in costs:
            files["decision_costs.csv"] = _csv(costs["per_decision"])

    dest.mkdir(parents=True, exist_ok=False)
    created = []
    try:
        for name, content in files.items():
            path = dest / name
            with path.open("x", encoding="utf-8", newline="") as stream:
                created.append(path)
                stream.write(content)
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        if not any(dest.iterdir()):
            dest.rmdir()
        raise
    return dest
