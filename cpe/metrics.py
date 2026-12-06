"""Two-candidate Stage 2 decision metrics for a common validation loss (lower is better)."""

from math import fsum, isfinite
from statistics import mean


_FIELDS = ("L_full", "L_omit_A", "L_omit_B", "O_A", "O_B", "R", "O_oracle",
           "O_selected", "G_rule", "G_oracle", "absolute_choice_difference", "correct",
           "regret", "fraction")
FULL_FIELDS = ("L_full", "O_A", "O_B", "R", "O_oracle", "O_selected")
_ROW_FIELDS = (*_FIELDS, "oracle_choice")
_PANEL_INPUTS = {
    "n": ("decision_id",), "scored": ("correct",), "accuracy": ("correct",),
    "sum_G": ("G_rule",), "sum_g": ("G_oracle",), "mean_G": ("G_rule",),
    "mean_g": ("G_oracle",), "mean_regret": ("regret",), "mean_ratio": ("fraction",),
    "ratio_of_sums": ("G_rule", "G_oracle"),
    "decision_loo": ("decision_id", "correct", "G_rule", "G_oracle", "regret", "fraction"),
}
_BRANCHES = ("full", "omit_A", "omit_B")


def plan_metrics(metrics=None, branch_order=_BRANCHES):
    """Resolve metric names and their row inputs before any backend or selection callback."""
    if len(branch_order) != 3 or set(branch_order) != set(_BRANCHES):
        raise ValueError("branch_order must permute full, omit_A and omit_B")
    requested = None
    if metrics is not None:
        if isinstance(metrics, str):
            metrics = (metrics,)
        try:
            requested = list(metrics)
        except TypeError as exc:
            raise ValueError("metrics must contain public metric names") from exc
        if not requested:
            raise ValueError("empty metric selection")
        for name in requested:
            if not isinstance(name, str) or (name not in _ROW_FIELDS and name not in _PANEL_INPUTS):
                raise ValueError(f"unknown metric {name!r}")
    full_names = [name for name in requested or () if name in FULL_FIELDS]
    keep_full = requested is None or bool(full_names)
    if requested is None:
        reason = "default complete evaluation"
    elif full_names:
        reason = "Full required by " + ", ".join(full_names)
    else:
        reason = "all requested metrics depend only on the omission branches"
    inputs = dict.fromkeys(field for name in (requested or _ROW_FIELDS)
                           for field in _PANEL_INPUTS.get(name, (name,)))
    return dict(requested_metrics=requested, row_dependencies=list(inputs),
                planned_branches=[b for b in branch_order if keep_full or b != "full"],
                full_reason=reason)


def _endpoint(value):
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise ValueError("branch means must be finite numbers")
    try:
        converted = float(value)
    except OverflowError as exc:
        raise ValueError("branch mean exceeds floating-point range") from exc
    if not isfinite(converted):
        raise ValueError("branch means must be finite numbers")
    if converted != value:
        raise ValueError("integer branch mean is not exactly representable as a float")
    return converted


def relative_metrics(selected, omit_a, omit_b):
    """Evaluate the precommitted choice using only the two omission endpoints."""
    if selected not in ("A", "B"):
        raise ValueError("selected must be 'A' or 'B'")
    omit_a, omit_b = _endpoint(omit_a), _endpoint(omit_b)
    gap = abs(omit_a - omit_b)
    if not isfinite(gap):
        raise ValueError("endpoint gap exceeds floating-point range")
    opportunity = gap / 2
    if gap != 2 * opportunity:
        raise ValueError("nonzero endpoint half-gap is not representable as a float")
    best = "tie" if omit_a == omit_b else ("A" if omit_a < omit_b else "B")
    optimal = selected == best or best == "tie"
    gain = opportunity if optimal else -opportunity
    return dict(L_full=None, L_omit_A=omit_a, L_omit_B=omit_b, O_A=None, O_B=None,
                R=None, O_oracle=None, O_selected=None, G_rule=gain,
                G_oracle=opportunity, absolute_choice_difference=gap,
                oracle_choice=best, correct=int(optimal) if gap else None,
                regret=0.0 if optimal else gap, fraction=gain/opportunity if gap else None)


def decision_metrics(selected, full, omit_a, omit_b):
    """Return the complete three-branch quantities, including Full-relative costs."""
    full = _endpoint(full)
    result = relative_metrics(selected, omit_a, omit_b)
    a, b = result["L_omit_A"] - full, result["L_omit_B"] - full
    if not all(isfinite(v) for v in (a, b)):
        raise ValueError("omission cost exceeds floating-point range")
    result.update(L_full=full, O_A=a, O_B=b, R=mean((a, b)), O_oracle=min(a, b),
                  O_selected=a if selected == "A" else b)
    return result


def _aggregate(rows):
    n = len(rows)
    try:
        # sum_g bounds every partial signed gain sum in magnitude.
        opportunity = fsum(r["G_oracle"] for r in rows)
        gain = fsum(r["G_rule"] for r in rows)
    except OverflowError as exc:
        raise ValueError("aggregate gain total exceeds floating-point range") from exc
    scored = [r for r in rows if r["correct"] is not None]
    correct = sum(r["correct"] for r in scored)
    return dict(n=n, scored=len(scored), correct=correct,
                accuracy=correct/len(scored) if scored else None,
                sum_G=gain, sum_g=opportunity,
                mean_G=gain/n if n else None, mean_g=opportunity/n if n else None,
                mean_regret=mean(r["regret"] for r in rows) if n else None,
                mean_ratio=mean(r["fraction"] for r in scored) if scored else None,
                ratio_of_sums=gain/opportunity if opportunity else None)


def _check_branches(row, key, planned):
    branches = row["branches"]
    if not isinstance(branches, dict) or set(branches) != set(planned):
        raise ValueError(f"{key}: branch records disagree with execution")
    for name, branch in branches.items():
        if not isinstance(branch, dict) or "mean_ce" not in branch:
            raise ValueError(f"{key}: missing {name} mean_ce")
        if _endpoint(branch["mean_ce"]) != row.get("L_" + name):
            raise ValueError(f"{key}: inconsistent {name} endpoint")


def _planned_full(row, key):
    """Permit absent Full only in a row with a consistent frozen and executed plan."""
    if "plan" not in row:
        if "executed_branches" in row:
            raise ValueError(f"{key}: missing predecision plan")
        if "branches" in row:
            _check_branches(row, key, _BRANCHES)
        return True  # Legacy records always require Full.
    plan = row["plan"]
    if not isinstance(plan, dict) or "requested_metrics" not in plan:
        raise ValueError(f"{key}: missing metric request in plan")
    planned = plan.get("planned_branches")
    if not isinstance(planned, list) or planned != row.get("executed_branches"):
        raise ValueError(f"{key}: planned and executed branches must agree")
    required = plan_metrics(plan["requested_metrics"])
    if any(name not in _BRANCHES for name in planned) or sorted(planned) != sorted(required["planned_branches"]):
        raise ValueError(f"{key}: branch plan conflicts with requested metrics")
    if "branches" in row:
        _check_branches(row, key, planned)
    if plan.get("full_reason") != required["full_reason"]:
        raise ValueError(f"{key}: inconsistent Full rationale")
    if required["row_dependencies"] != plan.get("row_dependencies"):
        raise ValueError(f"{key}: inconsistent row dependencies")
    return "full" in planned


def analyze(rows, *, metrics=None):
    """Summarize every decision at unit weight, using shared fields for mixed panels.

    An explicit metric request checks availability across the entire panel.
    Reports include all supported shared summaries regardless of that request.
    """
    request = plan_metrics(metrics)["requested_metrics"]
    missing_full = []
    records = []
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("decision rows must be dictionaries")
        key = row.get("decision_id")
        if not isinstance(key, str) or not key.strip() or key in seen:
            raise ValueError("decision_id must be a unique nonempty string")
        seen.add(key)
        try:
            selected, a, b = row["selected"], row["L_omit_A"], row["L_omit_B"]
            if _planned_full(row, key):
                computed = decision_metrics(selected, row["L_full"], a, b)
            else:
                missing_full.append(key)
                computed = relative_metrics(selected, a, b)
        except KeyError as exc:
            raise ValueError(f"{key}: missing {exc.args[0]}") from exc
        for name, value in computed.items():
            if name in row and row[name] != value:
                raise ValueError(f"{key}: inconsistent {name}")
        records.append({**row, **computed})
    if not records:
        raise ValueError("at least one decision is required")
    full_requested = [name for name in request or () if name in FULL_FIELDS]
    if missing_full and full_requested:
        raise ValueError(f"{', '.join(full_requested)} requires Full for decisions: {', '.join(missing_full)}")
    aggregate = _aggregate(records)
    summary = []
    for field in _FIELDS:
        if missing_full and field in FULL_FIELDS:
            continue
        values = [r[field] for r in records if r[field] is not None]
        if values:
            ordered = sorted(values)
            middle = len(ordered) // 2
            midpoint = ordered[middle] if len(ordered) % 2 else float(mean(ordered[middle-1:middle+1]))
            summary.append(dict(group="tümü", field=field, n=len(values), mean=mean(values),
                                median=midpoint, minimum=min(values), maximum=max(values),
                                positive=sum(v > 0 for v in values), negative=sum(v < 0 for v in values),
                                zero=values.count(0), ratio_of_sums=aggregate["ratio_of_sums"]))
    loo = []
    for i, row in enumerate(records):
        subset = _aggregate(records[:i] + records[i+1:])
        loo.append(dict(excluded=row["decision_id"], **{k: subset[k] for k in (
            "n", "correct", "mean_G", "mean_g", "mean_regret", "mean_ratio", "ratio_of_sums")}))
    report = dict(decisions=records, decision_summary=summary, aggregate=aggregate, decision_loo=loo)
    if missing_full:
        report["analysis_scope"] = dict(decision_count=len(records), missing_full=missing_full,
                                        unavailable_summary_fields=list(FULL_FIELDS))
    return report
