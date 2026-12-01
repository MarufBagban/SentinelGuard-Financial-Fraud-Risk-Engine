
from __future__ import annotations

import csv
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any


def _safe_float(value: Any) -> float | None:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _number(value: Any, default: float) -> float:
    """Convert a value to float without treating zero as missing."""
    result = _safe_float(value)
    return default if result is None else result


def _policy_row(
    name: str,
    row: dict[str, Any],
    rationale: str,
) -> dict[str, Any]:
    """Return a compact policy row from a threshold-search result."""
    keys = [
        "threshold",
        "precision",
        "recall",
        "f1",
        "false_positive_rate",
        "specificity",
        "flagged_rate",
        "cost",
        "normalized_cost",
        "tp",
        "fp",
        "tn",
        "fn",
    ]

    result: dict[str, Any] = {
        "policy": name,
        "status": "available",
        "rationale": rationale,
    }

    for key in keys:
        result[key] = row.get(key)

    return result


def _unavailable_policy(
    name: str,
    requirement: str,
) -> dict[str, Any]:
    """Explain when no threshold satisfies a policy requirement."""
    return {
        "policy": name,
        "status": "target_not_met",
        "rationale": requirement,
        "threshold": None,
        "precision": None,
        "recall": None,
        "f1": None,
        "false_positive_rate": None,
        "specificity": None,
        "flagged_rate": None,
        "cost": None,
        "normalized_cost": None,
        "tp": None,
        "fp": None,
        "tn": None,
        "fn": None,
    }


def _min_by(
    rows: Iterable[dict[str, Any]],
    key_fn,
) -> dict[str, Any] | None:
    rows = list(rows)
    return min(rows, key=key_fn) if rows else None


def _max_by(
    rows: Iterable[dict[str, Any]],
    key_fn,
) -> dict[str, Any] | None:
    rows = list(rows)
    return max(rows, key=key_fn) if rows else None


def build_threshold_policy_candidates(
    threshold_results: list[dict[str, Any]],
    *,
    target_recall: float = 0.80,
    target_false_positive_rate: float = 0.05,
    target_precision: float = 0.70,
    max_review_rate: float = 0.10,
) -> list[dict[str, Any]]:
    """Build analyst-friendly threshold policy candidates."""

    if not threshold_results:
        return []

    rows = [dict(row) for row in threshold_results]
    candidates: list[dict[str, Any]] = []

    def add(
        name: str,
        row: dict[str, Any] | None,
        rationale: str,
        requirement: str,
    ) -> None:
        if row is None:
            candidates.append(
                _unavailable_policy(name, requirement)
            )
        else:
            candidates.append(
                _policy_row(name, row, rationale)
            )

    # 1. Cost-optimized policy.
    cost_optimized = _min_by(
        rows,
        lambda r: (
            _number(r.get("cost"), float("inf")),
            -_number(r.get("recall"), 0.0),
            -_number(r.get("precision"), 0.0),
        ),
    )

    add(
        "cost_optimized",
        cost_optimized,
        "Minimizes expected business cost using configured "
        "false-positive and false-negative costs.",
        "No valid threshold was available for cost optimization.",
    )

    # 2. Balanced F1 policy.
    balanced_f1 = _max_by(
        rows,
        lambda r: (
            _number(r.get("f1"), 0.0),
            -_number(r.get("cost"), float("inf")),
        ),
    )

    add(
        "balanced_f1",
        balanced_f1,
        "Maximizes F1 to balance precision and recall.",
        "No valid threshold was available for F1 optimization.",
    )

    # 3. High-recall policy.
    high_recall_pool = [
        r for r in rows
        if _number(r.get("recall"), -1.0) > target_recall
    ]

    high_recall = _min_by(
        high_recall_pool,
        lambda r: (
            _number(r.get("cost"), float("inf")),
            _number(r.get("flagged_rate"), 1.0),
            -_number(r.get("precision"), 0.0),
        ),
    )

    add(
        "high_recall",
        high_recall,
        f"Achieves recall greater than {target_recall:.0%} "
        "while minimizing cost.",
        f"No tested threshold achieved recall greater than "
        f"{target_recall:.0%}.",
    )

    # 4. High-precision policy.
    high_precision_pool = [
        r for r in rows
        if _number(r.get("precision"), -1.0) >= target_precision
    ]

    high_precision = _max_by(
        high_precision_pool,
        lambda r: (
            _number(r.get("recall"), 0.0),
            -_number(r.get("flagged_rate"), 1.0),
        ),
    )

    add(
        "high_precision",
        high_precision,
        f"Maintains precision of at least {target_precision:.0%} "
        "while preserving as much recall as possible.",
        f"No tested threshold achieved precision of at least "
        f"{target_precision:.0%}.",
    )

    # 5. Review-capacity policy.
    review_capacity_pool = [
        r for r in rows
        if _number(r.get("flagged_rate"), float("inf"))
        <= max_review_rate
    ]

    review_capacity = _min_by(
        review_capacity_pool,
        lambda r: (
            _number(r.get("cost"), float("inf")),
            -_number(r.get("recall"), 0.0),
        ),
    )

    add(
        "review_capacity",
        review_capacity,
        f"Keeps the flagged/review rate at or below "
        f"{max_review_rate:.0%}.",
        f"No tested threshold kept the flagged rate at or below "
        f"{max_review_rate:.0%}.",
    )

    # 6. Target-compliant policy.
    # Both project requirements must be satisfied simultaneously.
    target_compliant_pool = [
        r for r in rows
        if (
            _number(r.get("recall"), -1.0) > target_recall
            and
            _number(
                r.get("false_positive_rate"), float("inf")
            ) < target_false_positive_rate
        )
    ]

    target_compliant = _min_by(
        target_compliant_pool,
        lambda r: (
            _number(r.get("cost"), float("inf")),
            _number(r.get("flagged_rate"), 1.0),
            -_number(r.get("precision"), 0.0),
        ),
    )

    add(
        "target_compliant",
        target_compliant,
        f"Meets both project targets: recall greater than "
        f"{target_recall:.0%} and false positive rate below "
        f"{target_false_positive_rate:.0%}.",
        f"No tested threshold simultaneously achieved recall "
        f"greater than {target_recall:.0%} and false positive "
        f"rate below {target_false_positive_rate:.0%}.",
    )

    return candidates


def build_threshold_policy_summary(
    threshold_results: list[dict[str, Any]],
    best_threshold: dict[str, Any],
    *,
    cost_false_positive: float,
    cost_false_negative: float,
    target_recall: float = 0.80,
    target_false_positive_rate: float = 0.05,
    target_precision: float = 0.70,
    max_review_rate: float = 0.10,
) -> dict[str, Any]:
    """Create a serializable threshold-policy summary."""

    candidates = build_threshold_policy_candidates(
        threshold_results,
        target_recall=target_recall,
        target_false_positive_rate=target_false_positive_rate,
        target_precision=target_precision,
        max_review_rate=max_review_rate,
    )

    target_policy = next(
        (
            row for row in candidates
            if row["policy"] == "target_compliant"
        ),
        None,
    )

    target_met = (
        target_policy is not None
        and target_policy["status"] == "available"
    )

    recommended_policy = (
        "target_compliant" if target_met else "cost_optimized"
    )

    recommendation_rationale = (
        "A threshold satisfying both project performance targets "
        "was found."
        if target_met
        else
        "No threshold satisfied both project targets. "
        "Cost-optimized policy is provided as a fallback, "
        "not as a claim that project targets were achieved."
    )

    return {
        "purpose": "Threshold policy candidates for fraud-risk review.",
        "recommended_policy": recommended_policy,
        "recommendation_rationale": recommendation_rationale,
        "target_compliance_status": (
            "achieved_on_threshold_search_data"
            if target_met
            else "target_not_met"
        ),
        "selected_threshold": best_threshold,
        "project_targets": {
            "fraud_recall": f"> {target_recall:.0%}",
            "false_positive_rate": (
                f"< {target_false_positive_rate:.0%}"
            ),
            "inference_latency": "< 100 ms",
        },
        "analyst_policy_settings": {
            "target_precision": target_precision,
            "maximum_review_rate": max_review_rate,
        },
        "cost_assumptions": {
            "false_positive_cost": float(cost_false_positive),
            "false_negative_cost": float(cost_false_negative),
            "interpretation": (
                "A false negative is configured as more expensive "
                "because missing fraud is usually more costly than "
                "reviewing a legitimate transaction."
            ),
        },
        "policy_candidates": candidates,
        "notes": [
            "These policies are decision-support artifacts, not "
            "automatic approval rules.",
            "A target_not_met status means no tested threshold "
            "satisfied that policy requirement.",
            "The recommended fallback policy is not guaranteed "
            "to meet every project performance target.",
            "Thresholds should be reviewed with business, compliance, "
            "and operations stakeholders before deployment.",
            "The demo dataset is synthetic; threshold values should "
            "not be reused for real banking data without validation.",
            "Target compliance is assessed on the supplied threshold "
            "search data, normally validation data. It does not "
            "establish performance on unseen test data.",
        ],
    }


def save_threshold_policy_artifacts(
    threshold_results: list[dict[str, Any]],
    best_threshold: dict[str, Any],
    *,
    metrics_dir: str | Path,
    cost_false_positive: float,
    cost_false_negative: float,
    target_recall: float = 0.80,
    target_false_positive_rate: float = 0.05,
    target_precision: float = 0.70,
    max_review_rate: float = 0.10,
) -> dict[str, Path]:
    """Save JSON, CSV, and Markdown threshold-policy artifacts."""

    metrics_path = Path(metrics_dir)
    metrics_path.mkdir(parents=True, exist_ok=True)

    summary = build_threshold_policy_summary(
        threshold_results,
        best_threshold,
        cost_false_positive=cost_false_positive,
        cost_false_negative=cost_false_negative,
        target_recall=target_recall,
        target_false_positive_rate=target_false_positive_rate,
        target_precision=target_precision,
        max_review_rate=max_review_rate,
    )

    json_path = metrics_path / "threshold_policy.json"
    csv_path = metrics_path / "threshold_policy.csv"
    md_path = metrics_path / "threshold_policy.md"

    json_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    candidates = summary["policy_candidates"]

    if candidates:
        fieldnames = list(candidates[0].keys())

        with csv_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(candidates)
    else:
        csv_path.write_text(
            "policy,status,rationale\n",
            encoding="utf-8",
        )

    md_path.write_text(
        _render_markdown_policy(summary),
        encoding="utf-8",
    )

    return {
        "json": json_path,
        "csv": csv_path,
        "markdown": md_path,
    }


def _format_rate(value: Any) -> str:
    number = _safe_float(value)
    return "n/a" if number is None else f"{number:.3f}"


def _render_markdown_policy(summary: dict[str, Any]) -> str:
    candidates = summary.get("policy_candidates", [])
    cost = summary.get("cost_assumptions", {})
    targets = summary.get("project_targets", {})

    lines = [
        "# Fraud Threshold Policy",
        "",
        "This file summarizes candidate decision thresholds "
        "for fraud-risk review.",
        "",
        "## Recommendation",
        "",
        f"- Recommended policy: `{summary.get('recommended_policy')}`",
        f"- Status: `{summary.get('target_compliance_status')}`",
        f"- Rationale: {summary.get('recommendation_rationale')}",
        "",
        "## Cost assumptions",
        "",
        f"- False-positive cost: `{cost.get('false_positive_cost')}`",
        f"- False-negative cost: `{cost.get('false_negative_cost')}`",
        f"- Interpretation: {cost.get('interpretation')}",
        "",
        "## Policy candidates",
        "",
        "| Policy | Status | Threshold | Precision | Recall | FPR | "
        "Flagged rate | Cost | Rationale |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]

    for row in candidates:
        rationale = str(row.get("rationale", "")).replace("|", "/")

        lines.append(
            (
                "| {policy} | {status} | {threshold} | {precision} | "
                "{recall} | {fpr} | {flagged} | {cost} | {rationale} |"
            ).format(
                policy=row.get("policy", "n/a"),
                status=row.get("status", "n/a"),
                threshold=_format_rate(row.get("threshold")),
                precision=_format_rate(row.get("precision")),
                recall=_format_rate(row.get("recall")),
                fpr=_format_rate(row.get("false_positive_rate")),
                flagged=_format_rate(row.get("flagged_rate")),
                cost=_format_rate(row.get("cost")),
                rationale=rationale,
            )
        )

    lines.extend(
        [
            "",
            "## Project performance targets",
            "",
            f"- Fraud recall: `{targets.get('fraud_recall', 'n/a')}`",
            f"- False positive rate: "
            f"`{targets.get('false_positive_rate', 'n/a')}`",
            f"- Inference latency: "
            f"`{targets.get('inference_latency', 'n/a')}`",
            "",
            "These are target requirements, not confirmed achievements.",
            "",
            "## Notes",
            "",
        ]
    )

    for note in summary.get("notes", []):
        lines.append(f"- {note}")

    lines.append("")
    return "\n".join(lines)
