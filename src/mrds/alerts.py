"""Channel-independent alert content, plus the policy for when to send.

Slack and email render the same Alert, so both channels always say the same thing.
"""

from enum import Enum

from pydantic import BaseModel

from mrds.compare import Comparison
from mrds.drift import DriftResult, DriftStatus
from mrds.storage import RunRecord


class AlertKind(str, Enum):
    RUN = "run"      # per-run verdict against the baseline
    DRIFT = "drift"  # slow drift over approved runs


class Alert(BaseModel):
    kind: AlertKind
    status: str              # pass | warn | fail | baseline | drift
    title: str               # "FAIL: prompt v2 on llama3.2:3b"
    headline: str            # "3 regressions detected, accuracy dropped from 94.0% to 89.0%"
    details: list[str]       # verdict/drift reasons
    facts: list[tuple[str, str]]
    top_cases: list[str]     # "gc-0012 expected billing: billing -> general"
    report_url: str | None = None


STATUS_EMOJI = {"pass": ":white_check_mark:", "warn": ":warning:", "fail": ":rotating_light:",
                "baseline": ":information_source:", "drift": ":chart_with_downwards_trend:"}


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def run_headline(run: RunRecord, comparison: Comparison | None) -> str:
    if comparison is None:
        return f"First run: strict accuracy {run.summary.strict_accuracy:.1%} (no baseline to compare)"
    acc = comparison.strict_accuracy
    n_reg = len(comparison.regressions)
    if acc.delta is not None and acc.delta < 0:
        move = f"accuracy dropped from {acc.baseline:.1%} to {acc.candidate:.1%}"
    elif acc.delta is not None and acc.delta > 0:
        move = f"accuracy rose from {acc.baseline:.1%} to {acc.candidate:.1%}"
    else:
        move = f"accuracy unchanged at {acc.candidate:.1%}"
    lead = f"{_plural(n_reg, 'regression')} detected" if n_reg else "No regressions"
    return f"{lead}, {move}"


def build_run_alert(run: RunRecord, comparison: Comparison | None, report_url: str | None) -> Alert:
    status = comparison.verdict.status.value if comparison else "baseline"
    facts = [
        ("Prompt", f"{run.prompt_version} ({run.prompt_hash[:8]})"),
        ("Model", run.model),
        ("Dataset", run.dataset_version),
        ("Branch", run.git_branch or "?"),
    ]
    top_cases: list[str] = []
    if comparison:
        facts.append(("Baseline", comparison.baseline_run_id))
        if comparison.judge_mean.delta is not None:
            facts.append(("Judge", f"{comparison.judge_mean.baseline:.2f} -> {comparison.judge_mean.candidate:.2f}"))
        for flip in comparison.regressions[:3]:
            old = flip.baseline.predicted_category.value if flip.baseline.predicted_category else "?"
            new = flip.candidate.predicted_category.value if flip.candidate.predicted_category else "error"
            top_cases.append(f"{flip.case_id} expected {flip.expected_category.value}: {old} -> {new}")
        if len(comparison.regressions) > 3:
            top_cases.append(f"... and {len(comparison.regressions) - 3} more in the report")
    return Alert(
        kind=AlertKind.RUN,
        status=status,
        title=f"{status.upper()}: prompt {run.prompt_version} on {run.model}",
        headline=run_headline(run, comparison),
        details=comparison.verdict.reasons if comparison else [],
        facts=facts,
        top_cases=top_cases,
        report_url=report_url,
    )


def build_drift_alert(drift: DriftResult, report_url: str | None) -> Alert:
    return Alert(
        kind=AlertKind.DRIFT,
        status="drift",
        title="SLOW DRIFT: quality is sliding across approved runs",
        headline=(
            f"{drift.window}-run average strict accuracy is {drift.current_accuracy_ma:.1%}"
            + (f" (was {drift.previous_accuracy_ma:.1%})" if drift.previous_accuracy_ma is not None else "")
        ),
        details=drift.reasons,
        facts=[("Window", f"{drift.window} runs"), ("Approved runs", str(drift.runs_considered)),
               ("Dataset", f"{drift.dataset_major}.x"), ("Judge", drift.judge_version or "off")],
        top_cases=[],
        report_url=report_url,
    )


def should_alert_run(comparison: Comparison | None, notify_on: list[str]) -> bool:
    """Alert fatigue: by default only warn/fail alert. A first run never alerts."""
    if comparison is None:
        return False
    return comparison.verdict.status.value in notify_on


def should_alert_drift(drift: DriftResult | None) -> bool:
    return drift is not None and drift.status is DriftStatus.DRIFT
