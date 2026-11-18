"""Slow-drift detection over the history of approved runs.

Why separate from per-run comparison: each PR is compared with the latest
approved baseline, and that baseline moves every time a run is approved. A
model losing 1% per release passes every per-run check while sliding 7% in
seven releases. Drift looks at the trend of approved runs instead.

Decisions:
- Only APPROVED runs count. PR experiments would drag the average around;
  approved runs are what actually shipped.
- Only runs on the same dataset MAJOR version and the same judge version as
  the latest approved run. Averages across label or judge changes are meaningless.
- Two signals on the moving average (MA) of the last `window` runs:
  1. window vs previous window: catches a recent slide (needs 2 x window runs);
  2. absolute floor: catches a level that is simply too low (needs 1 window).
"""

import statistics
from enum import Enum

from pydantic import BaseModel

from mrds.config import DriftSettings
from mrds.storage import RunRecord


class DriftStatus(str, Enum):
    OK = "ok"
    DRIFT = "drift"
    INSUFFICIENT_DATA = "insufficient_data"


class DriftResult(BaseModel):
    status: DriftStatus
    reasons: list[str]
    window: int
    runs_considered: int
    dataset_major: str | None = None
    judge_version: str | None = None
    current_accuracy_ma: float | None = None
    previous_accuracy_ma: float | None = None
    current_judge_ma: float | None = None
    previous_judge_ma: float | None = None
    window_run_ids: list[str] = []
    accuracy_ma_series: list[tuple[str, float]] = []   # (run_id, MA ending at that run)


def moving_average(values: list[float], window: int) -> list[float]:
    return [statistics.fmean(values[i - window + 1:i + 1]) for i in range(window - 1, len(values))]


def comparable_history(runs: list[RunRecord]) -> list[RunRecord]:
    """Approved runs comparable with the latest approved run, oldest first."""
    approved = sorted((r for r in runs if r.approved), key=lambda r: r.started_at)
    if not approved:
        return []
    latest = approved[-1]
    return [
        r for r in approved
        if r.dataset_major == latest.dataset_major and r.judge_version == latest.judge_version
    ]


def detect_drift(runs: list[RunRecord], settings: DriftSettings) -> DriftResult:
    history = comparable_history(runs)
    w = settings.window
    base = DriftResult(
        status=DriftStatus.INSUFFICIENT_DATA, reasons=[], window=w, runs_considered=len(history),
        dataset_major=history[-1].dataset_major if history else None,
        judge_version=history[-1].judge_version if history else None,
    )
    if len(history) < w:
        base.reasons = [f"{len(history)} comparable approved runs, need {w} for a moving average"]
        return base

    acc = [r.summary.strict_accuracy for r in history]
    ma = moving_average(acc, w)
    base.accuracy_ma_series = [(history[i + w - 1].run_id, v) for i, v in enumerate(ma)]
    base.current_accuracy_ma = ma[-1]
    base.window_run_ids = [r.run_id for r in history[-w:]]

    alarms: list[str] = []
    notes: list[str] = []
    floor = settings.min_strict_accuracy
    if floor is not None and round(ma[-1], 9) < floor:
        alarms.append(f"{w}-run average strict accuracy {ma[-1]:.1%} is below the {floor:.0%} floor")

    if len(history) >= 2 * w:
        prev = history[-2 * w:-w]
        cur = history[-w:]
        prev_acc = statistics.fmean(r.summary.strict_accuracy for r in prev)
        base.previous_accuracy_ma = prev_acc
        if round(prev_acc - ma[-1], 9) > settings.accuracy_drop:
            alarms.append(
                f"{w}-run average strict accuracy slid {prev_acc:.1%} -> {ma[-1]:.1%} "
                f"(more than {settings.accuracy_drop:.0%}) without any single run alerting"
            )
        if all(r.summary.judge_mean is not None for r in prev + cur):
            pj = statistics.fmean(r.summary.judge_mean for r in prev)
            cj = statistics.fmean(r.summary.judge_mean for r in cur)
            base.previous_judge_ma, base.current_judge_ma = pj, cj
            if round(pj - cj, 9) > settings.judge_drop:
                alarms.append(f"{w}-run average judge score slid {pj:.2f} -> {cj:.2f}")
    else:
        notes.append(f"window-vs-window check needs {2 * w} runs, have {len(history)}")

    base.status = DriftStatus.DRIFT if alarms else DriftStatus.OK
    base.reasons = alarms + notes if alarms or notes else ["moving averages are stable"]
    return base
