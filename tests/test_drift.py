from datetime import datetime, timedelta, timezone

from helpers import make_results, make_run
from mrds.config import DriftSettings
from mrds.drift import DriftStatus, detect_drift, moving_average

T0 = datetime(2026, 11, 1, tzinfo=timezone.utc)
S = DriftSettings(window=7, accuracy_drop=0.02, judge_drop=0.15, min_strict_accuracy=0.80)


def history(accuracies, approved=True, dataset="1.0.0", judge=4, start=0):
    """One run per accuracy value (100 cases each), one hour apart."""
    runs = []
    for i, acc in enumerate(accuracies):
        n_fail = round((1 - acc) * 100)
        res = make_results(100, failing=set(range(n_fail)), judge=judge)
        runs.append(make_run(f"r{start + i:03d}", res, dataset_version=dataset,
                             started=T0 + timedelta(hours=start + i), approved=approved))
    return runs


def test_moving_average():
    assert moving_average([1, 2, 3, 4], 2) == [1.5, 2.5, 3.5]


def test_insufficient_data():
    d = detect_drift(history([0.9] * 6), S)
    assert d.status is DriftStatus.INSUFFICIENT_DATA


def test_flat_history_is_ok():
    d = detect_drift(history([0.90, 0.91, 0.90, 0.89, 0.90, 0.91, 0.90] * 2), S)
    assert d.status is DriftStatus.OK


def test_slow_slide_is_detected_although_no_single_step_is_big():
    accs = [0.92 - 0.005 * i for i in range(14)]   # 0.5 points per run, never a 3% jump
    assert max(a - b for a, b in zip(accs, accs[1:])) < 0.03
    d = detect_drift(history(accs), S)
    assert d.status is DriftStatus.DRIFT
    assert any("slid" in r for r in d.reasons)


def test_single_dip_does_not_trigger():
    accs = [0.90] * 13 + [0.84]   # one bad run moves a 7-run average by < 1 point
    d = detect_drift(history(accs), S)
    assert d.status is DriftStatus.OK


def test_floor_triggers_with_a_single_window():
    d = detect_drift(history([0.78] * 7), S)
    assert d.status is DriftStatus.DRIFT
    assert any("floor" in r for r in d.reasons)


def test_unapproved_runs_are_ignored():
    good = history([0.90] * 14)
    bad_experiments = history([0.50] * 10, approved=False, start=100)
    assert detect_drift(good + bad_experiments, S).status is DriftStatus.OK


def test_only_latest_dataset_major_and_judge_version_count():
    old = history([0.95] * 7, dataset="1.0.0")
    new = history([0.85] * 7, dataset="2.0.0", start=50)
    d = detect_drift(old + new, S)
    assert d.dataset_major == "2"
    assert d.runs_considered == 7
    assert d.status is DriftStatus.OK  # no window-vs-window across the label change


def test_judge_slide_detected():
    runs = history([0.90] * 7, judge=5) + history([0.90] * 7, judge=4, start=7)
    d = detect_drift(runs, S)
    assert d.status is DriftStatus.DRIFT
    assert any("judge" in r for r in d.reasons)
