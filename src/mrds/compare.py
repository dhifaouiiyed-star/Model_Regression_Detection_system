"""Diffing a candidate run against a baseline run, and the pass/warn/fail verdict."""

import math
from enum import Enum

from pydantic import BaseModel

from mrds.config import Thresholds
from mrds.schemas import Category
from mrds.scoring import CaseResult, RunSummary, summarize
from mrds.storage import RunRecord


class IncomparableRunsError(ValueError):
    """The two runs used incompatible golden datasets (different MAJOR version)."""


class Status(str, Enum):
    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"  # critical regression: blocks the merge


class MetricDelta(BaseModel):
    baseline: float | None
    candidate: float | None

    @property
    def delta(self) -> float | None:
        if self.baseline is None or self.candidate is None:
            return None
        return self.candidate - self.baseline


class CaseFlip(BaseModel):
    """One case whose outcome changed between runs, with both outputs side by side."""

    case_id: str
    expected_category: Category
    baseline: CaseResult
    candidate: CaseResult


class Verdict(BaseModel):
    status: Status
    reasons: list[str]


class Comparison(BaseModel):
    baseline_run_id: str
    candidate_run_id: str
    shared_cases: int
    only_in_baseline: list[str]
    only_in_candidate: list[str]
    infra_excluded: list[str] = []  # outage on either side: not compared
    baseline_summary: RunSummary   # recomputed on shared cases only
    candidate_summary: RunSummary
    strict_accuracy: MetricDelta
    lenient_accuracy: MetricDelta
    judge_mean: MetricDelta
    latency_p50_ms: MetricDelta
    latency_p95_ms: MetricDelta
    mean_total_tokens: MetricDelta
    per_category: dict[str, MetricDelta]
    regressions: list[CaseFlip]     # strict pass -> fail
    improvements: list[CaseFlip]    # strict fail -> pass
    summary_drops: list[CaseFlip]   # judge score fell by 2+ points while the category stayed correct
    mcnemar_p_value: float
    verdict: Verdict


def mcnemar_exact_p(regressions: int, improvements: int) -> float:
    """Two-sided exact McNemar test on the discordant pairs.

    Under 'no real change', each flipped case is equally likely to flip either
    way, so the number of regressions ~ Binomial(n=flips, p=0.5).
    Only flips carry information; cases that pass (or fail) in both runs don't.
    """
    n = regressions + improvements
    if n == 0:
        return 1.0
    k = min(regressions, improvements)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def _exceeds(drop: float | None, threshold: float) -> bool:
    # round away float noise so a drop of exactly the threshold does not trigger it
    return drop is not None and round(drop, 9) > threshold


def decide(c: "Comparison", thresholds: Thresholds) -> Verdict:
    reasons_fail: list[str] = []
    reasons_warn: list[str] = []

    acc = c.strict_accuracy
    drop = -acc.delta if acc.delta is not None else None
    msg = f"strict accuracy {acc.baseline:.1%} -> {acc.candidate:.1%}"
    if _exceeds(drop, thresholds.accuracy_critical):
        reasons_fail.append(f"{msg} (drop > {thresholds.accuracy_critical:.0%} critical threshold)")
    elif _exceeds(drop, thresholds.accuracy_warn):
        reasons_warn.append(f"{msg} (drop > {thresholds.accuracy_warn:.0%} warning threshold)")

    judge = c.judge_mean
    jdrop = -judge.delta if judge.delta is not None else None
    if jdrop is not None:
        jmsg = f"mean judge score {judge.baseline:.2f} -> {judge.candidate:.2f}"
        if _exceeds(jdrop, thresholds.judge_critical):
            reasons_fail.append(f"{jmsg} (drop > {thresholds.judge_critical} critical threshold)")
        elif _exceeds(jdrop, thresholds.judge_warn):
            reasons_warn.append(f"{jmsg} (drop > {thresholds.judge_warn} warning threshold)")

    for category, metric in c.per_category.items():
        cdrop = -metric.delta if metric.delta is not None else None
        if _exceeds(cdrop, thresholds.category_warn):
            reasons_warn.append(
                f"{category} accuracy {metric.baseline:.1%} -> {metric.candidate:.1%}"
            )

    if reasons_fail:
        return Verdict(status=Status.FAIL, reasons=reasons_fail + reasons_warn)
    if reasons_warn:
        return Verdict(status=Status.WARN, reasons=reasons_warn)
    return Verdict(status=Status.PASS, reasons=["no metric dropped beyond its threshold"])


def compare(
    baseline: RunRecord,
    baseline_results: list[CaseResult],
    candidate: RunRecord,
    candidate_results: list[CaseResult],
    thresholds: Thresholds,
) -> Comparison:
    if baseline.dataset_major != candidate.dataset_major:
        raise IncomparableRunsError(
            f"dataset {baseline.dataset_version} vs {candidate.dataset_version}: "
            "labels changed between major versions, scores are not comparable"
        )

    base_by_id = {r.case_id: r for r in baseline_results}
    cand_by_id = {r.case_id: r for r in candidate_results}
    common = base_by_id.keys() & cand_by_id.keys()
    # An outage on either side says nothing about the model: leave those cases out.
    infra_excluded = sorted(
        i for i in common if base_by_id[i].infra_error or cand_by_id[i].infra_error
    )
    shared = sorted(common - set(infra_excluded))
    if not shared:
        raise IncomparableRunsError("the two runs share no case IDs")

    base = [base_by_id[i] for i in shared]
    cand = [cand_by_id[i] for i in shared]
    bs, cs = summarize(base), summarize(cand)

    regressions, improvements, summary_drops = [], [], []
    for b, c in zip(base, cand):
        flip = CaseFlip(case_id=b.case_id, expected_category=b.expected_category, baseline=b, candidate=c)
        if b.strict_pass and not c.strict_pass:
            regressions.append(flip)
        elif not b.strict_pass and c.strict_pass:
            improvements.append(flip)
        elif (
            b.strict_pass and c.strict_pass
            and b.judge_score is not None and c.judge_score is not None
            and b.judge_score - c.judge_score >= 2
        ):
            summary_drops.append(flip)

    def md(attr: str) -> MetricDelta:
        return MetricDelta(baseline=getattr(bs, attr), candidate=getattr(cs, attr))

    comparison = Comparison(
        baseline_run_id=baseline.run_id,
        candidate_run_id=candidate.run_id,
        shared_cases=len(shared),
        only_in_baseline=sorted(base_by_id.keys() - cand_by_id.keys()),
        only_in_candidate=sorted(cand_by_id.keys() - base_by_id.keys()),
        infra_excluded=infra_excluded,
        baseline_summary=bs,
        candidate_summary=cs,
        strict_accuracy=md("strict_accuracy"),
        lenient_accuracy=md("lenient_accuracy"),
        judge_mean=md("judge_mean"),
        latency_p50_ms=md("latency_p50_ms"),
        latency_p95_ms=md("latency_p95_ms"),
        mean_total_tokens=md("mean_total_tokens"),
        per_category={
            cat: MetricDelta(baseline=bs.per_category.get(cat), candidate=cs.per_category.get(cat))
            for cat in sorted(bs.per_category.keys() | cs.per_category.keys())
        },
        regressions=regressions,
        improvements=improvements,
        summary_drops=summary_drops,
        mcnemar_p_value=mcnemar_exact_p(len(regressions), len(improvements)),
        verdict=Verdict(status=Status.PASS, reasons=[]),
    )
    comparison.verdict = decide(comparison, thresholds)
    return comparison
