"""Per-case results and the run-level summary computed from them.

Pass definition: a case PASSES when the predicted category is correct (strict).
A malformed or missing answer is a FAIL, not excluded: the user would still
have received a bad answer. An INFRASTRUCTURE error (Ollama unreachable after
all retries) says nothing about the model: such cases are excluded from every
score and comparison, and the CLI refuses to treat the run as reliable. The judge score is tracked as a separate dimension
with its own thresholds, because it is noisier than an exact category match and
mixing it into pass/fail would inflate regression counts.
"""

import math
import statistics

from pydantic import BaseModel

from mrds.schemas import Category


class CaseResult(BaseModel):
    case_id: str
    expected_category: Category
    predicted_category: Category | None = None
    predicted_summary: str | None = None
    raw_output: str | None = None
    error: str | None = None
    infra_error: bool = False   # network/server failure after retries, not a model failure
    strict_pass: bool = False
    lenient_pass: bool = False
    judge_score: int | None = None
    judge_reason: str | None = None
    judge_error: str | None = None
    latency_ms: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None

    @property
    def total_tokens(self) -> int | None:
        if self.prompt_tokens is None or self.completion_tokens is None:
            return None
        return self.prompt_tokens + self.completion_tokens


class RunSummary(BaseModel):
    n_cases: int                 # all cases in the run
    n_errors: int                # model errors (bad output), counted as failures
    n_infra_errors: int = 0      # excluded from every score below
    strict_accuracy: float
    lenient_accuracy: float
    per_category: dict[str, float]          # strict accuracy per expected category
    per_category_counts: dict[str, int]
    judge_mean: float | None = None
    judge_count: int = 0
    judge_errors: int = 0
    latency_p50_ms: float | None = None
    latency_p95_ms: float | None = None
    mean_total_tokens: float | None = None
    total_tokens: int | None = None


def percentile(values: list[float], pct: float) -> float | None:
    """Nearest-rank percentile (pct in 0-100)."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


def summarize(results: list[CaseResult]) -> RunSummary:
    if not results:
        raise ValueError("cannot summarize an empty run")
    total = len(results)
    n_infra = sum(r.infra_error for r in results)
    results = [r for r in results if not r.infra_error]
    n = len(results) or 1  # avoid dividing by zero when every case hit an outage

    per_cat_total: dict[str, int] = {}
    per_cat_pass: dict[str, int] = {}
    for r in results:
        key = r.expected_category.value
        per_cat_total[key] = per_cat_total.get(key, 0) + 1
        per_cat_pass[key] = per_cat_pass.get(key, 0) + int(r.strict_pass)

    judged = [r.judge_score for r in results if r.judge_score is not None]
    latencies = [r.latency_ms for r in results if r.latency_ms is not None]
    tokens = [r.total_tokens for r in results if r.total_tokens is not None]

    return RunSummary(
        n_cases=total,
        n_errors=sum(r.error is not None for r in results),
        n_infra_errors=n_infra,
        strict_accuracy=sum(r.strict_pass for r in results) / n,
        lenient_accuracy=sum(r.lenient_pass for r in results) / n,
        per_category={k: per_cat_pass[k] / per_cat_total[k] for k in sorted(per_cat_total)},
        per_category_counts=dict(sorted(per_cat_total.items())),
        judge_mean=statistics.fmean(judged) if judged else None,
        judge_count=len(judged),
        judge_errors=sum(r.judge_error is not None for r in results),
        latency_p50_ms=percentile(latencies, 50),
        latency_p95_ms=percentile(latencies, 95),
        mean_total_tokens=statistics.fmean(tokens) if tokens else None,
        total_tokens=sum(tokens) if tokens else None,
    )
