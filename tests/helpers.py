"""Hand-made fake runs for testing comparison/storage without Ollama."""

from datetime import datetime, timezone

from mrds.schemas import Category
from mrds.scoring import CaseResult, summarize
from mrds.storage import RunRecord

CATS = [Category.BILLING, Category.TECHNICAL, Category.ACCOUNT, Category.GENERAL]


def make_results(n: int, failing: set[int] = frozenset(), judge: int | None = 4) -> list[CaseResult]:
    """n cases cycling through categories; indexes in `failing` predicted wrong."""
    results = []
    for i in range(n):
        expected = CATS[i % 4]
        wrong = CATS[(i + 1) % 4]
        ok = i not in failing
        results.append(CaseResult(
            case_id=f"gc-{i + 1:04d}",
            expected_category=expected,
            predicted_category=expected if ok else wrong,
            predicted_summary=f"Customer issue {i}.",
            strict_pass=ok,
            lenient_pass=ok,
            judge_score=judge,
            latency_ms=100.0 + i,
            prompt_tokens=300,
            completion_tokens=20,
        ))
    return results


def make_run(run_id: str, results: list[CaseResult], dataset_version: str = "1.0.0",
             started: datetime | None = None, approved: bool = False) -> RunRecord:
    started = started or datetime(2026, 11, 18, 12, 0, tzinfo=timezone.utc)
    return RunRecord(
        run_id=run_id, started_at=started, finished_at=started,
        prompt_version="v1", prompt_hash="abc", model="m",
        dataset_version=dataset_version, dataset_path="golden/v1.json",
        judge_version="v1", judge_model="m", approved=approved,
        summary=summarize(results),
    )
