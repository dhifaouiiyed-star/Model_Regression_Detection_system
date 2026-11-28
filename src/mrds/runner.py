"""Runs every golden case through the classifier (and the judge), concurrently."""

import asyncio
import os
import subprocess
import uuid
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from typing import TypeVar

import httpx

from mrds.classifier import ClassificationError, classify
from mrds.config import PROJECT_ROOT, Settings
from mrds.golden import GoldenCase, GoldenDataset
from mrds.judge import JudgeConfig, JudgeError, judge_summary
from mrds.prompts import prompt_hash
from mrds.schemas import PromptConfig
from mrds.scoring import CaseResult, summarize
from mrds.storage import RunRecord

T = TypeVar("T")
ProgressFn = Callable[[int, int, CaseResult], None]


async def with_retries(
    call: Callable[[], Awaitable[T]],
    max_retries: int,
    backoff_s: float,
) -> T:
    """Retry only errors flagged retryable (network). Bad model output is never retried."""
    attempt = 0
    while True:
        try:
            return await call()
        except (ClassificationError, JudgeError) as exc:
            if not exc.retryable or attempt >= max_retries:
                raise
            await asyncio.sleep(backoff_s * (2 ** attempt))
            attempt += 1


async def evaluate_case(
    case: GoldenCase,
    config: PromptConfig,
    judge_config: JudgeConfig | None,
    client: httpx.AsyncClient,
    settings: Settings,
) -> CaseResult:
    base_url = settings.ollama.base_url
    retries, backoff = settings.runner.max_retries, settings.runner.retry_backoff_s
    result = CaseResult(case_id=case.id, expected_category=case.expected.category)

    try:
        response = await with_retries(
            lambda: classify(case.input, config, client=client, base_url=base_url), retries, backoff
        )
    except ClassificationError as exc:
        result.error = str(exc)
        result.raw_output = exc.raw_output
        result.infra_error = exc.retryable  # still failing after retries: an outage, not the model
        return result  # a failed answer is a failed case

    predicted = response.result
    result.predicted_category = predicted.category
    result.predicted_summary = predicted.summary
    result.raw_output = response.raw_output
    result.strict_pass = case.expected.accepts(predicted.category, strict=True)
    result.lenient_pass = case.expected.accepts(predicted.category, strict=False)
    # Ollama's compute time (prompt processing + generation), not wall clock: the wall
    # clock and even total_duration include model loading and queueing, which depend
    # on --concurrency and on whatever else the server is doing.
    meta = response.metadata
    result.latency_ms = next(
        v for v in (meta.compute_ms, meta.total_duration_ms, meta.latency_ms) if v is not None
    )
    result.prompt_tokens = response.metadata.prompt_tokens
    result.completion_tokens = response.metadata.completion_tokens

    if judge_config is not None:
        try:
            verdict = await with_retries(
                lambda: judge_summary(
                    case.input, case.expected.summary, predicted.summary,
                    judge_config, client, base_url,
                ),
                retries, backoff,
            )
            result.judge_score = verdict.score
            result.judge_reason = verdict.reason
        except JudgeError as exc:
            result.judge_error = str(exc)
    return result


def make_client(settings: Settings) -> httpx.AsyncClient:
    """The HTTP client used when none is passed in (tests replace this)."""
    return httpx.AsyncClient(timeout=settings.ollama.timeout_s)


async def evaluate_cases(
    cases: list[GoldenCase],
    config: PromptConfig,
    settings: Settings,
    judge_config: JudgeConfig | None = None,
    client: httpx.AsyncClient | None = None,
    progress: ProgressFn | None = None,
) -> list[CaseResult]:
    semaphore = asyncio.Semaphore(settings.runner.concurrency)
    done = 0
    owns_client = client is None
    if owns_client:
        client = make_client(settings)

    async def one(case: GoldenCase) -> CaseResult:
        nonlocal done
        async with semaphore:
            result = await evaluate_case(case, config, judge_config, client, settings)
        done += 1
        if progress:
            progress(done, len(cases), result)
        return result

    try:
        results = await asyncio.gather(*(one(case) for case in cases))
    finally:
        if owns_client:
            await client.aclose()
    return sorted(results, key=lambda r: r.case_id)


def git_info() -> tuple[str | None, str | None]:
    """Commit and branch, preferring CI variables (GitHub Actions)."""
    commit = os.getenv("GITHUB_SHA")
    branch = os.getenv("GITHUB_HEAD_REF") or os.getenv("GITHUB_REF_NAME")

    def git(*args: str) -> str | None:
        try:
            out = subprocess.run(
                ["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=5
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        return out.stdout.strip() or None if out.returncode == 0 else None

    return commit or git("rev-parse", "HEAD"), branch or git("rev-parse", "--abbrev-ref", "HEAD")


def new_run_id(started_at: datetime) -> str:
    return f"{started_at:%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"


async def run_eval(
    config: PromptConfig,
    dataset: GoldenDataset,
    settings: Settings,
    judge_config: JudgeConfig | None = None,
    dataset_path: str = "",
    limit: int | None = None,
    client: httpx.AsyncClient | None = None,
    progress: ProgressFn | None = None,
) -> tuple[RunRecord, list[CaseResult]]:
    """Evaluate the dataset and build the (unsaved) run record."""
    cases = dataset.cases[:limit] if limit else dataset.cases
    started_at = datetime.now(timezone.utc)
    results = await evaluate_cases(cases, config, settings, judge_config, client, progress)
    finished_at = datetime.now(timezone.utc)
    commit, branch = git_info()

    record = RunRecord(
        run_id=new_run_id(started_at),
        started_at=started_at,
        finished_at=finished_at,
        prompt_version=config.version,
        prompt_hash=prompt_hash(config),
        model=config.model,
        dataset_version=dataset.dataset_version,
        dataset_path=dataset_path,
        judge_version=judge_config.version if judge_config else None,
        judge_model=judge_config.model if judge_config else None,
        git_commit=commit,
        git_branch=branch,
        summary=summarize(results),
    )
    return record, results
