"""Runner tests with a fake Ollama (httpx.MockTransport)."""

import json

import httpx
import pytest

from mrds.config import Settings
from mrds.golden import load_golden_dataset
from mrds.judge import load_judge_config
from mrds.prompts import load_current_prompt, prompt_hash
from mrds.runner import evaluate_cases, run_eval

SETTINGS = Settings.model_validate({"runner": {"concurrency": 3, "max_retries": 2, "retry_backoff_s": 0}})
DATASET = load_golden_dataset()


def is_judge(payload: dict) -> bool:
    return "score" in payload["format"]["properties"]


def ollama_reply(content: str, **extra) -> httpx.Response:
    body = {"message": {"content": content}, "prompt_eval_count": 300, "eval_count": 20,
            "total_duration": 2_000_000_000, **extra}
    return httpx.Response(200, json=body)


def perfect_ollama(request: httpx.Request) -> httpx.Response:
    payload = json.loads(request.content)
    if is_judge(payload):
        return ollama_reply(json.dumps({"reason": "Same issue.", "score": 5}))
    email = payload["messages"][-1]["content"]
    case = next(c for c in DATASET.cases if c.input == email)
    return ollama_reply(json.dumps({"category": case.expected.category.value,
                                    "summary": case.expected.summary}))


async def _run(handler, cases, judge=True):
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        return await evaluate_cases(
            cases, load_current_prompt(), SETTINGS,
            judge_config=load_judge_config() if judge else None, client=client,
        )


async def test_perfect_model_scores_everything():
    results = await _run(perfect_ollama, DATASET.cases[:8])
    assert all(r.strict_pass and r.lenient_pass for r in results)
    assert all(r.judge_score == 5 for r in results)
    assert results[0].latency_ms == pytest.approx(2000)  # falls back to total_duration
    assert [r.case_id for r in results] == sorted(r.case_id for r in results)


async def test_latency_prefers_compute_time():
    def handler(request):
        response = perfect_ollama(request)
        body = response.json() | {"prompt_eval_duration": 300_000_000, "eval_duration": 450_000_000}
        return httpx.Response(200, json=body)

    [result] = await _run(handler, DATASET.cases[:1], judge=False)
    assert result.latency_ms == pytest.approx(750)  # excludes load + queue in total_duration


async def test_bad_output_is_a_failed_case_not_a_crash_and_not_retried():
    calls = 0

    def handler(request):
        nonlocal calls
        calls += 1
        return ollama_reply("I think this is billing")

    results = await _run(handler, DATASET.cases[:3], judge=True)
    assert calls == 3  # one call per case: no retries, no judge for failed cases
    for r in results:
        assert not r.strict_pass
        assert r.error and r.raw_output == "I think this is billing"
        assert r.judge_score is None


async def test_network_errors_are_retried():
    attempts = 0

    def handler(request):
        nonlocal attempts
        payload = json.loads(request.content)
        if not is_judge(payload):
            attempts += 1
            if attempts <= 2:
                raise httpx.ConnectError("connection refused")
        return perfect_ollama(request)

    results = await _run(handler, DATASET.cases[:1])
    assert attempts == 3
    assert results[0].strict_pass and results[0].error is None


async def test_network_errors_give_up_after_max_retries():
    def handler(request):
        raise httpx.ConnectError("down")

    results = await _run(handler, DATASET.cases[:1])
    assert "Ollama request failed" in results[0].error


async def test_judge_failure_keeps_category_result():
    def handler(request):
        if is_judge(json.loads(request.content)):
            return ollama_reply("score: five")
        return perfect_ollama(request)

    results = await _run(handler, DATASET.cases[:2])
    assert all(r.strict_pass and r.judge_score is None and r.judge_error for r in results)


async def test_ambiguous_alternative_is_lenient_pass_only():
    case = next(c for c in DATASET.cases if c.expected.acceptable_categories)
    alt = case.expected.acceptable_categories[0].value

    def handler(request):
        return ollama_reply(json.dumps({"category": alt, "summary": "Something."}))

    [result] = await _run(handler, [case], judge=False)
    assert not result.strict_pass and result.lenient_pass


async def test_run_record_metadata():
    async with httpx.AsyncClient(transport=httpx.MockTransport(perfect_ollama)) as client:
        config = load_current_prompt()
        run, results = await run_eval(config, DATASET, SETTINGS, limit=5, client=client)
    assert len(results) == 5 == run.summary.n_cases
    assert run.prompt_hash == prompt_hash(config)
    assert run.dataset_version == DATASET.dataset_version
    assert run.judge_version is None
    assert run.summary.strict_accuracy == 1.0


async def test_outage_is_marked_as_infra_error_not_model_error():
    def handler(request):
        raise httpx.ConnectError("down")

    [outage] = await _run(handler, DATASET.cases[:1])
    assert outage.infra_error

    [bad] = await _run(lambda r: ollama_reply("not json"), DATASET.cases[:1])
    assert not bad.infra_error and bad.error
