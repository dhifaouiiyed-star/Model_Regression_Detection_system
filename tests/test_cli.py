"""End-to-end CLI tests: real commands, fake Ollama, isolated database and reports.

These pin down the contract CI relies on: exit code 0 = pass/warn,
1 = critical regression, 2 = could not evaluate.
"""

import json

import httpx
import pytest

import mrds.runner
from mrds.cli import main
from mrds.config import ENV_OVERRIDES
from mrds.golden import load_golden_dataset
from mrds.storage import Store

DATASET = load_golden_dataset()
BY_INPUT = {c.input: c for c in DATASET.cases}


def reply(content: dict) -> httpx.Response:
    return httpx.Response(200, json={
        "message": {"content": json.dumps(content)},
        "prompt_eval_count": 300, "eval_count": 20, "total_duration": 1_500_000_000,
    })


def make_model(wrong: bool = False):
    """A fake Ollama. wrong=True answers every email with a wrong category."""
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        if "score" in payload["format"]["properties"]:  # judge call
            return reply({"reason": "Same issue.", "score": 4})
        case = BY_INPUT[payload["messages"][-1]["content"]]
        category = case.expected.category.value
        if wrong:
            category = "general" if category != "general" else "billing"
        return reply({"category": category, "summary": case.expected.summary})
    return handler


def down(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("connection refused")


@pytest.fixture
def cli(tmp_path, monkeypatch, capsys):
    """Returns run(args, model=handler) -> (exit_code, stdout + stderr)."""
    for var in ENV_OVERRIDES:  # never let real env (e.g. a webhook URL) leak into tests
        monkeypatch.delenv(var, raising=False)

    settings = tmp_path / "mrds.yaml"
    settings.write_text(
        f"storage:\n  db_path: {(tmp_path / 'db.sqlite').as_posix()}\n"
        f"report:\n  dir: {(tmp_path / 'reports').as_posix()}\n"
        "runner:\n  concurrency: 4\n  retry_backoff_s: 0\n",
        encoding="utf-8",
    )
    state = {"handler": make_model()}

    def fake_client(settings):
        return httpx.AsyncClient(transport=httpx.MockTransport(state["handler"]))

    monkeypatch.setattr(mrds.runner, "make_client", fake_client)

    def run(*args: str, model=None):
        if model is not None:
            state["handler"] = model
        capsys.readouterr()
        code = main(["--settings", str(settings), *args])
        out = capsys.readouterr()
        return code, out.out + out.err

    run.tmp = tmp_path
    run.db = tmp_path / "db.sqlite"
    return run


def _run_ids(db) -> list[str]:
    with Store(db) as store:
        return [r.run_id for r in store.list_runs()]


# --- eval ----------------------------------------------------------------------

def test_first_run_has_no_baseline_and_writes_report(cli):
    code, out = cli("eval", "--limit", "8")
    assert code == 0
    assert "first run" in out
    [run_id] = _run_ids(cli.db)
    report = cli.tmp / "reports" / f"{run_id}.html"
    assert report.exists() and "FIRST RUN" in report.read_text(encoding="utf-8")


def test_unchanged_model_passes_against_approved_baseline(cli):
    assert cli("eval", "--limit", "8", "--approve")[0] == 0
    code, out = cli("eval", "--limit", "8")
    assert code == 0
    assert "latest approved run" in out
    assert "VERDICT: PASS" in out


def test_critical_regression_exits_1(cli, tmp_path):
    cli("eval", "--limit", "8", "--approve")
    out_json = tmp_path / "result.json"
    code, out = cli("eval", "--limit", "8", "--json-out", str(out_json), model=make_model(wrong=True))
    assert code == 1
    assert "VERDICT: FAIL" in out
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["comparison"]["verdict"]["status"] == "fail"
    assert len(data["comparison"]["regressions"]) == 8
    assert data["report_path"]


def test_failed_run_is_still_saved_for_the_report(cli):
    cli("eval", "--limit", "8", "--approve")
    cli("eval", "--limit", "8", model=make_model(wrong=True))
    assert len(_run_ids(cli.db)) == 2


def test_unreachable_ollama_exits_2_and_saves_nothing(cli):
    code, out = cli("eval", "--limit", "3", model=down)
    assert code == 2
    assert "Every case failed" in out
    assert _run_ids(cli.db) == []


def test_unknown_baseline_exits_2(cli):
    code, out = cli("eval", "--limit", "3", "--baseline", "nope")
    assert code == 2
    assert "unknown run nope" in out


def test_baseline_none_skips_comparison(cli):
    cli("eval", "--limit", "4", "--approve")
    code, out = cli("eval", "--limit", "4", "--baseline", "none", model=make_model(wrong=True))
    assert code == 0  # nothing to compare with, so nothing can regress
    assert "VERDICT" not in out


def test_no_judge_flag(cli):
    cli("eval", "--limit", "3", "--no-judge")
    with Store(cli.db) as store:
        [run] = store.list_runs()
    assert run.judge_version is None


# --- alerts --------------------------------------------------------------------

def test_fail_dry_run_prints_slack_and_email(cli):
    cli("eval", "--limit", "8", "--approve")
    code, out = cli("eval", "--limit", "8", "--dry-run-notify", model=make_model(wrong=True))
    assert code == 1
    assert "[dry run] Slack payload for run alert" in out
    assert "[dry run] Email for run alert" in out
    assert "8 regressions detected" in out


def test_pass_does_not_alert_unless_forced(cli):
    cli("eval", "--limit", "4", "--approve")
    _, out = cli("eval", "--limit", "4", "--dry-run-notify")
    assert "nothing to send" in out
    _, out = cli("eval", "--limit", "4", "--dry-run-notify", "--alert-always")
    assert "[dry run] Slack payload" in out


def test_notify_without_channels_says_so(cli):
    cli("eval", "--limit", "4", "--approve")
    _, out = cli("eval", "--limit", "4", "--notify", model=make_model(wrong=True))
    assert "no channel configured" in out


def test_notify_test_dry_run(cli):
    code, out = cli("notify-test", "--dry-run")
    assert code == 0
    assert "If you can read this" in out


# --- other commands ------------------------------------------------------------

def test_runs_approve_compare_report_drift(cli):
    cli("eval", "--limit", "8")
    cli("eval", "--limit", "8", model=make_model(wrong=True))
    first, second = reversed(_run_ids(cli.db))  # list_runs is newest first

    code, out = cli("runs")
    assert code == 0 and first in out and second in out

    assert cli("approve", first)[0] == 0
    assert cli("approve", "nope")[0] == 2
    code, out = cli("runs")
    assert f"{first}  *" in out

    code, out = cli("compare", first, second)
    assert code == 1 and "VERDICT: FAIL" in out
    assert cli("compare", second, second)[0] == 0
    assert cli("compare", first, "nope")[0] == 2

    out_path = cli.tmp / "custom.html"
    code, out = cli("report", second, "--out", str(out_path))
    assert code == 0 and out_path.exists()
    assert "latest approved run" in out

    code, out = cli("drift")
    assert code == 0 and "not enough data" in out


def test_partial_outage_exits_2_and_is_never_approved(cli):
    healthy = make_model()
    calls = {"n": 0}

    def flaky(request):
        payload = json.loads(request.content)
        if "score" not in payload["format"]["properties"]:
            calls["n"] += 1
            if BY_INPUT[payload["messages"][-1]["content"]].id in ("gc-0001", "gc-0002"):
                raise httpx.ConnectError("connection refused")
        return healthy(request)

    code, out = cli("eval", "--limit", "8", "--approve", model=flaky)
    assert code == 2
    assert "outage" in out.lower()
    with Store(cli.db) as store:
        [run] = store.list_runs()
    assert not run.approved
    assert run.summary.n_infra_errors == 2
    assert run.summary.strict_accuracy == 1.0
