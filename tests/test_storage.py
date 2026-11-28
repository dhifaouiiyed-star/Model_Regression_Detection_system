from datetime import datetime, timedelta, timezone

import pytest

from helpers import make_results, make_run
from mrds.storage import Store


@pytest.fixture
def store():
    with Store(":memory:") as s:
        yield s


def test_round_trip(store):
    results = make_results(8, failing={2})
    results[3].error = "Invalid model response"
    results[3].raw_output = "not json"
    run = make_run("r1", results)
    store.save_run(run, results)

    assert store.get_run("r1") == run
    assert store.get_results("r1") == results


def test_unknown_run(store):
    with pytest.raises(KeyError):
        store.get_run("nope")
    with pytest.raises(KeyError):
        store.approve("nope")


def test_baseline_selection(store):
    t0 = datetime(2026, 11, 18, tzinfo=timezone.utc)
    res = make_results(4)
    store.save_run(make_run("old-approved", res, started=t0, approved=True), res)
    store.save_run(make_run("newer", res, started=t0 + timedelta(hours=1)), res)
    store.save_run(make_run("other-dataset", res, dataset_version="2.0.0",
                            started=t0 + timedelta(hours=2), approved=True), res)

    assert store.find_baseline("1", exclude_run_id="x").run_id == "old-approved"
    assert store.find_baseline("1", "x", approved_only=False).run_id == "newer"
    assert store.find_baseline("1", "newer", approved_only=False).run_id == "old-approved"
    assert store.find_baseline("3", "x") is None

    store.approve("newer")
    assert store.find_baseline("1", "x").run_id == "newer"


def test_list_runs_most_recent_first(store):
    t0 = datetime(2026, 11, 18, tzinfo=timezone.utc)
    res = make_results(4)
    for i in range(3):
        store.save_run(make_run(f"r{i}", res, started=t0 + timedelta(minutes=i)), res)
    assert [r.run_id for r in store.list_runs()] == ["r2", "r1", "r0"]


def test_migration_backfills_outages_in_old_databases(tmp_path):
    import sqlite3

    db = tmp_path / "old.sqlite"
    results = make_results(4)
    results[3].error = "Ollama request failed: ConnectError('All connection attempts failed')"
    results[3].strict_pass = results[3].lenient_pass = False
    with Store(db) as s:
        s.save_run(make_run("old", results), results)
    # Recreate the pre-migration schema: drop the column (SQLite >= 3.35).
    conn = sqlite3.connect(db)
    conn.execute("ALTER TABLE case_results DROP COLUMN infra_error")
    conn.execute("UPDATE runs SET strict_accuracy = 0.75")
    conn.commit()
    conn.close()

    with Store(db) as s:
        [r3] = [r for r in s.get_results("old") if r.case_id == "gc-0004"]
        run = s.get_run("old")
    assert r3.infra_error
    assert run.summary.n_infra_errors == 1
    assert run.summary.strict_accuracy == 1.0  # re-summarized without the outage
