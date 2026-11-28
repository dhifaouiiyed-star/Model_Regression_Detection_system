"""SQLite storage for eval runs and per-case results."""

import json
import sqlite3
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel

from mrds.scoring import CaseResult, RunSummary, summarize

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id            TEXT PRIMARY KEY,
    started_at        TEXT NOT NULL,
    finished_at       TEXT NOT NULL,
    prompt_version    TEXT NOT NULL,
    prompt_hash       TEXT NOT NULL,   -- catches content changes under an unchanged version label
    model             TEXT NOT NULL,
    dataset_version   TEXT NOT NULL,
    dataset_path      TEXT NOT NULL,
    judge_version     TEXT,            -- NULL when the run had no judge
    judge_model       TEXT,
    git_commit        TEXT,
    git_branch        TEXT,
    approved          INTEGER NOT NULL DEFAULT 0,  -- approved runs are default baselines
    n_cases           INTEGER NOT NULL,
    strict_accuracy   REAL NOT NULL,
    lenient_accuracy  REAL NOT NULL,
    judge_mean        REAL,
    summary_json      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_runs_started ON runs(started_at);

CREATE TABLE IF NOT EXISTS case_results (
    run_id             TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    case_id            TEXT NOT NULL,
    expected_category  TEXT NOT NULL,
    predicted_category TEXT,
    predicted_summary  TEXT,
    raw_output         TEXT,
    error              TEXT,
    infra_error        INTEGER NOT NULL DEFAULT 0,  -- outage, excluded from scores
    strict_pass        INTEGER NOT NULL,
    lenient_pass       INTEGER NOT NULL,
    judge_score        INTEGER,
    judge_reason       TEXT,
    judge_error        TEXT,
    latency_ms         REAL,
    prompt_tokens      INTEGER,
    completion_tokens  INTEGER,
    PRIMARY KEY (run_id, case_id)
);
"""

CASE_COLUMNS = list(CaseResult.model_fields)


class RunRecord(BaseModel):
    run_id: str
    started_at: datetime
    finished_at: datetime
    prompt_version: str
    prompt_hash: str
    model: str
    dataset_version: str
    dataset_path: str
    judge_version: str | None = None
    judge_model: str | None = None
    git_commit: str | None = None
    git_branch: str | None = None
    approved: bool = False
    summary: RunSummary

    @property
    def dataset_major(self) -> str:
        return self.dataset_version.split(".")[0]


class Store:
    def __init__(self, path: Path | str):
        path = Path(path)
        if str(path) != ":memory:":
            path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path))
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)
        self._migrate()

    def _migrate(self) -> None:
        """Bring databases created by older versions up to the current schema."""
        cols = {row["name"] for row in self.conn.execute("PRAGMA table_info(case_results)")}
        if "infra_error" not in cols:
            with self.conn:
                self.conn.execute(
                    "ALTER TABLE case_results ADD COLUMN infra_error INTEGER NOT NULL DEFAULT 0"
                )
                # Older runs recorded outages as ordinary errors; their message identifies them.
                self.conn.execute(
                    "UPDATE case_results SET infra_error = 1 "
                    "WHERE error LIKE 'Ollama request failed%' OR error LIKE 'Ollama returned invalid JSON%'"
                )
                self._resummarize_all()

    def _resummarize_all(self) -> None:
        for row in self.conn.execute("SELECT run_id FROM runs").fetchall():
            results = self.get_results(row["run_id"])
            if not results:
                continue
            s = summarize(results)
            self.conn.execute(
                "UPDATE runs SET n_cases=?, strict_accuracy=?, lenient_accuracy=?, judge_mean=?, "
                "summary_json=? WHERE run_id=?",
                (s.n_cases, s.strict_accuracy, s.lenient_accuracy, s.judge_mean,
                 s.model_dump_json(), row["run_id"]),
            )

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # --- writes -----------------------------------------------------------

    def save_run(self, run: RunRecord, results: list[CaseResult]) -> None:
        s = run.summary
        with self.conn:
            self.conn.execute(
                """INSERT INTO runs (run_id, started_at, finished_at, prompt_version, prompt_hash,
                       model, dataset_version, dataset_path, judge_version, judge_model,
                       git_commit, git_branch, approved, n_cases, strict_accuracy,
                       lenient_accuracy, judge_mean, summary_json)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    run.run_id, run.started_at.isoformat(), run.finished_at.isoformat(),
                    run.prompt_version, run.prompt_hash, run.model, run.dataset_version,
                    run.dataset_path, run.judge_version, run.judge_model, run.git_commit,
                    run.git_branch, int(run.approved), s.n_cases, s.strict_accuracy,
                    s.lenient_accuracy, s.judge_mean, s.model_dump_json(),
                ),
            )
            placeholders = ",".join("?" for _ in CASE_COLUMNS)
            self.conn.executemany(
                f"INSERT INTO case_results (run_id,{','.join(CASE_COLUMNS)}) VALUES (?,{placeholders})",
                [(run.run_id, *r.model_dump(mode="json").values()) for r in results],
            )

    def approve(self, run_id: str) -> None:
        with self.conn:
            cur = self.conn.execute("UPDATE runs SET approved = 1 WHERE run_id = ?", (run_id,))
        if cur.rowcount == 0:
            raise KeyError(f"unknown run {run_id}")

    # --- reads ------------------------------------------------------------

    @staticmethod
    def _to_record(row: sqlite3.Row) -> RunRecord:
        data = dict(row)
        data["summary"] = json.loads(data.pop("summary_json"))
        for col in ("n_cases", "strict_accuracy", "lenient_accuracy", "judge_mean"):
            data.pop(col)
        return RunRecord.model_validate(data)

    def get_run(self, run_id: str) -> RunRecord:
        row = self.conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(f"unknown run {run_id}")
        return self._to_record(row)

    def get_results(self, run_id: str) -> list[CaseResult]:
        rows = self.conn.execute(
            f"SELECT {','.join(CASE_COLUMNS)} FROM case_results WHERE run_id = ? ORDER BY case_id",
            (run_id,),
        ).fetchall()
        return [CaseResult.model_validate(dict(row)) for row in rows]

    def list_runs(self, limit: int = 20) -> list[RunRecord]:
        """Most recent first."""
        rows = self.conn.execute(
            "SELECT * FROM runs ORDER BY started_at DESC LIMIT ?", (limit,)
        ).fetchall()
        return [self._to_record(row) for row in rows]

    def find_baseline(
        self,
        dataset_major: str,
        exclude_run_id: str | None = None,
        approved_only: bool = True,
    ) -> RunRecord | None:
        """Most recent run on the same dataset major version (optionally approved only)."""
        sql = "SELECT * FROM runs WHERE dataset_version LIKE ? AND run_id != ?"
        if approved_only:
            sql += " AND approved = 1"
        sql += " ORDER BY started_at DESC LIMIT 1"
        row = self.conn.execute(sql, (f"{dataset_major}.%", exclude_run_id or "")).fetchone()
        return self._to_record(row) if row else None
