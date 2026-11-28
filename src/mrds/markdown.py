"""Markdown summary for PR comments and the GitHub Actions job summary."""

from mrds.alerts import run_headline
from mrds.compare import Comparison
from mrds.drift import DriftResult, DriftStatus
from mrds.storage import RunRecord

# Hidden marker so CI can find and update its own comment instead of adding new ones.
COMMENT_MARKER = "<!-- mrds-eval-summary -->"

STATUS_ICON = {"pass": "✅", "warn": "⚠️", "fail": "🚨", "baseline": "ℹ️"}


def _pct(v):
    return "n/a" if v is None else f"{v:.1%}"


def _num(v, digits=2):
    return "n/a" if v is None else f"{v:.{digits}f}"


def _d(v, pct=True):
    if v is None:
        return ""
    if abs(v) < 1e-12:
        return "±0"
    return f"{v:+.1%}" if pct else f"{v:+.2f}"


def _cell(text: str, limit: int = 90) -> str:
    """Make arbitrary text safe inside a Markdown table cell."""
    text = " ".join(text.split()).replace("|", "\\|").replace("<", "&lt;").replace(">", "&gt;")
    return text if len(text) <= limit else text[: limit - 1] + "…"


def render_markdown(
    run: RunRecord,
    comparison: Comparison | None,
    drift: DriftResult | None = None,
    report_url: str | None = None,
    max_cases: int = 15,
) -> str:
    status = comparison.verdict.status.value if comparison else "baseline"
    lines = [
        COMMENT_MARKER,
        f"## {STATUS_ICON[status]} Model eval: **{status.upper()}**",
        "",
        f"**{run_headline(run, comparison)}**",
        "",
        f"Prompt `{run.prompt_version}` (`{run.prompt_hash[:8]}`) · model `{run.model}` · "
        f"dataset `{run.dataset_version}` · judge `{run.judge_version or 'off'}` · run `{run.run_id}`",
    ]

    if comparison is None:
        s = run.summary
        lines += [
            "",
            "No approved baseline to compare with yet, so this run cannot regress. "
            "Run the history workflow on `main` to create one.",
            "",
            f"Strict accuracy {_pct(s.strict_accuracy)} · lenient {_pct(s.lenient_accuracy)} · "
            f"judge {_num(s.judge_mean)} · errors {s.n_errors}/{s.n_cases}",
        ]
    else:
        c = comparison
        lines += ["", "### Verdict", *[f"- {r}" for r in c.verdict.reasons]]
        lines += [
            "",
            "| Metric | Baseline | This PR | Change |",
            "|---|---:|---:|---:|",
            f"| Strict accuracy | {_pct(c.strict_accuracy.baseline)} | {_pct(c.strict_accuracy.candidate)} | {_d(c.strict_accuracy.delta)} |",
        ]
        for cat, m in c.per_category.items():
            lines.append(f"| &nbsp;&nbsp;{cat} | {_pct(m.baseline)} | {_pct(m.candidate)} | {_d(m.delta)} |")
        lines += [
            f"| Lenient accuracy | {_pct(c.lenient_accuracy.baseline)} | {_pct(c.lenient_accuracy.candidate)} | {_d(c.lenient_accuracy.delta)} |",
            f"| Mean judge score | {_num(c.judge_mean.baseline)} | {_num(c.judge_mean.candidate)} | {_d(c.judge_mean.delta, pct=False)} |",
            f"| Latency p50 (ms) | {_num(c.latency_p50_ms.baseline, 0)} | {_num(c.latency_p50_ms.candidate, 0)} | |",
            "",
            f"{len(c.regressions)} regressions · {len(c.improvements)} improvements · "
            f"{len(c.summary_drops)} summary drops · McNemar p = {c.mcnemar_p_value:.3f} · "
            f"{c.shared_cases} shared cases vs baseline `{c.baseline_run_id}`",
        ]
        if c.regressions:
            lines += ["", "<details open><summary><b>Regressed cases</b></summary>", "",
                      "| Case | Expected | Baseline | This PR | New summary |", "|---|---|---|---|---|"]
            for f in c.regressions[:max_cases]:
                old = f.baseline.predicted_category.value if f.baseline.predicted_category else "?"
                new = f.candidate.predicted_category.value if f.candidate.predicted_category else "error"
                summary = f.candidate.predicted_summary or f.candidate.error or ""
                lines.append(f"| `{f.case_id}` | {f.expected_category.value} | {old} | **{new}** | {_cell(summary)} |")
            if len(c.regressions) > max_cases:
                lines.append(f"| … | | | | {len(c.regressions) - max_cases} more in the full report |")
            lines += ["", "</details>"]

    if drift is not None and drift.status is DriftStatus.DRIFT:
        lines += ["", "### 📉 Slow drift on approved runs", *[f"- {r}" for r in drift.reasons]]

    if report_url:
        lines += ["", f"[Full HTML report]({report_url}) (download the `eval-report` artifact)"]
    return "\n".join(lines) + "\n"
