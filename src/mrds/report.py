"""Self-contained HTML diff report (no external CSS/JS, works offline as a CI artifact)."""

from datetime import datetime, timezone
from pathlib import Path

from jinja2 import Environment, PackageLoader, select_autoescape
from markupsafe import Markup, escape

from mrds.compare import Comparison
from mrds.drift import DriftResult
from mrds.golden import GoldenDataset
from mrds.scoring import CaseResult
from mrds.storage import RunRecord

_env = Environment(
    loader=PackageLoader("mrds", "templates"),
    # Golden emails contain "<", ">" and even "</email>": everything is escaped by default.
    autoescape=select_autoescape(default=True, default_for_string=True),
    trim_blocks=True,
    lstrip_blocks=True,
)


def _pct(value):
    return "n/a" if value is None else f"{value:.1%}"


def _num(value, digits=2):
    return "n/a" if value is None else f"{value:.{digits}f}"


def _delta(value, pct=True, higher_is_better=True):
    """Signed delta wrapped in a span whose class says whether it is good or bad."""
    if value is None:
        return Markup("")
    if abs(value) < 1e-12:
        return Markup('<span class="delta flat">±0</span>')
    good = (value > 0) == higher_is_better
    text = f"{value:+.1%}" if pct else f"{value:+.2f}"
    return Markup(f'<span class="delta {"good" if good else "bad"}">{escape(text)}</span>')


_env.filters.update(pct=_pct, num=_num, delta=_delta)


def svg_line_chart(
    points: list[dict],
    value_format,
    height: int = 170,
    width: int = 680,
    y_range: tuple[float, float] | None = None,
) -> Markup:
    """Inline SVG line chart. points: {label, value, approved, current}. Colors come from CSS."""
    points = [p for p in points if p["value"] is not None]
    if len(points) < 2:
        return Markup('<p class="muted">Not enough runs for a trend yet.</p>')

    pad_l, pad_r, pad_t, pad_b = 52, 16, 14, 28
    values = [p["value"] for p in points]
    lo, hi = y_range if y_range else (min(values), max(values))
    if hi - lo < 1e-9:
        lo, hi = lo - 0.5 * (abs(lo) or 1) * 0.05, hi + 0.5 * (abs(hi) or 1) * 0.05
    span = hi - lo
    lo, hi = lo - span * 0.1, hi + span * 0.1

    def x(i):
        return pad_l + i * (width - pad_l - pad_r) / (len(points) - 1)

    def y(v):
        return pad_t + (hi - v) * (height - pad_t - pad_b) / (hi - lo)

    line = " ".join(f"{x(i):.1f},{y(p['value']):.1f}" for i, p in enumerate(points))
    parts = [
        f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" preserveAspectRatio="none">',
        f'<line class="axis" x1="{pad_l}" y1="{height - pad_b}" x2="{width - pad_r}" y2="{height - pad_b}"/>',
    ]
    for v in (lo + span * 0.1, hi - span * 0.1):
        parts.append(f'<line class="grid" x1="{pad_l}" y1="{y(v):.1f}" x2="{width - pad_r}" y2="{y(v):.1f}"/>')
        parts.append(f'<text class="tick" x="{pad_l - 6}" y="{y(v) + 4:.1f}" text-anchor="end">{escape(value_format(v))}</text>')
    parts.append(f'<polyline class="series" points="{line}"/>')
    for i, p in enumerate(points):
        cls = "pt" + (" approved" if p["approved"] else "") + (" current" if p["current"] else "")
        r = 6 if p["current"] else 4
        tip = f"{p['label']}: {value_format(p['value'])}" + (" (approved)" if p["approved"] else "")
        parts.append(
            f'<circle class="{cls}" cx="{x(i):.1f}" cy="{y(p["value"]):.1f}" r="{r}">'
            f"<title>{escape(tip)}</title></circle>"
        )
    parts.append(f'<text class="tick" x="{pad_l}" y="{height - 8}">{escape(points[0]["label"])}</text>')
    parts.append(f'<text class="tick" x="{width - pad_r}" y="{height - 8}" text-anchor="end">{escape(points[-1]["label"])}</text>')
    parts.append("</svg>")
    return Markup("".join(parts))


def _trend_points(history: list[RunRecord], run: RunRecord, attr: str) -> list[dict]:
    return [
        {
            "label": f"{r.started_at:%m-%d %H:%M}",
            "value": getattr(r.summary, attr),
            "approved": r.approved,
            "current": r.run_id == run.run_id,
        }
        for r in history
    ]


def _case_view(case_id: str, dataset: GoldenDataset | None) -> dict:
    case = dataset.by_id().get(case_id) if dataset else None
    if case is None:
        return {"input": None, "expected_summary": None, "tags": [], "notes": None, "difficulty": None}
    return {
        "input": case.input,
        "expected_summary": case.expected.summary,
        "acceptable": [c.value for c in case.expected.acceptable_categories],
        "tags": [t.value for t in case.tags],
        "notes": case.notes,
        "difficulty": case.expected_difficulty.value,
    }


def render_report(
    run: RunRecord,
    results: list[CaseResult],
    comparison: Comparison | None = None,
    history: list[RunRecord] | None = None,
    dataset: GoldenDataset | None = None,
    drift: DriftResult | None = None,
) -> str:
    """Render the HTML report for one run (and its comparison with the baseline, if any)."""
    history = sorted(
        (r for r in (history or []) if r.dataset_major == run.dataset_major),
        key=lambda r: r.started_at,
    )
    if run.run_id not in {r.run_id for r in history}:
        history.append(run)

    cases = {}
    flips = []
    if comparison:
        flips = comparison.regressions + comparison.improvements + comparison.summary_drops
    for cid in {f.case_id for f in flips} | {r.case_id for r in results if not r.strict_pass}:
        cases[cid] = _case_view(cid, dataset)

    status = comparison.verdict.status.value if comparison else "baseline"
    template = _env.get_template("report.html.j2")
    return template.render(
        run=run,
        results=results,
        failures=[r for r in results if not r.strict_pass],
        comparison=comparison,
        drift=drift,
        status=status,
        cases=cases,
        generated_at=datetime.now(timezone.utc),
        accuracy_chart=svg_line_chart(_trend_points(history, run, "strict_accuracy"), _pct),
        judge_chart=svg_line_chart(_trend_points(history, run, "judge_mean"), lambda v: f"{v:.2f}"),
        history_count=len(history),
    )


def write_report(html: str, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path
