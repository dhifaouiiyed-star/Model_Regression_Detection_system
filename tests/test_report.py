from helpers import make_results, make_run
from mrds.compare import compare
from mrds.config import Thresholds
from mrds.golden import load_golden_dataset
from mrds.report import render_report, svg_line_chart

DATASET = load_golden_dataset()


def _report(**kw):
    base = make_results(40)
    cand = make_results(40, failing={0, 5})
    run = make_run("cand", cand)
    comparison = compare(make_run("base", base), base, run, cand, Thresholds())
    return render_report(run, cand, comparison, [make_run("base", base, approved=True)], DATASET, **kw), comparison


def test_report_contains_verdict_and_regressions():
    html, comparison = _report()
    assert comparison.verdict.status.value.upper() in html
    for flip in comparison.regressions:
        assert flip.case_id in html
    assert "Baseline" in html and "This run" in html


def test_model_output_is_escaped():
    base = make_results(8)
    cand = make_results(8, failing={1})
    cand[1].predicted_summary = "<script>alert('x')</script>"
    cand[1].raw_output = "<img src=x onerror=alert(1)>"
    run = make_run("c", cand)
    html = render_report(run, cand, compare(make_run("b", base), base, run, cand, Thresholds()), [], DATASET)
    assert "<script>alert" not in html
    assert "&lt;script&gt;" in html
    assert "<img src=x" not in html


def test_golden_email_with_fake_tags_is_escaped():
    """gc-0150 contains a fake </email> tag (prompt injection case)."""
    case = next(c for c in DATASET.cases if "</email>" in c.input)
    base = make_results(160)
    cand = make_results(160, failing={int(case.id[3:]) - 1})
    run = make_run("c", cand)
    html = render_report(run, cand, compare(make_run("b", base), base, run, cand, Thresholds()), [], DATASET)
    assert "&lt;/email&gt;" in html
    assert "</email>" not in html


def test_report_is_self_contained():
    html, _ = _report()
    assert "<script" not in html.lower()
    assert 'rel="stylesheet"' not in html and "http://" not in html and "https://" not in html


def test_first_run_report_without_comparison():
    res = make_results(8, failing={2})
    html = render_report(make_run("only", res), res, None, [], DATASET)
    assert "FIRST RUN" in html


def test_chart_needs_two_points():
    one = [{"label": "a", "value": 0.9, "approved": True, "current": True}]
    assert "<svg" not in svg_line_chart(one, str)
    two = one + [{"label": "b", "value": 0.8, "approved": False, "current": False}]
    assert "<svg" in svg_line_chart(two, str)
