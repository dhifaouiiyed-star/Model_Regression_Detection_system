from helpers import make_results, make_run
from mrds.compare import compare
from mrds.config import Thresholds
from mrds.markdown import COMMENT_MARKER, render_markdown


def _cmp(fail=()):
    base = make_results(40)
    cand = make_results(40, failing=set(fail))
    run = make_run("cand", cand)
    return run, compare(make_run("base", base), base, run, cand, Thresholds())


def test_marker_and_verdict():
    run, c = _cmp(fail=range(10))
    md = render_markdown(run, c, report_url="https://ci/run/1")
    assert md.startswith(COMMENT_MARKER)
    assert "**FAIL**" in md
    assert "10 regressions detected" in md
    assert "| `gc-0001` |" in md
    assert "(https://ci/run/1)" in md


def test_long_regression_list_is_truncated():
    run, c = _cmp(fail=range(30))
    md = render_markdown(run, c, max_cases=5)
    assert md.count("| `gc-") == 5
    assert "25 more in the full report" in md


def test_table_cells_are_escaped():
    run, c = _cmp(fail=[0])
    c.regressions[0].candidate.predicted_summary = "a | b <script>x</script>\nnext"
    md = render_markdown(run, c)
    assert "a \\| b &lt;script&gt;" in md
    assert "<script>" not in md


def test_first_run_without_baseline():
    res = make_results(8)
    md = render_markdown(make_run("r", res), None)
    assert "No approved baseline" in md
