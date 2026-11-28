import pytest

from helpers import make_results, make_run
from mrds.compare import IncomparableRunsError, Status, compare, mcnemar_exact_p
from mrds.config import Thresholds

T = Thresholds()  # warn 3%, critical 8%, judge 0.25/0.5, category 10%


def _cmp(base_fail=(), cand_fail=(), n=100, base_judge=4, cand_judge=4, thresholds=T, **kw):
    b = make_results(n, set(base_fail), judge=base_judge)
    c = make_results(n, set(cand_fail), judge=cand_judge)
    return compare(make_run("base", b), b, make_run("cand", c, **kw), c, thresholds)


def test_identical_runs_pass():
    c = _cmp()
    assert c.verdict.status is Status.PASS
    assert c.regressions == [] and c.improvements == []
    assert c.mcnemar_p_value == 1.0


def test_flips_are_listed_with_both_outputs():
    c = _cmp(base_fail={5}, cand_fail={2})
    assert [f.case_id for f in c.regressions] == ["gc-0003"]
    assert [f.case_id for f in c.improvements] == ["gc-0006"]
    flip = c.regressions[0]
    assert flip.baseline.strict_pass and not flip.candidate.strict_pass
    assert flip.baseline.predicted_category != flip.candidate.predicted_category


def test_exactly_at_warn_threshold_passes():
    # 3 regressions out of 100 = 3.0% drop, which does not EXCEED 3%
    c = _cmp(cand_fail={0, 1, 2})  # one per category, so no category drops by 10%
    assert c.strict_accuracy.delta == pytest.approx(-0.03)
    assert c.verdict.status is Status.PASS


def test_above_warn_threshold_warns():
    c = _cmp(cand_fail={0, 4, 8, 12})  # 4% drop, all billing -> billing 100% -> 84%
    assert c.verdict.status is Status.WARN
    assert any("strict accuracy" in r for r in c.verdict.reasons)


def test_above_critical_threshold_fails():
    c = _cmp(cand_fail=set(range(9)))  # 9% drop
    assert c.verdict.status is Status.FAIL


def test_improvement_never_fails():
    c = _cmp(base_fail=set(range(20)))
    assert c.verdict.status is Status.PASS
    assert len(c.improvements) == 20


def test_per_category_drop_warns_even_if_overall_is_fine():
    t = Thresholds(accuracy_warn=0.5, accuracy_critical=0.9, category_warn=0.10)
    c = _cmp(cand_fail={0, 4, 8}, thresholds=t)  # billing 25 cases, 3 fails = 12% drop
    assert c.verdict.status is Status.WARN
    assert any(r.startswith("billing") for r in c.verdict.reasons)


def test_judge_drop_fails_independently_of_accuracy():
    c = _cmp(base_judge=4, cand_judge=3)
    assert c.strict_accuracy.delta == 0
    assert c.verdict.status is Status.FAIL
    assert any("judge" in r for r in c.verdict.reasons)


def test_judge_ignored_when_a_run_has_no_judge():
    c = _cmp(base_judge=4, cand_judge=None)
    assert c.judge_mean.delta is None
    assert c.verdict.status is Status.PASS


def test_summary_drops_detected():
    b = make_results(8, judge=5)
    c = make_results(8, judge=5)
    c[1].judge_score = 2
    result = compare(make_run("b", b), b, make_run("c", c), c, T)
    assert [f.case_id for f in result.summary_drops] == ["gc-0002"]


def test_different_dataset_major_is_refused():
    with pytest.raises(IncomparableRunsError):
        _cmp(dataset_version="2.0.0")


def test_minor_version_compares_shared_cases_only():
    b = make_results(10)
    c = make_results(12, failing={10, 11})  # two new cases, both failing
    result = compare(make_run("b", b), b, make_run("c", c, dataset_version="1.1.0"), c, T)
    assert result.shared_cases == 10
    assert result.only_in_candidate == ["gc-0011", "gc-0012"]
    assert result.verdict.status is Status.PASS  # new cases don't count as regressions


def test_mcnemar_known_values():
    assert mcnemar_exact_p(0, 0) == 1.0
    assert mcnemar_exact_p(1, 1) == 1.0
    assert mcnemar_exact_p(2, 0) == pytest.approx(0.5)       # 2 flips: could easily be noise
    assert mcnemar_exact_p(10, 0) == pytest.approx(2 / 1024)  # 10 one-way flips: real
    assert mcnemar_exact_p(5, 1) == mcnemar_exact_p(1, 5)


def test_outages_are_excluded_from_scores_and_comparison():
    from mrds.scoring import summarize

    b = make_results(20)
    c = make_results(20)
    for r in c[:5]:  # five cases hit an outage in the candidate
        r.infra_error, r.strict_pass, r.lenient_pass, r.error = True, False, False, "Ollama request failed"
    s = summarize(c)
    assert s.n_cases == 20 and s.n_infra_errors == 5
    assert s.strict_accuracy == 1.0  # the 15 evaluated cases all pass

    result = compare(make_run("b", b), b, make_run("c", c), c, T)
    assert result.shared_cases == 15
    assert len(result.infra_excluded) == 5
    assert result.regressions == []
    assert result.verdict.status is Status.PASS
