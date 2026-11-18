"""Guard tests: a broken golden dataset must never reach the eval engine."""

import json
from collections import Counter

import pytest
from pydantic import ValidationError

from mrds.golden import (
    DEFAULT_DATASET,
    Difficulty,
    GoldenDataset,
    Tag,
    load_golden_dataset,
)
from mrds.prompts import load_current_prompt
from mrds.schemas import Category

MIN_CASES_PER_CATEGORY = 20
MIN_HARD_SHARE = 0.2


@pytest.fixture(scope="module")
def dataset() -> GoldenDataset:
    return load_golden_dataset()


def test_every_category_is_well_covered(dataset):
    counts = Counter(case.expected.category for case in dataset.cases)
    for category in Category:
        assert counts[category] >= MIN_CASES_PER_CATEGORY, f"{category.value}: {counts[category]}"


def test_enough_hard_cases(dataset):
    hard = sum(case.expected_difficulty is Difficulty.HARD for case in dataset.cases)
    assert hard / len(dataset.cases) >= MIN_HARD_SHARE


def test_key_edge_cases_span_several_categories(dataset):
    """An edge type confined to one category would confound per-category accuracy."""
    for tag in [Tag.AMBIGUOUS, Tag.TYPOS, Tag.MIXED_LANGUAGE, Tag.NON_ENGLISH,
                Tag.SARCASTIC, Tag.PROMPT_INJECTION, Tag.MISLEADING_KEYWORDS, Tag.VERY_SHORT]:
        categories = {case.expected.category for case in dataset.cases if tag in case.tags}
        assert len(categories) >= 3, f"{tag.value} only in {categories}"


def test_no_overlap_with_few_shot_examples(dataset):
    """Few-shot inputs in the eval set would test memorization, not classification."""
    few_shot = {ex.input.strip().lower() for ex in load_current_prompt().few_shot_examples}
    for case in dataset.cases:
        assert case.input.strip().lower() not in few_shot, case.id


def test_no_duplicate_inputs(dataset):
    inputs = Counter(case.input.strip().lower() for case in dataset.cases)
    assert [text for text, n in inputs.items() if n > 1] == []


def test_summaries_are_one_sentence(dataset):
    for case in dataset.cases:
        summary = case.expected.summary
        assert summary[0].isupper() and summary.endswith("."), case.id
        assert ". " not in summary.rstrip("."), f"{case.id}: more than one sentence"


def test_unverified_dataset_is_declared(dataset):
    """If any case is unverified, the dataset must not claim human verification."""
    if not all(case.verified for case in dataset.cases):
        assert dataset.provenance.human_verified is False


# --- the validators themselves -------------------------------------------

def _raw() -> dict:
    return json.loads(DEFAULT_DATASET.read_text(encoding="utf-8"))


def test_rejects_duplicate_ids():
    raw = _raw()
    raw["cases"][1]["id"] = raw["cases"][0]["id"]
    with pytest.raises(ValidationError, match="duplicate"):
        GoldenDataset.model_validate(raw)


def test_rejects_unknown_tag():
    raw = _raw()
    raw["cases"][0]["tags"] = ["complain"]
    with pytest.raises(ValidationError):
        GoldenDataset.model_validate(raw)


def test_rejects_bad_id_format():
    raw = _raw()
    raw["cases"][0]["id"] = "gc_0001"
    with pytest.raises(ValidationError):
        GoldenDataset.model_validate(raw)


def test_rejects_alternatives_without_ambiguous_tag():
    raw = _raw()
    case = raw["cases"][0]
    others = [c.value for c in Category if c.value != case["expected"]["category"]]
    case["expected"]["acceptable_categories"] = others[:1]
    case["tags"] = []
    with pytest.raises(ValidationError, match="ambiguous"):
        GoldenDataset.model_validate(raw)


def test_strict_and_lenient_acceptance(dataset):
    case = next(c for c in dataset.cases if c.expected.acceptable_categories)
    alt = case.expected.acceptable_categories[0]
    assert case.expected.accepts(case.expected.category)
    assert not case.expected.accepts(alt, strict=True)
    assert case.expected.accepts(alt, strict=False)
