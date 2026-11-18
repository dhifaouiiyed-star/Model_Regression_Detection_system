"""Golden dataset: schema, validation and loading.

Scoring policy (decided in Phase 2):
- Each case has ONE primary `category`. Strict accuracy only accepts that.
- Ambiguous cases may list `acceptable_categories` (alternatives besides the
  primary). Lenient accuracy also accepts those. Both numbers are reported.

Versioning policy (`dataset_version`, semver):
- MAJOR: a label, expected summary or input of an existing case changed, or a
  case was removed. Runs on different majors are NOT comparable.
- MINOR: cases added. Compare runs on the shared case IDs only.
- PATCH: notes, tags, difficulty or `verified` changed. Scores unaffected.
"""

import re
from enum import Enum
from pathlib import Path

from pydantic import BaseModel, Field, field_validator, model_validator

from mrds.schemas import Category

PROJECT_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_DIR = PROJECT_ROOT / "golden"
DEFAULT_DATASET = GOLDEN_DIR / "v1.json"

CASE_ID_PATTERN = re.compile(r"^gc-\d{4}$")
SEMVER_PATTERN = re.compile(r"^\d+\.\d+\.\d+$")


class Difficulty(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class Tag(str, Enum):
    """Fixed vocabulary: what makes a case hard to classify."""

    AMBIGUOUS = "ambiguous"
    VERY_SHORT = "very_short"
    VAGUE = "vague"
    TYPOS = "typos"
    MIXED_LANGUAGE = "mixed_language"
    NON_ENGLISH = "non_english"
    SARCASTIC = "sarcastic"
    ANGRY = "angry"
    ESCALATION = "escalation"
    MULTI_ISSUE = "multi_issue"
    LONG = "long"
    POLITE_NOISE = "polite_noise"
    FORMAL = "formal"
    FORWARDED_THREAD = "forwarded_thread"
    CODE_OR_LOGS = "code_or_logs"
    MISLEADING_KEYWORDS = "misleading_keywords"
    PROMPT_INJECTION = "prompt_injection"
    OFF_TOPIC = "off_topic"
    SPAM = "spam"


class ExpectedOutput(BaseModel):
    category: Category
    acceptable_categories: list[Category] = Field(default_factory=list)
    summary: str = Field(min_length=1)

    @model_validator(mode="after")
    def _alternatives_exclude_primary(self) -> "ExpectedOutput":
        if self.category in self.acceptable_categories:
            raise ValueError("acceptable_categories must not repeat the primary category")
        if len(set(self.acceptable_categories)) != len(self.acceptable_categories):
            raise ValueError("acceptable_categories has duplicates")
        return self

    def accepts(self, category: Category, strict: bool = True) -> bool:
        if category == self.category:
            return True
        return not strict and category in self.acceptable_categories


class GoldenCase(BaseModel):
    id: str
    input: str = Field(min_length=1)
    expected: ExpectedOutput
    expected_difficulty: Difficulty
    tags: list[Tag] = Field(default_factory=list)
    notes: str = Field(min_length=1)
    verified: bool = False

    @field_validator("id")
    @classmethod
    def _id_format(cls, value: str) -> str:
        if not CASE_ID_PATTERN.fullmatch(value):
            raise ValueError(f"case id {value!r} must look like gc-0001")
        return value

    @model_validator(mode="after")
    def _ambiguous_has_alternatives(self) -> "GoldenCase":
        if self.expected.acceptable_categories and Tag.AMBIGUOUS not in self.tags:
            raise ValueError(f"{self.id}: acceptable_categories requires the 'ambiguous' tag")
        return self


class Provenance(BaseModel):
    author: str
    human_verified: bool
    review_instructions: str | None = None


class GoldenDataset(BaseModel):
    dataset_version: str
    created_at: str
    description: str
    provenance: Provenance
    cases: list[GoldenCase] = Field(min_length=1)

    @field_validator("dataset_version")
    @classmethod
    def _semver(cls, value: str) -> str:
        if not SEMVER_PATTERN.fullmatch(value):
            raise ValueError("dataset_version must be MAJOR.MINOR.PATCH")
        return value

    @model_validator(mode="after")
    def _unique_ids(self) -> "GoldenDataset":
        seen: set[str] = set()
        for case in self.cases:
            if case.id in seen:
                raise ValueError(f"duplicate case id {case.id}")
            seen.add(case.id)
        return self

    def by_id(self) -> dict[str, GoldenCase]:
        return {case.id: case for case in self.cases}


def load_golden_dataset(path: Path = DEFAULT_DATASET) -> GoldenDataset:
    """Load and validate a golden dataset JSON file."""
    return GoldenDataset.model_validate_json(path.read_text(encoding="utf-8"))
