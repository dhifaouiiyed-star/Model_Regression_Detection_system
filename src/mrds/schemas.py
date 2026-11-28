"""Pydantic schemas: the interface contract of the project."""

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class Category(str, Enum):
    """Classification categories."""

    BILLING = "billing"
    TECHNICAL = "technical"
    ACCOUNT = "account"
    GENERAL = "general"


class ClassificationResult(BaseModel):
    """What the LLM feature returns for one email. Also the JSON schema sent to Ollama."""

    category: Category
    summary: str = Field(
        min_length=1,
        description="One sentence describing the customer's issue.",
    )


class FewShotExample(BaseModel):
    """An input email paired with its expected classification."""

    input: str
    category: Category
    summary: str

    def expected_output(self) -> ClassificationResult:
        """The assistant answer for this example (without the input)."""
        return ClassificationResult(category=self.category, summary=self.summary)


class PromptConfig(BaseModel):
    """A versioned prompt, loaded from prompts/<version>.yaml."""

    version: str
    created_at: datetime  # required: a versioned artifact must state when it was made
    model: str
    system_prompt: str
    few_shot_examples: list[FewShotExample] = Field(default_factory=list)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)


class ClassificationMetadata(BaseModel):
    """Measurements for one call. None means Ollama did not report the value."""

    model: str
    prompt_version: str
    latency_ms: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_duration_ms: float | None = None
    # prompt processing + generation only: excludes model loading and Ollama's queue
    compute_ms: float | None = None


class ClassificationResponse(BaseModel):
    """A classification plus how it was produced."""

    result: ClassificationResult
    metadata: ClassificationMetadata
    raw_output: str | None = None
