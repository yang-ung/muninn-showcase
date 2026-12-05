"""Validated JSON contracts shared by the orchestrator's role calls."""
import json
import re
from typing import Annotated, Literal
from urllib.parse import urlsplit

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from ..vault import Identifier, Relation
from ..evidence import CriterionResult


def parse_json(text: str) -> dict:
    text = text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1)
    result = json.loads(text)
    if not isinstance(result, dict):
        raise ValueError("Role JSON output must be an object")
    return result


class OutputModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class WriterOutput(OutputModel):
    content: str = Field(min_length=1, pattern=r'\S')
    notes: str


class ReviewIssue(OutputModel):
    severity: Literal["high", "medium", "low"]
    file: str
    detail: str = Field(min_length=1)


class MemoryFeedback(OutputModel):
    note_id: Identifier
    verdict: Literal["helpful", "irrelevant", "wrong"]
    reason: str


class JudgeIssue(OutputModel):
    severity: Literal["high", "medium", "low"]
    detail: str = Field(min_length=1)


class JudgeOutput(OutputModel):
    criteria: list[CriterionResult] = Field(default_factory=list)
    verdict: Literal["approve", "changes"]
    quality: int = Field(ge=1, le=5)
    acceptance_met: list[bool]
    issues: list[JudgeIssue]
    summary: str
    memory: list[MemoryFeedback] = Field(default_factory=list)
    missing_memory: str = ""


class Lesson(OutputModel):
    title: str = Field(min_length=1)
    body: str = Field(min_length=1)
    scope: str = Field(pattern=r"^(shared|agent:[a-zA-Z0-9_-]+)$")
    relations: list[Relation] = Field(default_factory=list)


class LessonOutput(OutputModel):
    lessons: list[Lesson] = Field(max_length=3)


class ReviewOutput(OutputModel):
    criteria: list[CriterionResult] = Field(default_factory=list)
    verdict: Literal["approve", "changes"]
    quality: int = Field(ge=1, le=5)
    acceptance_met: list[bool]
    issues: list[ReviewIssue]
    summary: str
    memory: list[MemoryFeedback] = Field(default_factory=list)
    missing_memory: str = ""


def source_url(value: str) -> str:
    parts = urlsplit(value)
    if parts.scheme not in ('http', 'https') or not parts.hostname or any(c.isspace() for c in value):
        raise ValueError('Source must be an HTTP(S) URL with a host')
    return value


SourceURL = Annotated[str, AfterValidator(source_url)]


class ResearchSource(OutputModel):
    title: str = Field(min_length=1)
    url: SourceURL


class ResearchKnowledge(OutputModel):
    title: str = Field(min_length=1)
    body: str = Field(min_length=1)
    sources: list[SourceURL] = Field(min_length=1)


class ResearchOutput(OutputModel):
    answer: str = Field(min_length=1)
    sources: list[ResearchSource]
    knowledge: list[ResearchKnowledge]


class CuratorJudgment(OutputModel):
    target: Identifier
    relation: Literal["duplicate", "supersedes", "contradicts", "related", "unrelated"]
    reason: str = Field(min_length=1)


class CuratorOutput(OutputModel):
    judgments: list[CuratorJudgment]
