from graphlib import TopologicalSorter, CycleError
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, model_serializer, model_validator

from ..vault import Identifier, Relation


class Task(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: Identifier
    role: Literal["developer", "researcher", "writer"]
    title: str = Field(min_length=1, max_length=50)
    goal: str = Field(min_length=1)
    memory_queries: list[str] = Field(default_factory=list, max_length=3)
    depends_on: list[Identifier] = Field(default_factory=list)
    acceptance: list[str] = Field(min_length=1)
    checks: list[str] = Field(default_factory=list)
    review: bool = True
    judge: bool = True

    @model_serializer(mode="wrap")
    def serialize_task(self, handler):
        data = handler(self)
        if self.role != "developer":
            data.pop("checks", None)
        return data

    @model_validator(mode="before")
    @classmethod
    def developer_checks_only(cls, values):
        if isinstance(values, dict) and values.get("role") != "developer" and "checks" in values:
            raise ValueError("checks are only allowed for developer tasks")
        return values

    @model_validator(mode="after")
    def nonempty(self):
        if not self.title.strip():
            raise ValueError("Task title cannot be blank")
        if any(not s.strip() for s in self.acceptance + self.checks + self.memory_queries):
            raise ValueError("Acceptance, check and memory query entries cannot be blank")
        return self


class MemoryProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["me", "project", "lesson", "knowledge", "agent"]
    title: str = Field(min_length=1)
    body: str
    scope: str = Field(default="shared", pattern=r"^(shared|agent:[a-zA-Z0-9_-]+)$")
    relations: list[Relation] = Field(default_factory=list)


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    summary: str = Field(min_length=1)
    tasks: list[Task]
    memory_proposals: list[MemoryProposal] = Field(default_factory=list)

    @model_validator(mode="after")
    def repo_relative_paths(self, info: ValidationInfo):
        repo_paths = (info.context or {}).get('repo_paths', ())
        for task in self.tasks:
            if any(path in text for path in repo_paths for text in [task.goal, *task.checks]):
                raise ValueError(f'Use repo-relative paths in goal/checks for {task.id}; do not include the repo absolute path')
        return self

    @model_validator(mode="after")
    def valid_graph(self):
        ids = [task.id for task in self.tasks]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate task ID")
        for task in self.tasks:
            if set(task.depends_on) - set(ids):
                raise ValueError(f"Unknown dependency in {task.id}")
        try:
            self.ordered()
        except CycleError as error:
            raise ValueError("Cyclic dependencies") from error
        return self

    def ordered(self):
        by_id = {task.id: task for task in self.tasks}
        order = TopologicalSorter({t.id: t.depends_on for t in self.tasks}).static_order()
        return [by_id[i] for i in order]
