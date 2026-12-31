"""Input contracts for a recorded failed execution and its evidence channels.

A trajectory carries the instruction, the environment and agent configuration,
the task-checker outcome and one record per action with its before and after
screenshots, interface structure, checker conditions and agent signals. The
models forbid undeclared fields, so the evidence a stage may read is exactly the
evidence named here. Screenshot references resolve inside the configured media
directory."""

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat


class CheckerCondition(BaseModel):
    model_config = ConfigDict(extra="forbid")
    predicate: str
    target: str | None = None


class CheckerEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    available: bool | None = None
    conditions: list[CheckerCondition] | None = None


class AgentSignals(BaseModel):
    model_config = ConfigDict(extra="forbid")
    available: bool | None = None
    action_confidence: FiniteFloat | None = Field(default=None, ge=0, le=1)
    candidate_count: int | None = Field(default=None, ge=0)
    retry_count: int | None = Field(default=None, ge=0)
    context_steps: list[int] | None = None


class Step(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: dict[str, Any]
    source_step_number: int | None = None
    pre_screenshot: str | None = None
    post_screenshot: str | None = None
    application_id: str | None = None
    ui_elements_pre: list | None = None
    ui_elements_post: list | None = None
    checker_evidence: CheckerEvidence | None = None
    agent_signals: AgentSignals | None = None
    dependency_steps: list[int] | None = None
    post_image_source: str | None = None
    cost_features: dict[str, float | bool | None] = Field(default_factory=dict)


class Trajectory(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task_id: str = Field(min_length=1)
    episode_id: str | None = Field(default=None, min_length=1)
    duplicate_group_id: str | None = Field(default=None, min_length=1)
    provenance: dict[str, Any] | None = None
    instruction: str = Field(min_length=1)
    task_family: str | None = None
    environment_version: str | None = None
    agent_configuration: dict[str, Any] | None = None
    evaluator_outcome: str | dict[str, Any] | None = None
    review_group: Literal["timing", "interactive"] | None = None
    steps: list[Step] = Field(min_length=1, max_length=256)


def media_path(root, reference):
    root = Path(root).resolve()
    path = (root / reference).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Screenshot must be an existing file inside the configured media directory")
    if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
        raise ValueError("Unsupported screenshot type")
    return path


def feature_steps(trajectory, root):
    rows = []
    for step in trajectory.steps:
        row = step.model_dump()
        for key in ("pre_screenshot", "post_screenshot"):
            if row[key]:
                row[key] = str(media_path(root, row[key]))
        rows.append(row)
    return rows
