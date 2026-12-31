"""Reference-label contracts for the screened trajectory pool.

A root is the earliest consequential action of a failed execution. Annotators
mark the action they judge consequential from the recorded evidence; that
judgment becomes a scorable root only once it is confirmed against the failure,
so an annotated consequential action and a causally verified root are two
distinct states of one record.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

LabelType = Literal['ROOT_STEP', 'ROOT_INTERVAL', 'NO_ROOT', 'INVALID_ENVIRONMENT', 'UNDECIDABLE']
LABEL_TYPES = ('ROOT_STEP', 'ROOT_INTERVAL', 'NO_ROOT', 'INVALID_ENVIRONMENT', 'UNDECIDABLE')

# Categories outside the exact-root denominator, each naming the property of the
# failure that prevents one earliest consequential action from being scored.
EXCLUSION_REASONS = {
    'ROOT_INTERVAL': 'several actions are jointly consequential',
    'NO_ROOT': 'visible evidence in the failed trajectory does not support a single root',
    'INVALID_ENVIRONMENT': 'the failure originates outside the recorded actions',
    'UNDECIDABLE': 'the recorded evidence does not determine a root',
}

ROOT_CONSTRUCT = dict(
    annotated_consequential_action='the earliest action an annotator judges to have produced the failure, '
                                   'read from the recorded screenshots and actions',
    causally_verified_root='an annotated consequential action confirmed against the failure by the '
                           'verification evidence recorded for that episode',
    scoring_rule='only a causally verified ROOT_STEP defines a scorable localization target')


class Judgment(BaseModel):
    """One annotator's independent reading of a trajectory."""

    model_config = ConfigDict(extra='forbid')
    annotator_id: str = Field(min_length=1)
    label_type: LabelType
    step_index: int | None = Field(default=None, ge=0)
    candidate_indices: list[int] | None = None

    @model_validator(mode='after')
    def location_matches_category(self):
        if self.label_type == 'ROOT_STEP':
            if self.step_index is None or self.candidate_indices is not None:
                raise ValueError('ROOT_STEP requires one step index and no candidate interval')
        elif self.label_type == 'ROOT_INTERVAL':
            indices = self.candidate_indices
            if self.step_index is not None or not indices or len(indices) < 2:
                raise ValueError('ROOT_INTERVAL requires two or more candidate indices and no single step')
            if any(type(i) is not int or i < 0 for i in indices) or indices != sorted(set(indices)):
                raise ValueError('Candidate indices must be distinct, ordered and zero-based')
        elif self.step_index is not None or self.candidate_indices is not None:
            raise ValueError(f'{self.label_type} carries no root location')
        return self


class Verification(BaseModel):
    """The evidence confirming that the annotated action produces the failure."""

    model_config = ConfigDict(extra='forbid')
    method: str = Field(min_length=1)
    evidence: str = Field(min_length=1)


class Annotation(BaseModel):
    model_config = ConfigDict(extra='forbid')
    episode_id: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    initial_judgments: list[Judgment] = Field(default_factory=list)
    adjudicated: Judgment | None = None
    verification: Verification | None = None

    @model_validator(mode='after')
    def two_independent_readings(self):
        people = [j.annotator_id for j in self.initial_judgments]
        if len(people) > 2 or len(set(people)) != len(people):
            raise ValueError('Initial judgments come from at most two distinct annotators')
        return self


class ParticipantBackground(BaseModel):
    """Reviewer experience recorded before the study sessions."""

    model_config = ConfigDict(extra='forbid')
    participant: str = Field(min_length=1)
    occupation: str = Field(min_length=1)
    software_years: float = Field(ge=0)
    gui_agent_years: float = Field(ge=0)
    debugging_frequency: Literal['daily', 'weekly', 'monthly', 'rarely']
