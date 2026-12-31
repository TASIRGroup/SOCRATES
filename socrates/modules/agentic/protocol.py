"""Protocol parameters of the autonomous-investigation baseline.

The baseline answers the same question as the frozen prior: which recorded action
first produced the failure. It differs in how it reaches an answer. The prior
reads the whole trajectory in a fixed query schedule, while this arm chooses its
own evidence accesses and decides when to stop. Evidence availability and the
tool-call budget are therefore the two declared factors of the comparison.
"""

from __future__ import annotations

from dataclasses import dataclass

AGENT_PROTOCOL = 'agentic-investigation'
EVIDENCE_REGIMES = ('full', 'indexed')
TOOLS = ('INSPECT', 'COMPARE', 'FIND', 'FINISH')
TOOL_BUDGETS = (4, 8, 16, 32)
MATCHED_BUDGET = 'matched'

# The frozen prior issues one direct readout and three event proposals, then one
# support query and one query per action for each retained event. Three retained
# events is its maximum, so this is the call count an equal-compute arm is given.
PRIOR_FIXED_CALLS = 7
PRIOR_CALLS_PER_STEP = 3


def matched_budget(step_count):
    return PRIOR_FIXED_CALLS + PRIOR_CALLS_PER_STEP * step_count


@dataclass(frozen=True)
class Investigation:
    """One cell of the evidence-availability by tool-budget grid."""

    evidence: str = 'full'
    tool_budget: int | str = 8

    def __post_init__(self):
        if self.evidence not in EVIDENCE_REGIMES:
            raise ValueError('Evidence regime must be full or indexed')
        if self.tool_budget != MATCHED_BUDGET and (
                type(self.tool_budget) is not int or self.tool_budget < 1):
            raise ValueError('Tool budget must be a positive integer or matched')

    @property
    def arm(self):
        return f'{self.evidence}/{self.tool_budget}'

    def resolved_budget(self, step_count):
        return matched_budget(step_count) if self.tool_budget == MATCHED_BUDGET else self.tool_budget


def grid(evidence=EVIDENCE_REGIMES, budgets=(*TOOL_BUDGETS, MATCHED_BUDGET)):
    """The full comparison grid, ordered so a sweep is reproducible."""
    return [Investigation(regime, budget) for regime in evidence for budget in budgets]