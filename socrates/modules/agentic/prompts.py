"""Instruction text of the investigating arm.

The task prompt states the root construct and the one-tool-call reply format, the
correction prompt answers a malformed reply, and the budget and indexed-evidence
notices state the remaining calls and the absence of images. The wording is fixed
across cells so the grid varies availability and budget alone."""

AGENT_TASK_PROMPT = """You are investigating a failed GUI-agent execution to locate the earliest
consequential action: the first action that produced the failure the task checker reported.
Later symptoms, ordinary navigation and errors that were explicitly corrected are not that
action. Missing evidence is not positive evidence. Investigate with the tools below, then
commit to one action. Reply with exactly one tool call on its own line, using the 1-based
action numbers shown in the evidence:
INSPECT <action>
COMPARE <action> <action>
FIND <text>
FINISH <action>
INSPECT shows that action with its BEFORE and AFTER screenshots and its neighbouring actions.
COMPARE shows two actions with their AFTER screenshots. FIND searches the recorded action
text and returns matching action numbers without screenshots. FINISH ends the investigation
and names the action you judge responsible. Write no other text on the tool-call line."""

AGENT_CORRECTION = """The previous reply contained no valid tool call. Reply with exactly one
tool call line in the declared format."""

AGENT_BUDGET_NOTICE = 'Tool calls remaining: {remaining}. The investigation ends when they are used.'

AGENT_INDEXED_NOTICE = """The screenshots are withheld here. Every named state exists in the
record; use INSPECT or COMPARE to view the states you need."""