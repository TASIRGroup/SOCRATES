"""The prompt templates of the prior's query schedule.

The choice read asks for one listed action code, the proposal reads ask for a
semantic failure event, and the support and transition reads ask Yes or No about
one event and one candidate action. Every scored answer is a single token, so a
readout is a distribution over a declared set rather than parsed free text."""

PRIMARY_PROMPT = """Read the task and ALL original screenshots and actions. Propose the single
most supported failure event that could explain the final task failure. State the exact task
requirement, affected entity/property, actual deviation, visible support and contradiction,
later correction, and what remains unknown. Describe the event semantically without action
indices, state IDs or answer codes. Do not combine unrelated errors. If no supported event can
be identified, output exactly NO_SUPPORTED_EVENT. Fit within 320 tokens."""
ALTERNATIVE_PROMPT = """Read the task and ALL original screenshots and actions. Given the prior
hypotheses below, propose ONE materially different supported failure event. It must concern a
different entity/property, operation, or causal interpretation rather than paraphrasing an
earlier event. Include visible support, contradiction, later correction and unknowns. Do not
use action indices, state IDs or answer codes. If there is no distinct supported alternative,
output exactly NO_ALTERNATIVE. Fit within 320 tokens.

Prior hypotheses:
"""
VERIFY_PROMPT = """Judge whether the proposed event is a well-supported PRIMARY explanation of
the final task failure. Check the complete original screenshots and actions. A locally wrong
but corrected action, downstream symptom, unsupported omission, or event contradicted by later
states is not a supported primary explanation. Missing evidence is not positive evidence.
Answer exactly Yes or No, without explanation."""

TRANSITION_PROMPT = """Decide whether the ONE candidate action below is the action that actually
introduced or committed the proposed failure event. Check its bound BEFORE and AFTER states
against the complete visual trajectory, task and later actions.
Answer Yes when the evidence supports this action as the first critical deviation for that
event. Answer No if it merely prepared an operation, exposed an inherited error, or was
explicitly corrected before the relevant outcome. An incorrect configuration may itself
introduce an error; do not automatically prefer either setup or confirmation. Distinguish
temporary editing, cancellation, saving, executing, copying and pasting using actual results.
For an omitted requirement, an executed departure/termination can be responsible only when
the evidence supports leaving that requirement unmet. Do not invent an unexecuted action.
The proposed event is model-generated and may be wrong. Contradictory or missing evidence
does not establish responsibility. Answer exactly Yes or No, without explanation."""

CHOICE_PROMPT = (
    "Select the earliest critical deviation supported by visible evidence and relevant to "
    "the final task failure. Compare every action, distinguish normal navigation, downstream "
    "symptoms and explicitly recovered errors. Do not prefer a position merely because it "
    "is early or final. Return exactly one listed bracket-free step code and no other text."
)
