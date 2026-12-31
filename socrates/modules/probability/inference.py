"""The fixed query schedule that produces one probability per recorded action.

One direct read selects an action code, three proposal reads name candidate
failure events, and each retained event is verified once for support and once
per candidate action. Direct, MConfidence, and MTransition all apply the same
entropy-uniform smoothing operator so proper-scoring comparisons stay symmetric,
while retaining the unsmoothed distributions for diagnostics."""

import time

from .distribution import combine, confidence_mixture, smooth, softmax
from .evidence import trajectory_content
from .prompts import PRIMARY_PROMPT, ALTERNATIVE_PROMPT, VERIFY_PROMPT, TRANSITION_PROMPT, CHOICE_PROMPT


def infer(backend, trajectory, root):
    content, bindings = trajectory_content(trajectory, root)
    episode_id = trajectory.episode_id or trajectory.task_id
    codes = backend.codes(episode_id, len(bindings))
    mapping = "\n".join(f"{code}: action {i+1}" for i, code in enumerate(codes))
    clock = time.perf_counter
    started = clock()
    direct_scores = backend.scores(content, mapping + "\n" + CHOICE_PROMPT, codes)
    direct_seconds = clock() - started
    base = softmax(direct_scores)
    proposals, components, support, audit = [], [], [], []
    proposal_seconds = verification_seconds = 0.
    for _ in range(3):
        prompt = PRIMARY_PROMPT if not proposals else ALTERNATIVE_PROMPT + "\n\n".join(
            f"Hypothesis {i+1}: {text}" for i, text in enumerate(proposals))
        started = clock()
        event = backend.generate(content, prompt).strip()
        proposal_seconds += clock() - started
        proposals.append(event)
        if not event or event.upper().startswith(("NO_SUPPORTED_EVENT", "NO_ALTERNATIVE")):
            audit.append(dict(proposal=event, retained=False))
            continue
        started = clock()
        support_pair = backend.scores(content, "Proposed event:\n" + event + "\n" + VERIFY_PROMPT, ["Yes", "No"])
        support.append(support_pair[0] - support_pair[1])
        scores, action_pairs = [], []
        for candidate in bindings:
            pair = backend.scores(content, "Proposed event:\n" + event + "\n" + candidate + "\n" + TRANSITION_PROMPT, ["Yes", "No"])
            scores.append(pair[0] - pair[1])
            action_pairs.append(pair)
        verification_seconds += clock() - started
        components.append(softmax(scores))
        audit.append(dict(proposal=event, retained=True, support_yes_no_logits=support_pair,
                          action_scores=scores, action_yes_no_logits=action_pairs))
    confidence = confidence_mixture(base, components, support)
    identity = dict(getattr(backend, "identity", {}))
    return {"pmf": smooth(combine(base, components, support)),
            "direct": smooth(base), "direct_raw": base,
            "mconfidence": smooth(confidence["pmf"]), "mconfidence_raw": confidence["pmf"],
            "confidence_mixture": confidence,
            "event_pmfs": components, "event_support": support, "proposals": proposals,
            "events": audit, "episode_id": episode_id, "action_codes": list(codes), "direct_scores": direct_scores,
            "model": identity.get("model"),
            "model_identity": identity or "test_backend", "optimizer_updates": 0,
            "readout_seconds": dict(direct=direct_seconds, proposals=proposal_seconds,
                                    verification=verification_seconds,
                                    total=direct_seconds + proposal_seconds + verification_seconds),
            "readout_calls": dict(direct=1, proposals=3, verification=len(components) * (1 + len(bindings)))}
