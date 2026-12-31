"""Autonomous investigation of a failed execution, read out on the prior's scale.

The arm chooses its own evidence accesses and its own stopping point, which is
the capability the frozen prior does not have. Its terminal belief is read out
through the same single-token action-code softmax and the same entropy-uniform
smoothing as the prior, so the comparison varies the investigation and not the
readout or the prior transform.
"""

from __future__ import annotations

import time

from ..probability.backend import ContextCapacityError
from ..probability.distribution import smooth, softmax
from ..probability.prompts import CHOICE_PROMPT
from .evidence import EvidenceAlbum
from .prompts import AGENT_BUDGET_NOTICE, AGENT_CORRECTION, AGENT_TASK_PROMPT
from .protocol import AGENT_PROTOCOL, TOOLS, Investigation
from .tools import EvidenceTools


def parse_call(text, step_count):
    """The first line that is a well-formed tool call inside this trajectory."""
    for line in (text or '').splitlines():
        parts = line.strip().split()
        if not parts or parts[0].upper() not in TOOLS:
            continue
        tool, arguments = parts[0].upper(), parts[1:]
        if tool == 'FIND':
            query = ' '.join(arguments).strip()
            if query:
                return dict(tool=tool, arguments=[query])
            continue
        if len(arguments) != (2 if tool == 'COMPARE' else 1):
            continue
        try:
            numbers = [int(value) for value in arguments]
        except ValueError:
            continue
        if any(not 1 <= number <= step_count for number in numbers):
            continue
        if tool == 'COMPARE' and numbers[0] == numbers[1]:
            continue
        return dict(tool=tool, arguments=[number - 1 for number in numbers])
    return None


def render_call(call):
    if call['tool'] == 'FIND':
        return f"FIND {call['arguments'][0]}"
    return call['tool'] + ' ' + ' '.join(str(index + 1) for index in call['arguments'])


def transcript_content(transcript, *, images=True):
    content = [{"type": "text", "text": "Investigation so far"}]
    for entry in transcript:
        content.append({"type": "text", "text": "Call: " + (render_call(entry['call']) if entry['call'] else "invalid")})
        observation = entry['observation']
        if isinstance(observation, str):
            content.append({"type": "text", "text": observation})
        else:
            content.extend(item for item in observation if images or item['type'] != 'image')
    return content


def image_count(content):
    return sum(item['type'] == 'image' for item in content)


def investigate(backend, trajectory, media_dir, *, config=None):
    config = config or Investigation()
    album = EvidenceAlbum(trajectory, media_dir)
    tools = EvidenceTools(album)
    steps = len(trajectory.steps)
    budget = config.resolved_budget(steps)
    episode_id = trajectory.episode_id or trajectory.task_id
    codes = backend.codes(episode_id, steps)
    mapping = "\n".join(f"{code}: action {i + 1}" for i, code in enumerate(codes))
    base = album.content(config.evidence)
    clock = time.perf_counter
    generation_seconds = tool_seconds = 0.
    generation_calls = 0

    def ask(content, prompt):
        nonlocal generation_seconds, generation_calls
        started = clock()
        generation_calls += 1
        try:
            return backend.generate(content, prompt)
        finally:
            generation_seconds += clock() - started

    transcript, audit = [], []
    committed, terminated, with_images = None, 'budget_exhausted', True
    for turn in range(budget):
        prompt = AGENT_TASK_PROMPT + "\n" + AGENT_BUDGET_NOTICE.format(remaining=budget - turn)
        # Once the transcript reaches the context capacity it continues in the indexed
        # regime: the accumulated text is kept and the images are withheld for the
        # remaining turns. The termination reason records which regime the run ended in.
        try:
            text = ask(base + transcript_content(transcript, images=with_images), prompt)
        except ContextCapacityError:
            if not with_images:
                terminated = 'context_capacity'
                break
            with_images = False
            try:
                text = ask(base + transcript_content(transcript, images=False), prompt)
            except ContextCapacityError:
                terminated = 'context_capacity'
                break
        call = parse_call(text, steps)
        record = dict(turn=turn, output=text, call=call, valid=call is not None)
        audit.append(record)
        if call is None:
            transcript.append(dict(call=None, observation=AGENT_CORRECTION))
            continue
        if call['tool'] == 'FINISH':
            committed = call['arguments'][0]
            terminated = 'finish'
            break
        started = clock()
        observation = tools.execute(call)
        tool_seconds += clock() - started
        transcript.append(dict(call=call, observation=observation))

    readout_prompt = mapping + "\n" + CHOICE_PROMPT
    started = clock()
    try:
        scores = backend.scores(base + transcript_content(transcript, images=with_images), readout_prompt, codes)
    except ContextCapacityError:
        with_images = False
        scores = backend.scores(base + transcript_content(transcript, images=False), readout_prompt, codes)
    readout_seconds = clock() - started
    transcript_images = image_count(transcript_content(transcript))
    dropped = 0 if with_images else transcript_images
    identity = dict(getattr(backend, 'identity', {}))
    direct = softmax(scores)
    return dict(protocol=AGENT_PROTOCOL, arm=config.arm, evidence=config.evidence, tool_budget=budget,
                episode_id=episode_id, pmf=smooth(direct), direct=direct, direct_scores=scores,
                action_codes=list(codes), committed_step=committed, terminated=terminated,
                turns=len(audit), invalid_calls=sum(not r['valid'] for r in audit),
                tool_calls={tool: sum(r['valid'] and r['call']['tool'] == tool for r in audit) for tool in TOOLS},
                transcript_images_dropped=dropped,
                terminal_evidence_images=image_count(base) + (transcript_images if with_images else 0),
                transcript=audit, model=identity.get('model'),
                model_identity=identity or 'test_backend', optimizer_updates=0,
                model_calls=dict(generation=generation_calls, readout=1),
                seconds=dict(generation=generation_seconds, tools=tool_seconds, readout=readout_seconds,
                             total=generation_seconds + tool_seconds + readout_seconds))