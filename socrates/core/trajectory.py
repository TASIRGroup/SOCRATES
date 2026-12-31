"""Adapter from recorded benchmark traces to the shared trajectory contract.

Each supported framework names its steps, screenshots and outcome differently.
The adapter reads the task-checker outcome, keeps the execution parameters of
each action, leaves out the agent's own reasoning and annotation fields, and
records the source framework with a digest of the original trace. Root review is
defined over task-checker failures, so an explicit outcome is required."""

import copy
import hashlib
import json

from .contracts import Step, Trajectory
from .coordinates import normalized_point

FRAMEWORKS = {'custom': 'custom_adb', 'custom_adb': 'custom_adb',
              'android_world': 'android_world', 'mobile_world': 'mobile_world'}
ACTION_METADATA = {'thought', 'raw_text', 'answer', 'pre_state', 'screen',
                   'recorded_at_ms', 'elapsed_since_previous_ms', 'teacher',
                   'feedback', 'root_step', 'reasonableness', 'impact'}


def execution_action(value, *, nested=False):
    if not isinstance(value, dict):
        raise ValueError('A recorded action must be an object')
    result = {k: copy.deepcopy(v) for k, v in value.items() if k not in ACTION_METADATA and k != 'raw'}
    answer = value.get('answer')
    if isinstance(answer, str):
        try:
            decoded = json.loads(answer)
        except ValueError:
            decoded = None
        position = decoded.get('position') if isinstance(decoded, dict) else None
        if isinstance(position, list) and len(position) == 2:
            point = normalized_point(*position)
            if point is not None and 'tap_position_normalized' not in result:
                result['tap_position_normalized'] = dict(x=point[0], y=point[1])
    if isinstance(value.get('raw'), dict):
        raw = execution_action(value['raw'], nested=True)
        if raw:
            result['raw'] = raw
    if not result and not nested:
        raise ValueError('The action contains no execution parameters')
    return result


def first(record, *keys):
    return next((record[k] for k in keys if record.get(k) is not None and record[k] != ''), None)


def failure_outcome(record):
    outcome = record.get('evaluator_outcome')
    if isinstance(outcome, dict):
        for key in ('success', 'task_success', 'is_successful'):
            if key in outcome:
                value = outcome[key]
                if isinstance(value, (bool, int, float)):
                    return float(value) < 1., copy.deepcopy(outcome)
    for key in ('provisional_task_success', 'task_success', 'is_successful'):
        value = record.get(key)
        if isinstance(value, (bool, int, float)):
            return float(value) < 1., {'success': float(value) >= 1., 'source_field': key,
                                     'status': record.get('evaluation_status'), 'error': record.get('error')}
    status = first(outcome if isinstance(outcome, dict) else record, 'status', 'evaluation_status')
    status = str(status or outcome or '').casefold()
    if status in ('failure', 'failed', 'success', 'passed', 'successful'):
        return status in ('failure', 'failed'), copy.deepcopy(outcome or {'status': status})
    raise ValueError('An explicit task-checker outcome is required; unknown is not failure')


def normalize_task_record(record, *, framework=None):
    framework = FRAMEWORKS.get(framework or first(record, 'benchmark_provider', 'benchmark', 'framework'))
    if framework is None:
        raise ValueError('Unsupported recorded-trajectory framework')
    failed, outcome = failure_outcome(record)
    if not failed:
        raise ValueError('Root review accepts task-checker failures only')
    raw_steps = record.get('steps')
    if not isinstance(raw_steps, list) or not raw_steps:
        raise ValueError('A failed task requires recorded steps')
    steps = []
    for raw in raw_steps:
        if not isinstance(raw, dict):
            raise ValueError('Recorded steps must be objects')
        action = first(raw, 'action', 'action_args')
        if not isinstance(action, dict):
            action = {k: raw[k] for k in ('action_type', 'action', 'x', 'y', 'text', 'arguments') if k in raw}
        elif not any(key in action for key in ('type', 'action_type', 'action')) and raw.get('action_type'):
            action = {'action_type': raw['action_type'], 'arguments': action}
        value = {k: copy.deepcopy(raw[k]) for k in Step.model_fields if k in raw}
        value.update(action=execution_action(action),
                     pre_screenshot=first(raw, 'pre_screenshot', 'screenshot_before', 'pre_image', 'before_image'),
                     post_screenshot=first(raw, 'post_screenshot', 'screenshot_after', 'post_image', 'after_image'),
                     source_step_number=first(raw, 'source_step_number', 'source_step_index'))
        for phase in ('pre', 'post'):
            elements = first(raw, f'ui_elements_{phase}', f'ui_tree_{phase}')
            if isinstance(elements, list):
                value[f'ui_elements_{phase}'] = copy.deepcopy(elements)
        steps.append(value)
    value = {k: copy.deepcopy(record[k]) for k in Trajectory.model_fields if k in record}
    provenance = dict(value.get('provenance') or {})
    provenance.update(framework=framework, source_ref=first(record, 'source_ref', 'trajectory_id', 'episode_id'),
        original_trace_sha256=hashlib.sha256(json.dumps(record, sort_keys=True, ensure_ascii=False,
            separators=(',', ':'), allow_nan=False).encode()).hexdigest(),
        source_manifest_sha256=first(record, 'source_manifest_sha256', 'manifest_sha256'))
    value.update(task_id=record.get('task_id'), episode_id=first(record, 'episode_id', 'trajectory_id', 'task_id'),
        instruction=first(record, 'instruction', 'task_goal', 'agent_instruction', 'scenario', 'task_scenario', 'goal'),
        evaluator_outcome=outcome, provenance=provenance, steps=steps)
    return Trajectory.model_validate(value)
