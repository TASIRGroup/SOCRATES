"""The fixed allocation and admissibility rules of the formal studies.

One hundred trajectories are allocated by seed into the A and B annotation folds
and the held-out H pool, with declared short, medium and long counts and a
duplicate-content group for every episode. A study is admitted with six
reviewers, the eight-query budget, the prior identity and, for interactive
review on H, the A-trained cost predictions. The controlled crossover comparison
adds matched halves and a counterbalanced arm order."""

import copy
import math
import random

from ..core.numbers import positive
from ..core.partitions import validate_duplicate_partitions

ALLOCATION_PROTOCOL = 'socrates-allocation'
STRATA = {'A': (8, 9, 8), 'B': (8, 9, 8), 'S': (16, 18, 16), 'H': (16, 18, 16)}
HALVES = ('H_a', 'H_b')
CONTROL_POLICIES = ('probability', 'midpoint', 'scan')
ARM_ASSIGNMENT_VERSION = 'counterbalanced-crossover'


def allocation_roster(allocation, trajectories):
    if not allocation or allocation.get('protocol') != ALLOCATION_PROTOCOL or allocation.get('seed') != 17:
        raise ValueError(f'Provide the fixed {ALLOCATION_PROTOCOL} allocation with seed 17')
    groups, tasks = allocation.get('groups', {}), allocation.get('tasks', {})
    for group, counts in STRATA.items():
        ids = groups.get(group, [])
        if len(ids) != sum(counts) or len(set(ids)) != len(ids):
            raise ValueError(f'{group} requires {sum(counts)} distinct trajectories')
    a, b, s, h = (set(groups[g]) for g in ('A', 'B', 'S', 'H'))
    if a & b or s != a | b or s & h or set(tasks) != s | h:
        raise ValueError('A/B must partition S, and S/H must be disjoint')
    if len(set(tasks.values())) != 100 or any(not isinstance(t, str) or not t.strip() for t in tasks.values()):
        raise ValueError('The allocation requires 100 distinct nonempty task identities')
    duplicates = allocation.get('duplicate_groups')
    if (not isinstance(duplicates, dict) or set(duplicates) != set(tasks) or
            any(not isinstance(g, str) or not g.strip() for g in duplicates.values())):
        raise ValueError('Declare a duplicate-content group for every formal trajectory, including unique traces')
    validate_duplicate_partitions((duplicates[eid], 'A' if eid in a else 'B' if eid in b else 'H') for eid in tasks)
    for eid, task in tasks.items():
        if eid not in trajectories or trajectories[eid]['task_id'] != task:
            raise ValueError('Import all 100 trajectories matching the fixed allocation first')
        recorded_group = trajectories[eid].get('duplicate_group_id')
        if recorded_group is not None and recorded_group != duplicates[eid]:
            raise ValueError('Trajectory duplicate-content group conflicts with its fixed allocation')
        role = trajectories[eid].get('review_group')
        if role and role != ('interactive' if eid in h else 'timing'):
            raise ValueError('Trajectory review group conflicts with the fixed allocation')
    for group, counts in STRATA.items():
        lengths = [len(trajectories[eid]['steps']) for eid in groups[group]]
        actual = tuple(sum(lo <= n <= hi for n in lengths) for lo, hi in ((1, 10), (11, 30), (31, 256)))
        if actual != counts:
            raise ValueError(f'{group} requires short/medium/long counts {counts}, received {actual}')
    # The crossover compares two policies on the same reviewer, so each half of H
    # must carry the matched length profile independently.
    if any(g in groups for g in HALVES):
        halves = [groups.get(g, []) for g in HALVES]
        if any(len(ids) != 25 or len(set(ids)) != 25 for ids in halves):
            raise ValueError('H_a and H_b each require 25 distinct trajectories')
        if set(halves[0]) & set(halves[1]) or set(halves[0]) | set(halves[1]) != h:
            raise ValueError('H_a and H_b must partition H')
        for group, ids in zip(HALVES, halves):
            lengths = [len(trajectories[eid]['steps']) for eid in ids]
            actual = tuple(sum(lo <= n <= hi for n in lengths) for lo, hi in ((1, 10), (11, 30), (31, 256)))
            if actual != (8, 9, 8):
                raise ValueError(f'{group} requires short/medium/long counts (8, 9, 8), received {actual}')
    return groups, tasks


def arm_assignment(participants, control_policy, seed=17):
    """Split the reviewers evenly between the two orders of the crossover.

    Half of the reviewers meet the cost-aware policy on H_a and half meet it on
    H_b, so a practice or fatigue trend across the session does not fall on one
    policy. The draw is seeded, not tied to the order reviewers join.
    """
    order = sorted(participants)
    if len(order) % 2:
        raise ValueError('Counterbalancing requires an even number of reviewers')
    random.Random(seed).shuffle(order)
    first = set(order[:len(order) // 2])
    return {p: dict(direction='dp_first' if p in first else 'dp_second',
                    arms={half: ('dp' if (half == 'H_a') == (p in first) else control_policy)
                          for half in HALVES})
            for p in order}


def final_pmf(values, count):
    if (not isinstance(values, list) or len(values) != count or
            any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in values) or
            not math.isclose(sum(values), 1., rel_tol=0., abs_tol=1e-9)):
        raise ValueError('Supply one final normalized MTransition probability per step; no smoothing is reapplied')
    return list(values)


def validate_study(value, trajectories, existing_studies=()):
    value = copy.deepcopy(value)
    people = value['participants']
    if len(people) != 6 or len(set(people)) != 6 or any(not p.strip() or p != p.strip() for p in people):
        raise ValueError('Formal studies require six distinct nonempty reviewer IDs')
    if value['seed'] != 17 or value['query_budget'] != 8:
        raise ValueError('Formal studies use seed 17 and the fixed eight-query interactive budget')
    group = 'H' if value['mode'] == 'interactive' else value['fold']
    if group not in ('A', 'B', 'H') or value['mode'] == 'interactive' and value['fold'] is not None:
        raise ValueError('Select A/B for step timing or H without a cost fold for interactive review')
    if group == 'H' and value.get('seconds_budget') is not None:
        raise ValueError('Interactive review uses eight queries without an additional time budget')
    inputs = value.get('frozen_inputs') or {}
    allocation = value.get('allocation') or inputs.get('allocation')
    if value.get('allocation') and inputs.get('allocation') and value['allocation'] != inputs['allocation']:
        raise ValueError('Runtime inputs and study must use the same fixed allocation')
    groups, tasks = allocation_roster(allocation, trajectories)
    ids = value['trajectory_ids'] or groups[group]
    if len(ids) != len(groups[group]) or set(ids) != set(groups[group]):
        raise ValueError('The study roster must exactly match its fixed A25, B25 or H50 group')
    exclusion_fields = ('practice_task_ids', 'prompt_development_task_ids')
    exclusions = {field: set(value.get(field, [])) | set(allocation.get(field, [])) | set(inputs.get(field, []))
                  for field in exclusion_fields}
    for previous in existing_studies:
        old = previous.get('allocation')
        if old and set(old.get('tasks', {})) & set(tasks):
            if old != allocation or set(previous['participants']) != set(people):
                raise ValueError('Studies sharing the trajectory pool must retain the same allocation and six reviewers')
            for field in exclusion_fields:
                exclusions[field].update(previous.get(field, []))
                exclusions[field].update(old.get(field, []))
                exclusions[field].update((previous.get('frozen_inputs') or {}).get(field, []))
    for field, excluded in exclusions.items():
        overlap = excluded & set(tasks.values())
        if overlap:
            kind = 'practice-task' if field == 'practice_task_ids' else 'prompt-development-task'
            raise ValueError(f'Formal A/B/H tasks must not occur in the {kind} roster: {", ".join(sorted(overlap))}')
    if not isinstance(inputs.get('probability_identity'), str) or not inputs['probability_identity'].strip():
        raise ValueError('Provide the MTransition probability artifact identity')
    if inputs.get('probability_method', 'MTransition') != 'MTransition':
        raise ValueError('Formal studies use the MTransition prior')
    transform = dict(kind='entropy_uniform', maximum_mix=.2)
    if inputs.get('prior_transform_applied', transform) != transform:
        raise ValueError('The final prior must use the entropy-uniform smoothing configuration')
    rows = inputs.get('episodes', {})
    if set(rows) != set(ids):
        raise ValueError('Provide runtime inputs for exactly the selected study roster')
    if group == 'H':
        fit = inputs.get('cost_fit_task_ids', [])
        if (inputs.get('cost_fit_fold') != 'A' or len(fit) != 25 or len(set(fit)) != 25 or
                set(fit) != {tasks[eid] for eid in groups['A']}):
            raise ValueError('Interactive cost-training tasks must exactly match the isolated A25 task roster')
        if not isinstance(inputs.get('cost_identity'), str) or not inputs['cost_identity'].strip():
            raise ValueError('Provide the A-trained CatBoost cost artifact identity')
        if inputs.get('cost_model_family', 'catboost') != 'catboost' or inputs.get('reviewer_multipliers'):
            raise ValueError('Interactive review requires reviewer-aware CatBoost predictions, not reviewer multipliers')
    prepared = {}
    for eid in ids:
        n, item = len(trajectories[eid]['steps']), rows[eid]
        prepared[eid] = dict(pmf=final_pmf(item.get('pmf'), n))
        if group == 'H':
            costs = item.get('costs', {})
            if not isinstance(costs, dict) or set(costs) != set(people):
                raise ValueError('Interactive review requires a complete cost vector for each of the six reviewers')
            prepared[eid]['costs'] = {p: positive(costs[p], n).tolist() for p in people}
    control = value.get('control_policy')
    protocol = 'interactive-review' if group == 'H' else 'step-timing'
    if control is not None:
        if group != 'H' or control not in CONTROL_POLICIES:
            raise ValueError('The controlled comparison runs on H against probability, midpoint or scan')
        if not all(g in groups for g in HALVES):
            raise ValueError('The controlled comparison requires the matched H_a and H_b halves')
        # Both arms present the same evidence and the same guidance, so the arms
        # differ in the checkpoint-selection rule alone.
        if not inputs.get('guidance_shown', True):
            raise ValueError('The controlled comparison shows identical guidance in both arms')
        inputs['guidance_shown'] = True
        value.update(control_policy=control, guidance_shown=True,
                     arm_assignment=arm_assignment(people, control, value['seed']),
                     arm_assignment_version=ARM_ASSIGNMENT_VERSION,
                     halves={g: list(groups[g]) for g in HALVES})
        protocol = 'interactive-crossover'
    value.update(allocation=allocation, trajectory_ids=list(groups[group]),
                 **{field: sorted(excluded) for field, excluded in exclusions.items()},
                 frozen_inputs={**inputs, 'episodes': prepared, 'prior_transform_applied': transform},
                 protocol=protocol,
                 configuration_version='socrates-study', block_size=5)
    return value
