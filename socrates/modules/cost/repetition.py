"""Composition of the repetition feature group and its declared definitions.

The context, transition, layout, state-pair and page-run measurements are
extracted over one shared image cache and joined per action. All of them read the
executed prefix and the complete recorded execution only, and the equivalence
thresholds are recorded beside the fitted model."""

from functools import lru_cache

from .context import FEATURES as CONTEXT_FEATURES, CONFIG as CONTEXT_CONFIG, describe, trajectory_context
from .layout_cycles import FEATURES as LAYOUT_FEATURES, CONFIG as LAYOUT_CONFIG, layout_cycle_features
from .repeat_runs import RUN_FEATURES, repeat_run_features
from .transitions import FEATURES as TRANSITION_FEATURES, CONFIG as TRANSITION_CONFIG, transition_features
from .visual_loops import FEATURES as LOOP_FEATURES, visual_loop_features

FEATURES = (*CONTEXT_FEATURES, *TRANSITION_FEATURES, *LAYOUT_FEATURES, *LOOP_FEATURES, *RUN_FEATURES)
DEFINITIONS = {
    'repetition_source': 'Complete recorded execution, available before review; no human responses, timings or browsing',
    'state_equivalence': dict(CONTEXT_CONFIG),
    'transition_equivalence': dict(TRANSITION_CONFIG),
    'layout_equivalence': dict(LAYOUT_CONFIG),
    'repetition_groups': 'Fixed first representatives within each trajectory; group IDs are not model inputs',
    'repetition_cycles': 'Visual cycles: period one requires at least three states; period two requires two alternating rounds',
    'repetition_totals': 'Total state, layout, transition and state-pair occurrences in the recorded trajectory',
    'repetition_history': 'Previous occurrences, return gaps and novelty use executed-prefix history, not review history',
    'repetition_runs': 'Recorded page segment length, position, target concentration and unchanged fraction',
    'repetition_availability': 'Missing screenshots break runs and remain missing; observed zero is preserved',
}


def repetition_features(steps, action_features, *, compute_visual=True):
    if not compute_visual:
        return [dict.fromkeys(FEATURES) for _ in steps]
    evidence = []
    for step in steps:
        row = dict(step)
        row['pre_screenshot'] = step.get('pre_screenshot') or step.get('screenshot_before')
        row['post_screenshot'] = step.get('post_screenshot') or step.get('screenshot_after')
        row['action'] = step.get('action') or step.get('action_json') or {}
        if (step.get('cost_features') or {}).get('visual_available') is False:
            row['pre_screenshot'] = row['post_screenshot'] = None
        evidence.append(row)
    cached_describe = lru_cache(maxsize=None)(describe)
    audit = []
    context = trajectory_context(evidence, audit=audit, describe_image=cached_describe)
    groups = [context,
              transition_features(evidence, describe_image=cached_describe),
              layout_cycle_features(evidence, describe_image=cached_describe),
              visual_loop_features(evidence, describe_image=cached_describe),
              repeat_run_features(audit, action_features, describe_image=cached_describe)]
    return [{name: value for group in groups for name, value in group[i].items()} for i in range(len(steps))]
