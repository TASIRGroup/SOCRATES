"""Assembly of the per-checkpoint feature row.

The evidence, action, repetition and region groups are extracted over the whole
recorded trajectory and joined into one row per action in the declared column
order. Values supplied with the recording are used where the contract admits
them, and the reviewer identifier enters as a categorical input so one estimator
serves every reviewer."""

from ...core.actions import action_fields
from ...core.coordinates import image_dimensions
from ...core.numbers import finite
from .evidence import apply_availability, review_cost_features_from_step
from .repetition import FEATURES as REPETITION_FEATURES, repetition_features
from .regions import FEATURES as REGION_FEATURES, regional_trajectory_features
from .schema import CATEGORICAL, FEATURE_NAMES, NUMERIC


def checkpoint_features(step, *, application_id=None, compute_visual=True, history=None, cache=None, instruction=None):
    size = step.get('pre_image_size') or image_dimensions(
        step.get('pre_screenshot') or step.get('screenshot_before'))
    action = action_fields(step.get('action') or step.get('action_json') or {},
                           image_size=size, episode_id=step.get('episode_id', ''))
    point = (action['action_x'], action['action_y']) if action.get('action_x') is not None else None
    measured = review_cost_features_from_step(step, ordinal=len(history or ()),
        compute_missing_visual=compute_visual, history=history or (), cache=cache,
        point=point, instruction=instruction).to_dict()
    row = {n: measured.get(n) for n in NUMERIC}
    row.update(action)
    row.update(pre_available=float(bool(step.get('pre_screenshot') or step.get('screenshot_before'))),
               post_available=float(bool(step.get('post_screenshot') or step.get('screenshot_after'))),
               post_source=step.get('post_image_source'),
               application_id=step.get('application_id') or step.get('app_id') or step.get('package_name')
                   or step.get('package') or row.get('application_id') or application_id)

    if history is not None:
        history.append(measured['_history'])
    return {**{n:finite(row.get(n)) for n in NUMERIC},
            **{n:str(row[n]) if row.get(n) not in (None, '') else None for n in CATEGORICAL if n != 'reviewer_id'}}


def trajectory_features(steps, *, application_id=None, compute_visual=True, instruction=None):
    steps = list(steps)
    rows, history, cache, app = [], [], {}, application_id
    for step in steps:
        explicit = action_fields(step.get('action') or step.get('action_json') or {}).get('application_id')
        app = step.get('application_id') or explicit or app
        rows.append(checkpoint_features(step, application_id=app, compute_visual=compute_visual,
                                       history=history, cache=cache, instruction=instruction))
    repeats = repetition_features(steps, rows, compute_visual=compute_visual)
    regions = regional_trajectory_features(steps, instruction, compute_visual=compute_visual)
    for step, row, repeated, region in zip(steps, rows, repeats, regions):
        recorded = step.get('cost_features') or {}
        for name in (*REPETITION_FEATURES, *REGION_FEATURES):
            supplied = finite(recorded.get(name, step.get(name)))
            row[name] = supplied if supplied is not None else finite(repeated.get(name, region.get(name)))
        row.update(apply_availability(row, recorded))
    return rows


def feature_row(features, reviewer_id):
    if not reviewer_id or not str(reviewer_id).strip():
        raise ValueError('Cost prediction requires a reviewer ID')
    features = apply_availability(features)
    values = [finite(features.get(n)) for n in NUMERIC]
    return [*(float('nan') if v is None else v for v in values),
            *(int(v is None) for v in values),
            *(str(reviewer_id) if n == 'reviewer_id' else str(features.get(n) or '__MISSING__')
              for n in CATEGORICAL)]
