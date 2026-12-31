"""The repetition group: complete cycles and prefix counts, page runs and target identity, separation from state equivalence, distinct availability masks, and one contract across training, serving and the saved model."""

import copy
import json
import math

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from socrates.core.contracts import Trajectory, feature_steps
from socrates.modules.cost import FEATURE_NAMES, FEATURE_VERSION, ReviewerCostModel, feature_row, trajectory_features
from socrates.modules.cost.repetition import FEATURES
from socrates.web.server import create_app


def pictures(tmp_path):
    rng = np.random.default_rng(17)
    images = [rng.integers(20, 80, (256, 128, 3), dtype=np.uint8),
              rng.integers(180, 240, (256, 128, 3), dtype=np.uint8)]
    changed = images[0].copy()
    changed[96:128, 32:80] = 255-changed[96:128, 32:80]
    clock = images[0].copy()
    clock[:7] = 255
    result = []
    for i, pixels in enumerate([*images, changed, clock]):
        path = tmp_path/f'{i}.png'
        Image.fromarray(pixels).save(path)
        result.append(str(path))
    return result


def step(pre, post, x=.5, kind='tap'):
    return dict(pre_screenshot=pre, post_screenshot=post,
                action=dict(type=kind, tap_position_normalized=dict(x=x, y=.5)))


def test_complete_cycles_and_prefix_counts_enter_model_inputs(tmp_path):
    a, b, _, _ = pictures(tmp_path)
    rows = trajectory_features([step(a, b), step(b, a), step(a, b), step(b, a)])
    assert [r['visual_cycle_period'] for r in rows] == [2]*4
    assert [r['visual_cycle_span'] for r in rows] == [4]*4
    assert [r['visual_cycle_position'] for r in rows] == pytest.approx([0, 1/3, 2/3, 1])
    assert [r['visual_pair_previous'] for r in rows] == [0, 0, 1, 1]
    assert rows[0]['transition_repeat_count'] == 2
    assert rows[3]['recent_page_returns'] == 2
    vector = dict(zip(FEATURE_NAMES, feature_row(rows[0], 'p1')))
    for name in FEATURES:
        assert name in vector and f'{name}_missing' in vector
    assert vector['visual_cycle_period'] == 2
    assert vector['visual_cycle_period_missing'] == 0


def test_static_page_runs_and_different_action_targets(tmp_path):
    a, _, _, clock = pictures(tmp_path)
    rows = trajectory_features([step(a, a), step(clock, clock), step(a, a, .9)])
    assert [r['visual_cycle_period'] for r in rows] == [1]*3
    assert [r['page_run_length'] for r in rows] == [3]*3
    assert [r['page_run_position'] for r in rows] == [0, .5, 1]
    assert [r['transition_repeat_count'] for r in rows] == [2, 2, 1]
    assert rows[-1]['run_target_concentration'] == pytest.approx(2/3)


def test_layout_repetition_is_separate_from_state_equivalence(tmp_path):
    a, _, changed, _ = pictures(tmp_path)
    rows = trajectory_features([step(a, a), step(changed, changed), step(a, a)])
    assert [r['layout_visit_count'] for r in rows] == [3]*3
    assert [r['visual_state_visits'] for r in rows] == [2, 1, 2]
    assert [r['visual_cycle_period'] for r in rows] == [0]*3


def test_missing_disabled_and_observed_zero_have_different_masks(tmp_path):
    a, b, _, _ = pictures(tmp_path)
    missing = dict(action={'type': 'tap'})
    rows = trajectory_features([step(a, b), missing, step(a, b)])
    assert all(rows[1][name] is None for name in FEATURES)
    assert rows[-1]['visual_cycle_period'] == 0
    assert rows[-1]['transition_periodic_repeats'] == 1
    disabled = {**step(a, a), 'cost_features': {'visual_available': False, 'visual_cycle_period': 1}}
    result = trajectory_features([disabled])[0]
    assert all(result[name] is None for name in FEATURES)
    vector = dict(zip(FEATURE_NAMES, feature_row(result, 'p1')))
    assert math.isnan(vector['visual_cycle_period']) and vector['visual_cycle_period_missing'] == 1
    observed = trajectory_features([step(a, b)])[0]
    vector = dict(zip(FEATURE_NAMES, feature_row(observed, 'p1')))
    assert vector['visual_cycle_period'] == 0 and vector['visual_cycle_period_missing'] == 0
    assert all(trajectory_features([step(a, a)], compute_visual=False)[0][name] is None for name in FEATURES)


def test_recorded_overrides_and_human_information_do_not_leak(tmp_path):
    a, b, _, _ = pictures(tmp_path)
    original = [step(a, b), step(b, a), step(a, b), step(b, a)]
    expected = trajectory_features(original)
    changed = copy.deepcopy(original)
    for s in changed:
        s.update(answer='at', cost_seconds=999, root_step=99, context_view_seconds=100,
                 review_history=[0], known_prior_page_reviews=99)
    assert trajectory_features(changed) == expected
    supplied = {**step(a, a), 'cost_features': {'visual_cycle_span': 8}}
    assert trajectory_features([supplied])[0]['visual_cycle_span'] == 8
    assert not any(name.startswith('known_') for name in FEATURE_NAMES)


def test_image_cache_is_scoped_to_each_extraction(tmp_path):
    a, b, _, _ = pictures(tmp_path)
    sample = [step(a, a), step(b, b), step(a, a)]
    assert trajectory_features(sample)[0]['visual_state_visits'] == 2
    with Image.open(a) as image:
        image.save(b)
    assert trajectory_features(sample)[0]['visual_state_visits'] == 3


def test_training_serving_and_saved_contract_share_repetition_features(tmp_path):
    pytest.importorskip('catboost')
    a, b, _, _ = pictures(tmp_path)
    raw = dict(task_id='train', instruction='Inspect the recorded action.', steps=[
        step(a, b), step(b, a), step(a, b), step(b, a)])
    for s in raw['steps']:
        s['pre_screenshot'] = s['pre_screenshot'].split('/')[-1].split('\\')[-1]
        s['post_screenshot'] = s['post_screenshot'].split('/')[-1].split('\\')[-1]
    trajectory = Trajectory.model_validate(raw)
    features = trajectory_features(feature_steps(trajectory, tmp_path), instruction=trajectory.instruction)
    timings = [dict(task_id='train', episode_id='episode', step_index=i, reviewer_id='p1', cost_seconds=2.+i)
               for i in range(4)]
    model = ReviewerCostModel.fit_trajectories({'episode': raw}, timings, media_dir=tmp_path,
        training_task_ids=['train'], settings={'iterations': 5, 'thread_count': 1})
    direct = ReviewerCostModel.fit([{**t, 'features': f} for t, f in zip(timings, features)],
        training_task_ids=['train'], settings={'iterations': 5, 'thread_count': 1})
    assert model.metadata['training_data_sha256'] == direct.metadata['training_data_sha256']
    path = tmp_path/'cost.cbm'
    model.save(path)
    restored = ReviewerCostModel.load(path)
    assert restored.predict_many(features, 'p1') == pytest.approx(model.predict_many(features, 'p1'))
    with TestClient(create_app(tmp_path/'runtime', tmp_path, cost_path=path)) as client:
        identifier = client.post('/api/trajectories', json=raw).json()['id']
        response = client.post('/api/reviews', json={'trajectory_id': identifier, 'reviewer_id': 'p1', 'pmf': [.25]*4})
        assert response.status_code == 200, response.text
        exported = client.get('/api/reviews/'+response.json()['id']+'/export').json()
        assert exported['state']['base_costs'] == pytest.approx(model.predict_many(features, 'p1'))
    contract_path = path.with_suffix('.cbm.json')
    contract = json.loads(contract_path.read_text(encoding='utf-8'))
    assert contract['metadata']['feature_version'] == FEATURE_VERSION
    contract['metadata']['feature_version'] = 'mismatched-feature-contract'
    contract_path.write_text(json.dumps(contract), encoding='utf-8')
    with pytest.raises(ValueError, match='contract mismatch'):
        ReviewerCostModel.load(path)
