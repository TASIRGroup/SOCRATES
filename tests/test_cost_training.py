"""Fitting and selection: recorded runtime and host, task-grouped folds, compact-column admissibility, the trajectory-and-participant selection score, and the training-partition boundary in both modes."""

import copy
import json
import math
from unittest.mock import patch

import numpy as np
import pytest

from socrates.modules.cost import DEFAULT_SETTINGS, FEATURE_NAMES, NUMERIC, ReviewerCostModel, feature_row, trajectory_features
from socrates.modules.cost.training import TrainingConfig, compact_columns, task_folds, validation_scores


def samples():
    return [dict(task_id=f't{i}', episode_id=f'e{i}-{episode}', reviewer_id=person,
                 step_index=step, cost_seconds=2.+step+i/4+(person == 'p2'),
                 features=dict(action_text_length=step, action_x=2*step,
                               action_y=step if episode else None, action_type='input_text',
                               application_id=f'app{i % 2}'))
            for i in range(4) for episode in range(2) for person in ('p1', 'p2') for step in range(4)]


def identities(rows):
    return [(r['task_id'], r['episode_id'], r['reviewer_id'], r['step_index']) for r in rows]


def candidates(features=('full', 'compact')):
    return [dict(name=name, features=name, settings=dict(iterations=3, depth=2)) for name in features]


def test_fit_records_its_own_runtime_and_host():
    model = ReviewerCostModel.fit(samples(), training_task_ids=[f't{i}' for i in range(4)],
                                  settings=dict(iterations=3, depth=2, verbose=False))
    assert model.metadata['fit_seconds'] > 0
    assert model.metadata['feature_extraction_seconds'] is None
    assert model.metadata['host']['packages']['catboost']
    assert model.metadata['host']['python'] == model.metadata['host']['python'].strip()


def test_task_folds_keep_every_task_and_reviewer_together():
    rows = samples()
    ids = identities(rows)
    splits = task_folds(ids, 3, 17)
    assert splits == task_folds(ids, 3, 17)
    assert sorted(i for _, valid in splits for i in valid) == list(range(len(rows)))
    for train, valid in splits:
        assert {ids[i][0] for i in train}.isdisjoint(ids[i][0] for i in valid)
        for task in {ids[i][0] for i in valid}:
            assert {i for i, identity in enumerate(ids) if identity[0] == task}.issubset(valid)
    with pytest.raises(ValueError, match='Training tasks'):
        task_folds(ids, 5, 17)


def test_compact_features_preserve_missingness_and_required_categories():
    rows = [feature_row(r['features'], r['reviewer_id']) for r in samples()]
    keep = compact_columns(rows, len(NUMERIC), FEATURE_NAMES, .98)
    names = [FEATURE_NAMES[i] for i in keep]
    assert 'action_text_length' in names
    assert 'action_text_length_missing' in names
    assert 'action_x' not in names
    assert 'action_x_missing' not in names
    assert 'action_y' in names
    assert 'action_y_missing' in names
    assert 'application_id' in names and 'reviewer_id' in names
    assert 'action_type' not in names
    one_person = [feature_row(r['features'], 'only-reviewer') for r in samples()]
    assert FEATURE_NAMES.index('reviewer_id') in compact_columns(one_person, len(NUMERIC), FEATURE_NAMES, .98)


def test_cv_selection_score_matches_trajectory_and_participant_aggregation():
    ids = [('a', 'a', 'p1', 0), ('a', 'a', 'p1', 1), ('a', 'a', 'p2', 0), ('b', 'b', 'p1', 0)]
    scores = validation_scores(np.array([1., 1., 9., 3.]), np.log1p([1., 1., 1., 1.]), ids)
    assert scores == pytest.approx(dict(mae=3., step_mae=2.5))


def test_fixed_mode_matches_existing_catboost_fit_and_loads_minimal_contract(tmp_path):
    catboost = pytest.importorskip('catboost')
    rows = samples()
    model = ReviewerCostModel.fit(rows, training_task_ids=['t0', 't1', 't2', 't3'], settings={'iterations': 3})
    original = catboost.CatBoostRegressor(**{**DEFAULT_SETTINGS, 'iterations': 3})
    original.fit(catboost.Pool([feature_row(r['features'], r['reviewer_id']) for r in rows],
        [math.log1p(r['cost_seconds']) for r in rows],
        cat_features=list(range(2*len(NUMERIC), len(FEATURE_NAMES))), feature_names=list(FEATURE_NAMES)))
    input_rows = [r for r in rows if r['reviewer_id'] == 'p1']
    expected = np.expm1(original.predict([feature_row(r['features'], 'p1') for r in input_rows]))
    assert model.predict_many([r['features'] for r in input_rows], 'p1') == pytest.approx(expected)
    assert model.metadata['training']['mode'] == 'fixed'
    path = tmp_path/'fixed.cbm'
    model.save(path)
    contract_path = path.with_suffix('.cbm.json')
    contract = json.loads(contract_path.read_text(encoding='utf-8'))
    contract.pop('model_feature_names')
    contract['metadata'].pop('training')
    contract_path.write_text(json.dumps(contract), encoding='utf-8')
    restored = ReviewerCostModel.load(path)
    assert restored.predict_many([r['features'] for r in input_rows], 'p1') == pytest.approx(expected)


def test_grouped_cv_selects_only_within_training_and_roundtrips_subset(tmp_path):
    pytest.importorskip('catboost')
    rows = samples()
    before = copy.deepcopy(rows)
    config = TrainingConfig(mode='grouped_cv', candidates=candidates(('compact',)))
    seen = []

    def selected(train, count, names, threshold):
        seen.append(train)
        return compact_columns(train, count, names, threshold)

    with patch('socrates.modules.cost.training.compact_columns', side_effect=selected):
        model = ReviewerCostModel.fit(rows, training_task_ids=['t0', 't1', 't2', 't3'], training=config)
    report = model.metadata['training']
    assert report['selected_candidate'] == 'compact'
    assert report['selection_uses_training_partition_only'] is True
    splits = task_folds(identities(rows), 3, 17)
    for x, (train, _) in zip(seen, splits):
        assert len(x) == len(train) < len(rows)
        expected = [feature_row(rows[i]['features'], rows[i]['reviewer_id']) for i in train]
        assert [[str(v) for v in row] for row in x] == [[str(v) for v in row] for row in expected]
    assert len(seen) == 4 and len(seen[-1]) == len(rows)
    assert report['settings']['iterations'] == 3
    assert 'action_x' not in report['selected_feature_names']
    assert 'application_id' in report['selected_feature_names']
    for fold in report['folds']:
        assert set(fold['train_tasks']).isdisjoint(fold['validation_tasks'])
    path = tmp_path/'selected.cbm'
    model.save(path)
    restored = ReviewerCostModel.load(path)
    assert restored.metadata == model.metadata
    assert restored.predict_many([r['features'] for r in rows], 'p1') == pytest.approx(
        model.predict_many([r['features'] for r in rows], 'p1'))
    from fastapi.testclient import TestClient
    from socrates.web.server import create_app
    raw = dict(task_id='runtime', instruction='Enter the specified text.', steps=[
        dict(action={'type': 'input_text', 'text': 'x'*i}, application_id='app0') for i in range(4)])
    with TestClient(create_app(tmp_path/'runtime', tmp_path, cost_path=path)) as client:
        identifier = client.post('/api/trajectories', json=raw).json()['id']
        response = client.post('/api/reviews', json=dict(trajectory_id=identifier, reviewer_id='p1', pmf=[.25]*4))
        assert response.status_code == 200, response.text
        exported = client.get('/api/reviews/'+response.json()['id']+'/export').json()
        assert exported['state']['base_costs'] == pytest.approx(model.predict_many(trajectory_features(raw['steps']), 'p1'))
    assert rows == before
    contract_path = path.with_suffix('.cbm.json')
    contract = json.loads(contract_path.read_text(encoding='utf-8'))
    contract['model_feature_names'][0] = 'wrong'
    contract_path.write_text(json.dumps(contract), encoding='utf-8')
    with pytest.raises(ValueError, match='contract mismatch'):
        ReviewerCostModel.load(path)


def test_candidate_selection_uses_cv_scores_and_ties_keep_first():
    pytest.importorskip('catboost')
    choices = candidates(('full', 'compact'))
    with patch('socrates.modules.cost.training.validation_scores', side_effect=[dict(mae=2.), dict(mae=1.)]):
        model = ReviewerCostModel.fit(samples(), training_task_ids=['t0', 't1', 't2', 't3'],
            training=dict(mode='grouped_cv', candidates=choices))
    assert model.metadata['training']['selected_candidate'] == 'compact'
    with patch('socrates.modules.cost.training.validation_scores', return_value=dict(mae=1.)):
        model = ReviewerCostModel.fit(samples(), training_task_ids=['t0', 't1', 't2', 't3'],
            training=dict(mode='grouped_cv', candidates=choices))
    assert model.metadata['training']['selected_candidate'] == 'full'


def test_grouped_training_still_rejects_holdout_records_and_wrong_objective():
    pytest.importorskip('catboost')
    with pytest.raises(ValueError, match='partition'):
        ReviewerCostModel.fit(samples(), training_task_ids=['t0'], training=dict(mode='grouped_cv'))
    with pytest.raises(ValueError, match='RMSE'):
        ReviewerCostModel.fit(samples(), training_task_ids=['t0', 't1', 't2', 't3'],
            training=dict(mode='grouped_cv', candidates=[dict(name='wrong', settings={'loss_function': 'MAE'})]))
    with pytest.raises(ValueError, match='Candidate selection'):
        TrainingConfig(candidates=candidates())
    with pytest.raises(ValueError, match='at least two'):
        TrainingConfig(mode='grouped_cv', folds=1)


def test_trajectory_training_forwards_grouped_configuration(tmp_path):
    pytest.importorskip('catboost')
    rows = samples()
    episodes = {r['episode_id']: dict(task_id=r['task_id'], instruction='Enter text.', steps=[
        dict(action={'type': 'input_text', 'text': 'x'*i}, application_id=r['features']['application_id'])
        for i in range(4)]) for r in rows}
    timing = [{k: v for k, v in r.items() if k != 'features'} for r in rows]
    model = ReviewerCostModel.fit_trajectories(episodes, timing, media_dir=tmp_path,
        training_task_ids=['t0', 't1', 't2', 't3'],
        training=dict(mode='grouped_cv', candidates=candidates(('compact',))))
    assert model.metadata['training']['mode'] == 'grouped_cv'
    assert model.metadata['fit_sample_count'] == len(timing)


def test_cli_passes_training_mode_and_candidate_configuration(tmp_path):
    from socrates.cli import fit
    rows = tmp_path/'samples.json'
    settings = tmp_path/'settings.json'
    choices = tmp_path/'candidates.json'
    rows.write_text(json.dumps(samples()), encoding='utf-8')
    settings.write_text(json.dumps({'thread_count': 1}), encoding='utf-8')
    choices.write_text(json.dumps(candidates()), encoding='utf-8')
    args = ['socrates-fit', '--samples', str(rows), '--training-task', 't0', '--output', str(tmp_path/'out.cbm'),
            '--training-mode', 'grouped_cv', '--cv-folds', '2', '--selection-seed', '29',
            '--settings', str(settings), '--candidates', str(choices)]
    with patch('sys.argv', args), patch('socrates.cli.ReviewerCostModel.fit') as called:
        fit()
    config = called.call_args.kwargs['training']
    assert config.mode == 'grouped_cv' and config.folds == 2 and config.seed == 29
    assert config.candidates == candidates()
    assert called.call_args.kwargs['settings'] == {'thread_count': 1}
    called.return_value.save.assert_called_once_with(str(tmp_path/'out.cbm'))
