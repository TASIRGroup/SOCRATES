"""Leave-one-group-out cost prediction for unseen reviewers and applications, with equal group weighting and the permitted training partition enforced."""

import json
import math
from unittest.mock import patch

import pytest

from socrates.analysis.coldstart import COLD_START_KEYS, cold_start_evaluation
from socrates.cli import coldstart
from socrates.modules.cost.schema import DEFAULT_SETTINGS

SETTINGS = dict(iterations=4, depth=2, learning_rate=.3, verbose=False)


def timings():
    return [dict(task_id=f't{task}', episode_id=f't{task}', reviewer_id=person, step_index=step,
                 cost_seconds=2. + step + task / 4 + (person == 'p2') + (task % 2),
                 features=dict(action_text_length=step, action_x=2 * step, action_type='input_text',
                               application_id=f'app{task % 3}'))
            for task in range(3) for person in ('p1', 'p2', 'p3') for step in range(3)]


def evaluate(group):
    return cold_start_evaluation(timings(), training_task_ids=[f't{i}' for i in range(3)],
                                 group=group, settings=SETTINGS)


def test_leave_one_reviewer_out_predicts_an_untimed_reviewer():
    report = evaluate('reviewer')
    assert report['protocol'] == 'cost-cold-start' and report['group'] == 'reviewer'
    assert [f['held_out'] for f in report['folds']] == ['p1', 'p2', 'p3']
    for fold in report['folds']:
        assert fold['held_out'] not in fold['training_groups']
        assert fold['unknown_reviewer_predictions'] == fold['test_rows']
        assert fold['training_rows'] + fold['test_rows'] == len(timings())
        assert set(fold['held_out_tasks']) == set(fold['tasks_shared_with_training'])


def test_leave_one_application_out_keeps_every_reviewer_seen():
    report = evaluate('application')
    assert [fold['held_out'] for fold in report['folds']] == ['app0', 'app1', 'app2']
    for fold in report['folds']:
        assert fold['unknown_reviewer_predictions'] == 0
        assert fold['held_out_tasks'] == [fold['held_out'].replace('app', 't')]
        assert fold['tasks_shared_with_training'] == []


def test_groups_contribute_equally_regardless_of_row_count():
    rows = timings()
    rows = [r for r in rows if r['reviewer_id'] != 'p3' or r['step_index'] == 0]
    report = cold_start_evaluation(rows, training_task_ids=['t0', 't1', 't2'],
                                   group='reviewer', settings=SETTINGS)
    sizes = [f['test_rows'] for f in report['folds']]
    assert len(set(sizes)) > 1
    for key in COLD_START_KEYS:
        values = [f['metrics'][key] for f in report['folds'] if f['metrics'][key] is not None]
        assert report['estimate'][key] == pytest.approx(sum(values) / len(values))
    pooled = sum(f['metrics']['mae'] * f['test_rows'] for f in report['folds']) / sum(sizes)
    assert report['estimate']['mae'] != pytest.approx(pooled)


def test_cold_start_needs_two_groups_and_a_permitted_partition():
    with pytest.raises(ValueError, match='at least two distinct groups'):
        cold_start_evaluation([r for r in timings() if r['reviewer_id'] == 'p1'],
                              training_task_ids=['t0', 't1', 't2'], settings=SETTINGS)
    with pytest.raises(ValueError, match='reviewer or application'):
        cold_start_evaluation(timings(), training_task_ids=['t0', 't1', 't2'], group='task')
    report = cold_start_evaluation(timings(), training_task_ids=['t0', 't1'],
                                   group='reviewer', settings=SETTINGS)
    for fold in report['folds']:
        assert 't2' not in fold['training_tasks'] + fold['held_out_tasks']
        assert fold['training_rows'] + fold['test_rows'] == 18


def test_runtime_and_host_accompany_the_cold_start_estimate():
    report = evaluate('reviewer')
    assert report['host']['python'] and report['host']['packages']['catboost']
    assert report['fit_seconds'] == pytest.approx(sum(f['fit_seconds'] for f in report['folds']))
    for fold in report['folds']:
        assert fold['fit_seconds'] > 0 and fold['predict_seconds'] > 0
        assert fold['predict_seconds_per_step'] == pytest.approx(fold['predict_seconds'] / fold['test_rows'])
        assert all(math.isfinite(fold['metrics'][k]) for k in ('mae', 'rmse', 'bias'))
        assert fold['settings'] == {**DEFAULT_SETTINGS, **SETTINGS}


def test_cli_writes_the_report_into_a_new_results_directory(tmp_path):
    rows, settings = tmp_path / 'timings.json', tmp_path / 'settings.json'
    rows.write_text(json.dumps(timings()), encoding='utf-8')
    settings.write_text(json.dumps(SETTINGS), encoding='utf-8')
    output = tmp_path / 'results' / 'cold-start-reviewer.json'
    args = ['socrates-coldstart', '--samples', str(rows), '--settings', str(settings),
            '--group', 'reviewer', '--output', str(output),
            *[value for task in range(3) for value in ('--training-task', f't{task}')]]
    with patch('sys.argv', args):
        coldstart()
    report = json.loads(output.read_text(encoding='utf-8'))
    assert report['protocol'] == 'cost-cold-start' and report['held_out_groups'] == 3
    assert report['folds'][0]['settings']['iterations'] == SETTINGS['iterations']