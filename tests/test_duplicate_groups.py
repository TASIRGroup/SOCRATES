"""Duplicate-content grouping: rejection across formal partitions, completeness of the declared groups, transitive task grouping for cross-validation, and the cost-training boundary."""

import copy

import pytest

from socrates.core.partitions import task_content_groups
from socrates.modules.cost import ReviewerCostModel
from socrates.modules.cost.training import task_folds
from socrates.runtime.study_protocol import validate_study
from test_study_protocol import paper_pool, study_payload


@pytest.mark.parametrize('partitions', [('A', 'B'), ('A', 'H'), ('B', 'H')])
def test_formal_studies_reject_duplicate_content_across_partitions(partitions):
    allocation, trajectories = paper_pool()
    one, two = [allocation['groups'][p][0] for p in partitions]
    for eid in (one, two):
        allocation['duplicate_groups'][eid] = trajectories[eid]['duplicate_group_id'] = 'same-content'
    with pytest.raises(ValueError, match='Duplicate-content identity leaks'):
        validate_study(study_payload(allocation, trajectories), trajectories)


def test_formal_studies_require_complete_groups_and_check_contract():
    allocation, trajectories = paper_pool()
    first = allocation['groups']['A'][0]
    missing = copy.deepcopy(allocation)
    missing['duplicate_groups'].pop(first)
    with pytest.raises(ValueError, match='every formal trajectory'):
        validate_study(study_payload(missing, trajectories), trajectories)
    allocation['duplicate_groups'][first] = 'wrong-content'
    with pytest.raises(ValueError, match='conflicts with its fixed allocation'):
        validate_study(study_payload(allocation, trajectories), trajectories)


def test_duplicate_traces_inside_same_partition_are_allowed():
    allocation, trajectories = paper_pool()
    for eid in allocation['groups']['A'][:2]:
        allocation['duplicate_groups'][eid] = trajectories[eid]['duplicate_group_id'] = 'same-content'
    assert validate_study(study_payload(allocation, trajectories, 'A'), trajectories)['fold'] == 'A'


def test_cv_groups_tasks_and_duplicate_traces_transitively():
    tasks = ['a', 'a', 'b', 'b', 'c', 'd', 'e']
    duplicates = ['x', 'y', 'x', 'z', 'z', None, None]
    groups = task_content_groups(tasks, duplicates)
    assert len(set(groups[:5])) == 1
    identities = [(task, f'episode-{i}', 'r', 0) for i, task in enumerate(tasks)]
    splits = task_folds(identities, 3, 17, duplicates)
    for train, valid in splits:
        assert {groups[i] for i in train}.isdisjoint(groups[i] for i in valid)
        assert {tasks[i] for i in train}.isdisjoint(tasks[i] for i in valid)
    with pytest.raises(ValueError, match='Training tasks'):
        task_folds(identities, 4, 17, duplicates)


def test_trajectory_fitting_rejects_duplicate_content_in_holdout(tmp_path):
    episodes = {k: dict(task_id=k, instruction='Inspect recorded action.', duplicate_group_id='same-content',
                        steps=[{'action': {'type': 'wait'}}]) for k in ('fit-task', 'heldout-task')}
    timings = [dict(task_id='fit-task', episode_id='fit-task', reviewer_id='r', step_index=0, cost_seconds=1)]
    with pytest.raises(ValueError, match='Duplicate-content identity leaks'):
        ReviewerCostModel.fit_trajectories(episodes, timings, media_dir=tmp_path, training_task_ids=['fit-task'])


def test_cv_model_selection_retains_duplicate_task_groups():
    pytest.importorskip('catboost')
    rows = [dict(task_id=task, episode_id=task, reviewer_id='r', step_index=i,
                 duplicate_group_id='shared' if task in ('a', 'b') else task,
                 features={'action_text_length': i}, cost_seconds=float(i+1))
            for task in ('a', 'b', 'c', 'd') for i in range(3)]
    model = ReviewerCostModel.fit(rows, training_task_ids=['a', 'b', 'c', 'd'],
        training={'mode': 'grouped_cv', 'folds': 3, 'candidates': [
            {'name': 'tiny', 'features': 'full', 'settings': {'iterations': 2, 'depth': 2}}]})
    for fold in model.metadata['training']['folds']:
        assert ('a' in fold['validation_tasks']) == ('b' in fold['validation_tasks'])
    assert 'shared' in model.metadata['training_duplicate_groups']
