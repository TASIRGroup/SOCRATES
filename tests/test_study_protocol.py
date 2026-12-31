"""Formal study admission: the fixed allocation and rosters, protocol constants, practice and prompt-development exclusions, and the counterbalanced controlled crossover reaching the session and the export."""

import copy

import pytest

from socrates.web.platform import StudyInput
from socrates.runtime.study_protocol import validate_study
from test_server import setup


def paper_pool():
    groups = {g: [] for g in ('A', 'B', 'S', 'H')}
    trajectories = {}
    for group, counts in (('A', (8, 9, 8)), ('B', (8, 9, 8)), ('H', (16, 18, 16))):
        for count, n in zip(counts, (5, 11, 31)):
            for index in range(count):
                eid = f'{group}-{n}-{index}'
                groups[group].append(eid)
                trajectories[eid] = dict(task_id='task-'+eid, instruction='Inspect the recorded action.',
                    duplicate_group_id='content-'+eid,
                    review_group='interactive' if group == 'H' else 'timing',
                    steps=[dict(action=dict(type='wait'), pre_screenshot='screen.png') for _ in range(n)])
    groups['S'] = groups['A']+groups['B']
    allocation = dict(protocol='socrates-allocation', seed=17, groups=groups,
                      duplicate_groups={eid: e['duplicate_group_id'] for eid, e in trajectories.items()},
                      tasks={eid: e['task_id'] for eid, e in trajectories.items()})
    return allocation, trajectories


def study_payload(allocation, trajectories, group='H'):
    people = [f'p{i:02}' for i in range(1, 7)]
    inputs = dict(probability_identity='frozen-MTransition', cost_identity='frozen-CatBoost',
                  cost_fit_fold='A', cost_fit_task_ids=[allocation['tasks'][i] for i in allocation['groups']['A']],
                  episodes={eid: dict(pmf=[1/len(trajectories[eid]['steps'])]*len(trajectories[eid]['steps']),
                      costs={p: [2.]*len(trajectories[eid]['steps']) for p in people})
                      for eid in allocation['groups'][group]})
    return StudyInput(name='paper study', participants=people, allocation=allocation,
                      mode='interactive' if group == 'H' else 'random', fold=None if group == 'H' else group,
                      frozen_inputs=inputs).model_dump()


@pytest.mark.parametrize('group', ['A', 'B', 'H'])
def test_paper_rosters_accept_fixed_external_inputs_without_resmoothing(group):
    allocation, trajectories = paper_pool()
    payload = study_payload(allocation, trajectories, group)
    original = copy.deepcopy(payload)
    result = validate_study(payload, trajectories)
    assert payload == original
    assert result['trajectory_ids'] == allocation['groups'][group]
    assert result['query_budget'] == 8 and result['block_size'] == 5
    assert result['configuration_version'] == 'socrates-study'
    assert all(result['frozen_inputs']['episodes'][eid]['pmf'] == item['pmf']
               for eid, item in payload['frozen_inputs']['episodes'].items())


@pytest.mark.parametrize('fault', ['people', 'duplicate_people', 'seed', 'queries', 'fold', 'size', 'overlap',
    'task_overlap', 'task_mismatch', 'missing_trajectory', 'length', 'role', 'fit_fold', 'fit_tasks', 'fit_h',
    'prior_identity', 'cost_identity', 'prior_method', 'smoothing', 'shared_costs', 'missing_person',
    'cost_length', 'cost_zero', 'pmf_length', 'pmf_mass', 'runtime_roster', 'practice', 'multipliers'])
def test_formal_configuration_rejects_protocol_violations(fault):
    allocation, trajectories = paper_pool()
    value = study_payload(allocation, trajectories)
    allocation = value['allocation']
    inputs = value['frozen_inputs']
    first = allocation['groups']['H'][0]
    item = inputs['episodes'][first]
    if fault == 'people': value['participants'].pop()
    elif fault == 'duplicate_people': value['participants'][0] = value['participants'][1]
    elif fault == 'seed': value['seed'] = 18
    elif fault == 'queries': value['query_budget'] = 9
    elif fault == 'fold': value['fold'] = 'B'
    elif fault == 'size': allocation['groups']['H'].pop()
    elif fault == 'overlap': allocation['groups']['B'][0] = allocation['groups']['A'][0]
    elif fault == 'task_overlap': allocation['tasks'][first] = allocation['tasks'][allocation['groups']['A'][0]]
    elif fault == 'task_mismatch': trajectories[first]['task_id'] = 'wrong-task'
    elif fault == 'missing_trajectory': trajectories.pop(first)
    elif fault == 'length': trajectories[first]['steps'] *= 3
    elif fault == 'role': trajectories[first]['review_group'] = 'timing'
    elif fault == 'fit_fold': inputs['cost_fit_fold'] = 'B'
    elif fault == 'fit_tasks': inputs['cost_fit_task_ids'].pop()
    elif fault == 'fit_h': inputs['cost_fit_task_ids'][0] = allocation['tasks'][first]
    elif fault == 'prior_identity': inputs.pop('probability_identity')
    elif fault == 'cost_identity': inputs.pop('cost_identity')
    elif fault == 'prior_method': inputs['probability_method'] = 'Direct'
    elif fault == 'smoothing': inputs['prior_transform_applied'] = {'kind': 'uniform', 'maximum_mix': .5}
    elif fault == 'shared_costs': item['costs'] = [2.]*len(item['pmf'])
    elif fault == 'missing_person': item['costs'].pop('p06')
    elif fault == 'cost_length': item['costs']['p01'].pop()
    elif fault == 'cost_zero': item['costs']['p01'][0] = 0
    elif fault == 'pmf_length': item['pmf'].pop()
    elif fault == 'pmf_mass': item['pmf'][0] = 4
    elif fault == 'runtime_roster': inputs['episodes'].pop(first)
    elif fault == 'practice': value['practice_task_ids'] = [allocation['tasks'][first]]
    elif fault == 'multipliers': inputs['reviewer_multipliers'] = {'p01': 1.2}
    with pytest.raises(ValueError):
        validate_study(value, trajectories)


def test_shared_pool_keeps_allocation_people_and_practice_fixed():
    allocation, trajectories = paper_pool()
    previous = validate_study(study_payload(allocation, trajectories, 'A'), trajectories)
    value = study_payload(allocation, trajectories, 'H')
    assert validate_study(value, trajectories, [previous])['trajectory_ids'] == allocation['groups']['H']
    wrong = copy.deepcopy(previous)
    wrong['participants'][0] = 'another-reviewer'
    with pytest.raises(ValueError, match='same allocation and six reviewers'):
        validate_study(value, trajectories, [wrong])
    wrong = copy.deepcopy(previous)
    wrong['allocation']['groups']['A'].reverse()
    with pytest.raises(ValueError, match='same allocation'):
        validate_study(value, trajectories, [wrong])
    wrong = copy.deepcopy(previous)
    wrong['practice_task_ids'] = [allocation['tasks'][allocation['groups']['H'][0]]]
    with pytest.raises(ValueError, match='practice-task'):
        validate_study(value, trajectories, [wrong])


@pytest.mark.parametrize('seconds', [0, 1, 1000])
def test_formal_interactive_rejects_any_time_budget(seconds):
    allocation, trajectories = paper_pool()
    value = study_payload(allocation, trajectories)
    value['seconds_budget'] = seconds
    with pytest.raises(ValueError, match='without an additional time budget'):
        validate_study(value, trajectories)


@pytest.mark.parametrize('field', ['practice_task_ids', 'prompt_development_task_ids'])
@pytest.mark.parametrize('group', ['A', 'B', 'H'])
@pytest.mark.parametrize('source', ['request', 'allocation', 'frozen_inputs'])
def test_excluded_tasks_cannot_overlap_any_formal_partition(field, group, source):
    allocation, trajectories = paper_pool()
    value = study_payload(allocation, trajectories, 'A')
    task = allocation['tasks'][allocation['groups'][group][0]]
    target = value if source == 'request' else value[source]
    target[field] = [task]
    with pytest.raises(ValueError, match='Formal A/B/H tasks') as error:
        validate_study(value, trajectories)
    assert task in str(error.value)


@pytest.mark.parametrize('field', ['practice_task_ids', 'prompt_development_task_ids'])
def test_excluded_tasks_are_preserved_across_studies(field):
    allocation, trajectories = paper_pool()
    value = study_payload(allocation, trajectories, 'A')
    value[field] = ['external-task']
    previous = validate_study(StudyInput.model_validate(value).model_dump(), trajectories)
    current = study_payload(allocation, trajectories)
    assert validate_study(current, trajectories, [previous])[field] == ['external-task']
    previous[field] = [allocation['tasks'][allocation['groups']['B'][0]]]
    with pytest.raises(ValueError, match='Formal A/B/H tasks'):
        validate_study(current, trajectories, [previous])


def with_halves(allocation):
    h = allocation['groups']['H']
    short, medium, long = h[:16], h[16:34], h[34:]
    allocation['groups']['H_a'] = short[:8]+medium[:9]+long[:8]
    allocation['groups']['H_b'] = short[8:]+medium[9:]+long[8:]
    return allocation


def test_controlled_crossover_counterbalances_the_matched_halves():
    allocation, trajectories = paper_pool()
    with_halves(allocation)
    value = study_payload(allocation, trajectories)
    value['control_policy'] = 'probability'
    result = validate_study(value, trajectories)
    assert result['protocol'] == 'interactive-crossover'
    assert result['arm_assignment_version'] == 'counterbalanced-crossover'
    assert result['guidance_shown'] is True and result['frozen_inputs']['guidance_shown'] is True
    assignment = result['arm_assignment']
    assert sorted(a['direction'] for a in assignment.values()) == ['dp_first']*3+['dp_second']*3
    for person, entry in assignment.items():
        assert set(entry['arms']) == {'H_a', 'H_b'}
        assert sorted(entry['arms'].values()) == ['dp', 'probability']
        assert entry['arms']['H_a'] == ('dp' if entry['direction'] == 'dp_first' else 'probability')
    assert set(result['halves']['H_a']) | set(result['halves']['H_b']) == set(allocation['groups']['H'])
    assert result['trajectory_ids'] == allocation['groups']['H']


def test_controlled_crossover_requires_matched_halves_and_identical_guidance():
    allocation, trajectories = paper_pool()
    value = study_payload(allocation, trajectories)
    value['control_policy'] = 'probability'
    with pytest.raises(ValueError, match='matched H_a and H_b halves'):
        validate_study(value, trajectories)
    with_halves(allocation)
    value = study_payload(allocation, trajectories)
    value['control_policy'] = 'probability'
    value['frozen_inputs']['guidance_shown'] = False
    with pytest.raises(ValueError, match='identical guidance in both arms'):
        validate_study(value, trajectories)
    value['frozen_inputs'].pop('guidance_shown')
    validate_study(value, trajectories)
    halves = value['allocation']['groups']
    halves['H_a'][0], halves['H_b'][8] = halves['H_b'][8], halves['H_a'][0]
    with pytest.raises(ValueError, match='short/medium/long counts'):
        validate_study(value, trajectories)


def test_controlled_crossover_is_an_interactive_h_comparison():
    allocation, trajectories = paper_pool()
    with_halves(allocation)
    value = study_payload(allocation, trajectories, 'A')
    value['control_policy'] = 'probability'
    with pytest.raises(ValueError, match='runs on H against probability, midpoint or scan'):
        validate_study(value, trajectories)


def test_controlled_crossover_reaches_the_session_and_the_export(tmp_path):
    client, _ = setup(tmp_path)
    allocation, trajectories = paper_pool()
    with_halves(allocation)
    ids = {}
    for eid, trajectory in trajectories.items():
        response = client.post('/api/trajectories', json=trajectory)
        assert response.status_code == 200, response.text
        ids[eid] = response.json()['id']
    for field in ('groups',):
        allocation[field] = {g: [ids[eid] for eid in rows] for g, rows in allocation[field].items()}
    for field in ('tasks', 'duplicate_groups'):
        allocation[field] = {ids[eid]: v for eid, v in allocation[field].items()}
    trajectories = {ids[eid]: v for eid, v in trajectories.items()}
    value = study_payload(allocation, trajectories)
    value['control_policy'] = 'probability'
    response = client.post('/api/random-inspection/studies', json=value)
    assert response.status_code == 200, response.text
    study = response.json()['id']
    exported = client.get(f'/api/random-inspection/studies/{study}/export').json()['study']
    assignment = exported['arm_assignment']
    opposite = next(p for p in assignment if assignment[p]['direction'] != assignment['p01']['direction'])
    seen = {}
    for person in ('p01', opposite):
        headers = {'X-SOCRATES-Reviewer': person}
        current = client.get(f'/api/random-inspection/studies/{study}/current', headers=headers).json()
        tid = current['packet']['episode_id']
        half = next(g for g, rows in exported['halves'].items() if tid in rows)
        seen[person] = (tid, half, assignment[person]['arms'][half])
        result = client.post(f'/api/random-inspection/studies/{study}/event', headers=headers,
                             json=dict(ordinal=current['cursor'], revision=current['revision'],
                                       operation='ready', interface_version='socrates-review-ui'))
        assert result.status_code == 200, result.text
    assert seen['p01'][2] != seen[opposite][2]
    sessions = client.get(f'/api/random-inspection/studies/{study}/export').json()['reviews']
    for review in sessions:
        person = review['participant']
        for session in review['sessions']:
            tid, half, policy = seen[person]
            assert session['episode_id'] == tid
            assert session['half'] == half and session['policy_name'] == policy
            assert session['arm'] == ('socrates' if policy == 'dp' else 'control')
            assert session['arm_assignment_version'] == 'counterbalanced-crossover'
            assert session['guidance_shown'] is True
            assert session['cost_identity'] == 'frozen-CatBoost'
            assert session['prior_identity']['source'] == 'caller_final_prior'


def test_creation_api_accepts_formal_rosters_and_keeps_preview_separate(tmp_path):
    client, _ = setup(tmp_path)
    allocation, trajectories = paper_pool()
    ids = {}
    for eid, trajectory in trajectories.items():
        result = client.post('/api/trajectories', json=trajectory)
        assert result.status_code == 200, result.text
        ids[eid] = result.json()['id']
    allocation['groups'] = {g: [ids[eid] for eid in rows] for g, rows in allocation['groups'].items()}
    allocation['tasks'] = {ids[eid]: task for eid, task in allocation['tasks'].items()}
    allocation['duplicate_groups'] = {ids[eid]: group for eid, group in allocation['duplicate_groups'].items()}
    trajectories = {ids[eid]: value for eid, value in trajectories.items()}
    for group in ('A', 'B', 'H'):
        value = study_payload(allocation, trajectories, group)
        result = client.post('/api/random-inspection/studies', json=value)
        assert result.status_code == 200, result.text
        study = result.json()['id']
        exported = client.get(f'/api/random-inspection/studies/{study}/export').json()['study']
        assert exported['trajectory_ids'] == allocation['groups'][group]
        response = client.get(f'/api/random-inspection/studies/{study}/current', headers={'X-SOCRATES-Reviewer': 'p01'})
        assert response.status_code == 200, response.text
        assert response.json()['packet']['mtransition_pmf'] is not None
    value = study_payload(allocation, trajectories)
    value['query_budget'] = 9
    assert client.post('/api/random-inspection/studies', json=value).status_code == 422
    value['query_budget'] = 8
    value['seconds_budget'] = 1
    assert client.post('/api/random-inspection/studies', json=value).status_code == 422
    value['seconds_budget'] = None
    value['prompt_development_task_ids'] = [allocation['tasks'][allocation['groups']['A'][0]]]
    assert client.post('/api/random-inspection/studies', json=value).status_code == 422
    eid = allocation['groups']['H'][0]
    assert client.post('/api/random-inspection/studies', json=dict(name='preview', participants=['p01'],
        mode='interactive', trajectory_ids=[eid])).status_code == 422
    n = len(trajectories[eid]['steps'])
    response = client.post('/api/reviews', json=dict(trajectory_id=eid, reviewer_id='preview',
        pmf=[1/n]*n, costs=[2.]*n, seconds_budget=30))
    assert response.status_code == 200
    assert response.json()['state']['seconds_budget'] == 30
