"""Evidence and timing through the platform: metadata surviving import, display and export, an export the evaluation consumes directly, and the treatment of interrupted, abandoned and revisited intervals."""

import json

import pytest
from fastapi.testclient import TestClient

from socrates.analysis.evaluation import analyze_interactive, main
from socrates.runtime.review import OrderedReview
from socrates.web.server import create_app
from test_platform import create, driver
from test_server import setup
from study_fixtures import seed_study


def test_evidence_metadata_survives_import_display_and_export(tmp_path):
    client, _ = setup(tmp_path)
    metadata = dict(task_family='notes-move', environment_version='android-build-1',
                    agent_configuration={'model': 'external-base', 'seed': 17},
                    evaluator_outcome={'success': False, 'reason': 'Note remains in the original folder.'})
    trajectory = dict(task_id='evidence-unit', instruction='Move the note.', **metadata,
        steps=[dict(action={'type': 'tap'}, pre_screenshot='screen.png', post_screenshot='screen.png'),
               dict(action={'type': 'wait'}, pre_screenshot='screen.png')])
    response = client.post('/api/trajectories', json=trajectory)
    assert response.status_code == 200, response.text
    tid = response.json()['id']
    stored = client.get('/api/trajectories/' + tid).json()
    assert stored['task_id'] == trajectory['task_id'] and stored['instruction'] == trajectory['instruction']
    review = client.post('/api/reviews', json=dict(trajectory_id=tid, reviewer_id='p01', pmf=[.5, .5], costs=[2, 2])).json()
    for key, value in metadata.items():
        assert stored[key] == value
        assert review[key] == value
        assert client.get('/api/reviews/' + review['id'] + '/export').json()['trajectory'][key] == value
    for mode in ('random', 'interactive'):
        study = seed_study(client, dict(name='evidence', mode=mode, fold='A' if mode == 'random' else None,
            participants=['p01'], trajectory_ids=[tid],
            frozen_inputs={'episodes': {tid: {'pmf': [.5, .5], 'costs': {'p01': [2, 2]}}}}))
        path = '/api/random-inspection/studies/' + study
        packet = client.get(path + '/current', headers={'X-SOCRATES-Reviewer': 'p01'}).json()['packet']
        exported = client.get(path + '/export').json()
        for key, value in metadata.items():
            assert packet[key] == value and exported['study']['episodes'][0][key] == value
        assert packet['context'][0]['post_screenshot_url'].endswith('screen.png')
        assert packet['context'][1]['post_screenshot_url'] is None
    assert client.post('/api/trajectories', json={**trajectory, 'root_step': 0}).status_code == 422


def test_interactive_export_can_be_evaluated_directly_including_cli(tmp_path, monkeypatch):
    import socrates.web.platform as platform
    now = [100.]
    monkeypatch.setattr(platform.time, 'time', lambda: now[0])
    client, _ = setup(tmp_path)
    people = [f'p{i:02}' for i in range(1, 7)]
    identifier, ids = create(client, mode='interactive', participants=people)
    path = '/api/random-inspection/studies/' + identifier
    root = None
    for person in people:
        headers = {'X-SOCRATES-Reviewer': person}
        state = client.get(path + '/current', headers=headers).json()
        root = state['packet']['step_offset']

        def event(operation, **extra):
            nonlocal state
            response = client.post(path + '/event', headers=headers, json=dict(ordinal=state['cursor'],
                revision=state['revision'], operation=operation, interface_version='socrates-review-ui', **extra))
            assert response.status_code == 200, response.text
            state = response.json()

        event('ready')
        now[0] += 4
        event('pause', reason='image_loading')
        now[0] += 2
        event('pause', reason='image_loading')
        now[0] += 4
        event('ready')
        now[0] += 2
        event('answer', answer='at')
        now[0] += 10
    exported = client.get(path + '/export').json()
    references = {ids[0]: dict(status='ROOT_STEP', human_verified=True, step_index=root)}
    report = analyze_interactive(exported, references)
    assert report['scorable_sessions'] == 6
    assert report['interactive']['overall']['estimate']['correct'] == 1
    assert report['interactive']['overall']['estimate']['seconds'] == 6
    assert report['interactive']['overall']['estimate']['queries'] == 1
    assert report['missing_sessions'] == []
    for person in people:
        raw = exported['sessions'][person]['reviews'][ids[0]]['state']
        assert all(e['interface_version'] == 'socrates-review-ui' for e in raw['events'])
        excluded = [e for e in raw['events'] if e['kind'] == 'excluded_interval']
        assert len(excluded) == 1 and excluded[0]['seconds'] == 6
        assert excluded[0]['reason'] == 'image_loading'
        assert raw['inspections'][0]['original_response'] == 'at'
    source, refs = tmp_path / 'interactive.json', tmp_path / 'references.json'
    source.write_text(json.dumps(exported), encoding='utf-8')
    refs.write_text(json.dumps(references), encoding='utf-8')
    main(['--interactive', str(source), '--references', str(refs), '--output', str(tmp_path / 'output')])
    cli = json.loads((tmp_path / 'output' / 'report.json').read_text(encoding='utf-8'))
    assert cli['scorable_sessions'] == 6


@pytest.mark.parametrize('cause', ['server_restart', 'client_reload'])
def test_interactive_interruption_keeps_confirmed_time_and_marks_unconfirmed_tail(tmp_path, monkeypatch, cause):
    import socrates.web.platform as platform
    now = [100.]
    monkeypatch.setattr(platform.time, 'time', lambda: now[0])
    client, media = setup(tmp_path)
    people = [f'p{i:02}' for i in range(1, 7)]
    identifier, ids = create(client, mode='interactive', participants=people)
    path, headers, state, event = driver(client, identifier)
    root = state['packet']['step_offset']
    event('ready')
    now[0] = 104.
    event('pause', reason='window_blur')
    now[0] = 110.
    event('ready')
    now[0] = 120.
    resumed = TestClient(create_app(tmp_path / 'runtime', media)) if cause == 'server_restart' else client
    state = resumed.get(path + '/current', headers=headers).json()
    assert state['active_seconds'] == 4 and state['timing_active'] is False
    exported = resumed.get(path + '/export').json()
    raw = exported['sessions']['p01']['reviews'][ids[0]]['state']
    interrupted = [e for e in raw['events'] if e['kind'] == 'interruption']
    assert len(interrupted) == 1 and interrupted[0]['reason'] == cause
    assert interrupted[0]['unconfirmed_seconds'] == 10
    assert interrupted[0]['interface_version'] == 'socrates-review-ui'
    assert raw['inspections'][0]['timing_valid'] is False
    assert raw['technical_interruption'] is True
    now[0] = 130.
    response = resumed.post(path + '/event', headers=headers, json=dict(ordinal=state['cursor'],
        revision=state['revision'], operation='ready', interface_version='socrates-review-ui'))
    assert response.status_code == 200, response.text
    state = response.json()
    now[0] = 133.
    assert resumed.post(path + '/event', headers=headers, json=dict(ordinal=state['cursor'],
        revision=state['revision'], operation='answer', answer='at', interface_version='socrates-review-ui')).status_code == 200
    exported = resumed.get(path + '/export').json()
    record = exported['reviews'][0]['sessions'][0]
    assert record['active_seconds'] == 7
    assert record['inspections'][0]['original_response'] == 'at'
    report = analyze_interactive(exported, {ids[0]: dict(status='ROOT_STEP', human_verified=True, step_index=root)})
    assert report['scorable_sessions'] == 0 and len(report['excluded']) == 1


def test_interactive_export_retains_unfinished_and_revisited_inspections(tmp_path):
    client, _ = setup(tmp_path)
    people = [f'p{i:02}' for i in range(1, 7)]
    identifier, ids = create(client, mode='interactive', participants=people)
    path, headers, state, event = driver(client, identifier)
    root = state['packet']['step_offset']
    event('ready')
    state = event('answer', answer='before')
    target = state['revisit_answers'][0]['event_id']
    event('ready')
    event('revisit', target=target)
    event('ready')
    event('answer', answer='at')
    client.get(path + '/current', headers={'X-SOCRATES-Reviewer': 'p02'})
    exported = client.get(path + '/export').json()
    report = analyze_interactive(exported, {ids[0]: dict(status='ROOT_STEP', human_verified=True, step_index=root)})
    assert report['scorable_sessions'] == 1 and len(report['excluded']) == 1
    assert report['records'][0]['metrics']['queries'] == 3
    assert report['records'][0]['repeated_inspections'] == 1
    assert len(report['missing_sessions']) == 4


def test_interactive_loading_and_abandoned_pause_intervals_are_closed(tmp_path, monkeypatch):
    import socrates.web.platform as platform
    now = [100.]
    monkeypatch.setattr(platform.time, 'time', lambda: now[0])
    client, _ = setup(tmp_path)
    identifier, ids = create(client, mode='interactive')
    path, _, _, event = driver(client, identifier)
    event('ready')
    now[0] = 103.
    event('answer', answer='before')
    now[0] = 108.
    event('ready')
    now[0] = 110.
    event('pause', reason='pagehide')
    now[0] = 120.
    event('abandon')
    raw = client.get(path + '/export').json()['sessions']['p01']['reviews'][ids[0]]['state']
    intervals = [e for e in raw['events'] if e['kind'] == 'excluded_interval']
    assert [(e['reason'], e['seconds']) for e in intervals] == [('checkpoint_loading', 5), ('pagehide', 10)]
    assert raw['seconds'] == 5 and 'pause_interval' not in raw


def test_revision_choice_time_is_active_not_a_loading_pause():
    review = OrderedReview.create([1 / 3] * 3, [1] * 3, query_budget=3)
    review.operate('ready', now=100, interface_version='socrates-review-ui')
    review.operate('answer', now=103, answer='before')
    review.operate('ready', now=108)
    review.operate('answer', now=110, answer='uncertain')
    assert review.state['status'] == 'paused' and review.state['clock'] == 110
    assert 'pause_interval' not in review.state
    review.operate('history', now=115)
    review.operate('stop', now=120)
    assert review.state['seconds'] == 15 and review.state['history_seconds'] == 10
    intervals = [e for e in review.state['events'] if e['kind'] == 'excluded_interval']
    assert len(intervals) == 1 and intervals[0]['seconds'] == 5
