"""The recorded-trace adapter: execution and evidence preserved, task-checker success and unknown outcomes rejected, and model inputs carrying neither labels nor checker fields."""

import copy

import pytest
from PIL import Image

from socrates.core.trajectory import execution_action, normalize_task_record
from socrates.modules.probability.evidence import trajectory_content
from test_server import setup


def recorded_task():
    return dict(task_id='adapter-case', episode_id='attempt-2', benchmark_provider='android_world',
        task_goal='Save the note with the specified name.', task_success=False,
        duplicate_group_id='note-trace', task_family='notes', environment_version='unit-env',
        agent_configuration={'model': 'external'},
        steps=[dict(action_type='tap', action_args={'x': 4, 'y': 8}, source_step_number=7,
            screenshot_before='screen.png', screenshot_after='post.png', ui_tree_pre=[{'text': 'Save'}],
            checker_evidence={'conditions': [{'predicate': 'exists', 'target': 'note'}]}),
            dict(action={'type': 'input_text', 'arguments': {'text': 'root_step is a filename'},
                         'teacher': 'root=1', 'answer': 'at', 'raw': {'thought': 'a private trace'}},
                 before_image='post.png')])


@pytest.mark.parametrize('framework', ['custom', 'custom_adb', 'android_world', 'mobile_world'])
def test_shared_adapter_preserves_execution_and_evidence(framework):
    raw = recorded_task()
    original = copy.deepcopy(raw)
    result = normalize_task_record(raw, framework=framework)
    assert raw == original
    assert result.episode_id == 'attempt-2' and result.duplicate_group_id == 'note-trace'
    assert result.instruction == raw['task_goal']
    assert result.steps[0].action == {'action_type': 'tap', 'arguments': {'x': 4, 'y': 8}}
    assert result.steps[0].source_step_number == 7
    assert result.steps[0].ui_elements_pre == [{'text': 'Save'}]
    assert result.steps[0].post_screenshot == 'post.png'
    assert result.steps[1].post_screenshot is None
    assert result.steps[1].action == {'type': 'input_text', 'arguments': {'text': 'root_step is a filename'}}
    assert result.evaluator_outcome['success'] is False
    assert len(result.provenance['original_trace_sha256']) == 64


@pytest.mark.parametrize('success', [True, 1])
def test_shared_adapter_rejects_checker_success(success):
    raw = recorded_task()
    raw['task_success'] = success
    with pytest.raises(ValueError, match='failures only'):
        normalize_task_record(raw)


def test_unknown_is_not_silently_classified_as_failure():
    raw = recorded_task()
    raw.pop('task_success')
    with pytest.raises(ValueError, match='explicit task-checker'):
        normalize_task_record(raw)
    raw['evaluator_outcome'] = {'status': 'failed', 'reason': 'Note not saved'}
    assert normalize_task_record(raw).evaluator_outcome == raw['evaluator_outcome']
    raw['evaluator_outcome'] = {'is_successful': .5}
    assert normalize_task_record(raw).evaluator_outcome['is_successful'] == .5


def test_adapter_is_connected_to_platform_without_agent_execution(tmp_path):
    client, _ = setup(tmp_path)
    Image.new('RGB', (16, 32), 'black').save(tmp_path/'media'/'post.png')
    raw = recorded_task()
    response = client.post('/api/trajectory-records', json={'record': raw})
    assert response.status_code == 200, response.text
    result = client.get('/api/trajectories/'+response.json()['id']).json()
    assert result['episode_id'] == raw['episode_id']
    assert result['duplicate_group_id'] == 'note-trace'
    assert client.post('/api/trajectory-records', json={'record': {**raw, 'task_success': True}}).status_code == 422
    assert client.get('/api/platform').json()['device_execution'] is False


def test_model_input_does_not_include_labels_or_checker(tmp_path):
    for name in ('screen', 'post'):
        Image.new('RGB', (4, 4), 'white').save(tmp_path/(name+'.png'))
    trajectory = normalize_task_record(recorded_task())
    content, bindings = trajectory_content(trajectory, tmp_path)
    text = '\n'.join(item['text'] for item in content if item['type'] == 'text')+'\n'.join(bindings)
    assert 'teacher' not in text and 'private trace' not in text and 'checker_evidence' not in text
    assert 'root_step is a filename' in text
    assert execution_action({'type': 'tap', 'arguments': {'feedback': 'actual application text'}})['arguments']['feedback'] == 'actual application text'
    converted = execution_action({'type': 'tap', 'answer': '{"position":[0.25,0.75]}'})
    assert converted == {'type': 'tap', 'tap_position_normalized': {'x': .25, 'y': .75}}
