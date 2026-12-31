"""The prior query schedule: shared-boundary deduplication, three proposals with independent per-action verification, and provenance and readout cost taken from the backend that ran."""

import json
from unittest.mock import patch

import pytest
from PIL import Image
from socrates.core.contracts import Trajectory
from socrates.modules.probability import confidence_mixture, infer, smooth, trajectory_content


def trajectory():
    return Trajectory(task_id="unit-case", instruction="Inspect an explicitly specified action.", steps=[
        {"action": {"type": "tap", "arguments": {"x": 1, "y": 1}}, "pre_screenshot": "a.png", "post_screenshot": "b.png"},
        {"action": {"type": "navigate_back"}, "pre_screenshot": "b.png", "post_screenshot": "a.png"},
        {"action": {"type": "tap"}, "pre_screenshot": "a.png"},
    ])


def test_only_shared_boundary_deduplicated(tmp_path):
    for name in ("a", "b"):
        Image.new("RGB", (4,4), "white").save(tmp_path / (name + ".png"))
    content, bindings = trajectory_content(trajectory(), tmp_path)
    assert len([x for x in content if x["type"] == "image"]) == 3
    assert "AFTER=UNKNOWN" in bindings[-1]
    assert "BEFORE=S2" in bindings[1]


def test_three_proposals_and_independent_action_assessments(tmp_path):
    for name in ("a", "b"):
        Image.new("RGB", (4,4), "white").save(tmp_path / (name + ".png"))
    class Backend:
        calls = []
        proposed = 0
        def codes(self, identity, count):
            assert identity == 'attempt-unit'
            return ["AA", "BB", "CC"]
        def scores(self, content, prompt, answers):
            self.calls.append((len(content), prompt))
            return [1.,0.,0.] if len(answers)==3 else [2.,1.]
        def generate(self, content, prompt):
            self.proposed += 1
            return "Incorrect entity" if self.proposed == 1 else "NO_ALTERNATIVE"
    backend = Backend()
    input_trajectory = trajectory()
    input_trajectory.episode_id = 'attempt-unit'
    result = infer(backend, input_trajectory, tmp_path)
    assert backend.proposed == 3
    assert len(backend.calls) == 5
    assert len({n for n, _ in backend.calls}) == 1
    assert len(result["event_pmfs"]) == 1
    assert abs(sum(result["pmf"])-1) < 1e-12
    assert result['mconfidence_raw'] == confidence_mixture(result['direct_raw'], result['event_pmfs'], result['event_support'])['pmf']
    assert result['mconfidence'] == smooth(result['mconfidence_raw'])
    assert result['direct'] == smooth(result['direct_raw'])
    assert result['confidence_mixture']['pmf'] == result['mconfidence_raw']
    assert result['action_codes'] == ['AA', 'BB', 'CC']
    assert result['events'][0]['support_yes_no_logits'] == [2., 1.]
    assert result['events'][0]['action_yes_no_logits'] == [[2., 1.]]*3
    assert result['events'][1]['retained'] is False


def test_provenance_and_readout_cost_come_from_the_backend_that_ran(tmp_path):
    for name in ("a", "b"):
        Image.new("RGB", (4, 4), "white").save(tmp_path / (name + ".png"))

    class Backend:
        identity = dict(model='Qwen/Qwen3-VL-32B-Instruct',
                        architecture='Qwen3VLForConditionalGeneration', code_registry_sha256='0'*64)

        def codes(self, identity, count):
            return ["AA", "BB", "CC"][:count]

        def scores(self, content, prompt, answers):
            return [1., 0., 0.] if len(answers) == 3 else [2., 1.]

        def generate(self, content, prompt):
            return "Incorrect entity"

    result = infer(Backend(), trajectory(), tmp_path)
    assert result['model'] == 'Qwen/Qwen3-VL-32B-Instruct'
    assert result['model_identity'] == Backend.identity
    assert result['readout_calls'] == dict(direct=1, proposals=3, verification=12)
    assert result['readout_seconds']['total'] == pytest.approx(sum(
        result['readout_seconds'][k] for k in ('direct', 'proposals', 'verification')))
    assert all(v >= 0 for v in result['readout_seconds'].values())


def test_backend_without_a_declared_identity_claims_no_model(tmp_path):
    for name in ("a", "b"):
        Image.new("RGB", (4, 4), "white").save(tmp_path / (name + ".png"))

    class Backend:
        def codes(self, identity, count):
            return ["AA", "BB", "CC"][:count]

        def scores(self, content, prompt, answers):
            return [1., 0., 0.] if len(answers) == 3 else [2., 1.]

        def generate(self, content, prompt):
            return "NO_SUPPORTED_EVENT"

    result = infer(Backend(), trajectory(), tmp_path)
    assert result['model'] is None
    assert result['model_identity'] == 'test_backend'
    assert result['readout_calls']['verification'] == 0


def test_cli_reads_the_pool_once_and_writes_one_result_per_episode(tmp_path):
    from socrates.cli import prior
    for name in ("a", "b"):
        Image.new("RGB", (4, 4), "white").save(tmp_path / (name + ".png"))
    record = json.loads(trajectory().model_dump_json())
    episodes = tmp_path / 'episodes.json'
    episodes.write_text(json.dumps({'case-0': record, 'case-1': record}), encoding='utf-8')
    output = tmp_path / 'nested' / 'prior.json'
    args = ['socrates-prior', '--episodes', str(episodes), '--media-dir', str(tmp_path),
            '--model-path', str(tmp_path), '--code-registry', str(tmp_path / 'registry.json'),
            '--output', str(output)]
    with patch('sys.argv', args), patch('socrates.cli.FrozenQwen') as backend, \
            patch('socrates.cli.infer') as run:
        run.side_effect = lambda b, t, m: dict(episode_id=t.task_id, pmf=[1., 0., 0.])
        prior()
    value = json.loads(output.read_text(encoding='utf-8'))
    assert value['episodes'] == 2 and set(value['runs']) == {'case-0', 'case-1'}
    assert backend.call_count == 1 and run.call_count == 2
    with patch('sys.argv', [*args, '--trajectory', str(episodes)]):
        with pytest.raises(SystemExit):
            prior()
