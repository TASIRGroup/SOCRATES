"""The autonomous-investigation baseline: evidence parity with the prior, tool and budget semantics, grid coverage, and scoring on the shared comparison set with its own multiplicity family."""

import json
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

from socrates.analysis.evaluation import analyze, main
from socrates.cli import agent
from socrates.core.contracts import Trajectory
from socrates.modules.agentic import (
    AGENT_PROTOCOL, EVIDENCE_REGIMES, TOOL_BUDGETS, EvidenceAlbum, Investigation, grid, investigate, matched_budget,
    parse_call,
)
from socrates.modules.agentic.tools import EvidenceTools
from socrates.modules.probability import trajectory_content
from socrates.modules.probability.backend import ContextCapacityError
from test_evaluation import frozen_input


def trajectory():
    return Trajectory(task_id='unit-case', instruction='Inspect an explicitly specified action.', steps=[
        {'action': {'type': 'tap', 'arguments': {'x': 1, 'y': 1}, 'root_step': True, 'teacher': 'leak'},
         'pre_screenshot': 'a.png', 'post_screenshot': 'b.png'},
        {'action': {'type': 'navigate_back'}, 'pre_screenshot': 'b.png', 'post_screenshot': 'a.png'},
        {'action': {'type': 'input_text', 'arguments': {'text': 'delete'}}, 'pre_screenshot': 'a.png'},
    ])


def media(tmp_path):
    for name in ('a', 'b'):
        Image.new('RGB', (4, 4), 'white').save(tmp_path / (name + '.png'))
    return tmp_path


class Scripted:
    identity = dict(model='test-model')

    def __init__(self, replies, capacity=None):
        self.replies, self.capacity = list(replies), capacity
        self.calls, self.prompts = 0, []

    def codes(self, identity, count):
        return ['AA', 'BB', 'CC'][:count]

    def _check(self, content):
        if self.capacity is not None and sum(i['type'] == 'image' for i in content) > self.capacity:
            raise ContextCapacityError('Complete trajectory exceeds context capacity; evidence is not truncated')

    def scores(self, content, prompt, answers):
        self._check(content)
        return [1., 0., 0.] if len(answers) == 3 else [2., 1.]

    def generate(self, content, prompt):
        self._check(content)
        self.prompts.append(prompt)
        reply = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        return reply


def test_album_renders_the_same_evidence_as_the_frozen_prior(tmp_path):
    root = media(tmp_path)
    album = EvidenceAlbum(trajectory(), root)
    content, bindings = trajectory_content(trajectory(), root)
    assert album.full == content and album.bindings == bindings
    assert [item for item in album.skeleton if item['type'] == 'image'] == []
    assert [item['text'] for item in album.skeleton if item['text'].startswith('Action')] == [
        item['text'] for item in content if item['type'] == 'text' and item['text'].startswith('Action')]
    assert album.content('indexed') is album.skeleton and album.content('full') is album.full


def test_tools_expose_execution_evidence_only(tmp_path):
    album = EvidenceAlbum(trajectory(), media(tmp_path))
    tools = EvidenceTools(album)
    inspected = tools.inspect(1)
    assert sum(item['type'] == 'image' for item in inspected) == 2
    text = '\n'.join(item['text'] for item in inspected if item['type'] == 'text')
    assert 'root_step' not in text and 'teacher' not in text and 'leak' not in text
    assert 'Action 1:' in text and 'Action 3:' in text
    compared = tools.compare(0, 1)
    assert sum(item['type'] == 'image' for item in compared) == 2
    assert sum(item['type'] == 'image' for item in tools.compare(0, 2)) == 1
    found = tools.find('DELETE')
    assert 'matched 1 actions' in found[0]['text'] and 'Action 3:' in found[0]['text']
    assert 'matched 0 actions' in tools.find('absent')[0]['text']


@pytest.mark.parametrize('text,expected', [
    ('INSPECT 2', dict(tool='INSPECT', arguments=[1])),
    ('reasoning first\nCOMPARE 1 3', dict(tool='COMPARE', arguments=[0, 2])),
    ('FIND delete now', dict(tool='FIND', arguments=['delete now'])),
    ('finish 3', dict(tool='FINISH', arguments=[2])),
    ('INSPECT 0', None), ('INSPECT 4', None), ('INSPECT', None), ('INSPECT 1 2', None),
    ('COMPARE 2 2', None), ('COMPARE 1', None), ('FIND', None), ('INSPECT x', None),
    ('no tool here', None), ('', None),
])
def test_parse_call_accepts_only_well_formed_calls(text, expected):
    assert parse_call(text, 3) == expected


def test_investigation_stops_when_the_agent_commits(tmp_path):
    backend = Scripted(['INSPECT 2', 'FIND delete', 'FINISH 2'])
    result = investigate(backend, trajectory(), media(tmp_path), config=Investigation('full', 8))
    assert result['protocol'] == AGENT_PROTOCOL and result['arm'] == 'full/8'
    assert result['terminated'] == 'finish' and result['committed_step'] == 1
    assert result['turns'] == 3 and backend.calls == 3
    assert result['tool_calls'] == dict(INSPECT=1, COMPARE=0, FIND=1, FINISH=1)
    assert result['invalid_calls'] == 0 and result['transcript_images_dropped'] == 0
    assert result['terminal_evidence_images'] == 5
    assert sum(result['pmf']) == pytest.approx(1.) and int(np.argmax(result['pmf'])) == 0
    assert 'Tool calls remaining: 8.' in backend.prompts[0]


def test_budget_exhaustion_still_yields_a_distribution(tmp_path):
    backend = Scripted(['INSPECT 1'])
    result = investigate(backend, trajectory(), media(tmp_path), config=Investigation('indexed', 2))
    assert result['terminated'] == 'budget_exhausted' and result['committed_step'] is None
    assert result['turns'] == 2 and result['tool_budget'] == 2
    assert sum(result['pmf']) == pytest.approx(1.) and result['evidence'] == 'indexed'
    assert result['terminal_evidence_images'] == 4


def test_invalid_reply_consumes_a_turn_and_is_corrected(tmp_path):
    backend = Scripted(['I am not sure', 'FINISH 1'])
    result = investigate(backend, trajectory(), media(tmp_path), config=Investigation('full', 2))
    assert result['invalid_calls'] == 1 and result['turns'] == 2
    assert result['transcript'][0]['valid'] is False and result['committed_step'] == 0
    assert result['tool_calls']['FINISH'] == 1


def test_context_capacity_keeps_the_transcript_text(tmp_path):
    backend = Scripted(['INSPECT 2', 'FINISH 2'], capacity=3)
    result = investigate(backend, trajectory(), media(tmp_path), config=Investigation('full', 8))
    assert result['terminated'] == 'finish' and result['committed_step'] == 1
    assert result['transcript_images_dropped'] == 2 and result['terminal_evidence_images'] == 3
    assert result['model_calls']['generation'] == 3


def test_matched_budget_equals_the_prior_call_count():
    assert matched_budget(3) == 16 and matched_budget(20) == 67
    assert Investigation('full', 'matched').resolved_budget(3) == 16
    assert Investigation('full', 'matched').arm == 'full/matched'
    with pytest.raises(ValueError, match='positive integer or matched'):
        Investigation('full', 0)
    with pytest.raises(ValueError, match='full or indexed'):
        Investigation('partial', 4)


def test_grid_covers_both_regimes_and_every_budget():
    cells = grid()
    assert len(cells) == len(EVIDENCE_REGIMES) * (len(TOOL_BUDGETS) + 1)
    assert [c.arm for c in cells[:len(TOOL_BUDGETS) + 1]] == [f'full/{b}' for b in (*TOOL_BUDGETS, 'matched')]
    assert len({c.arm for c in cells}) == len(cells)


def test_cost_and_identity_accompany_the_run(tmp_path):
    result = investigate(Scripted(['FINISH 1']), trajectory(), media(tmp_path))
    assert result['model'] == 'test-model' and result['model_identity'] == Scripted.identity
    assert result['optimizer_updates'] == 0 and result['model_calls'] == dict(generation=1, readout=1)
    assert result['seconds']['total'] == pytest.approx(sum(
        result['seconds'][k] for k in ('generation', 'tools', 'readout')))
    assert all(v >= 0 for v in result['seconds'].values())


def test_investigation_is_deterministic(tmp_path):
    root = media(tmp_path)
    replies = ['INSPECT 1', 'COMPARE 1 3', 'FINISH 3']
    first = investigate(Scripted(replies), trajectory(), root)
    second = investigate(Scripted(replies), trajectory(), root)
    for key in ('pmf', 'direct_scores', 'transcript', 'tool_calls', 'committed_step', 'action_codes'):
        assert first[key] == second[key]


def agentic_runs(arms=('full/8',), pmf=None, **overrides):
    data = frozen_input()
    runs = {}
    for arm in arms:
        runs[arm] = {}
        for episode in data['episodes']:
            runs[arm][episode['id']] = dict(
                episode_id=episode['id'], pmf=pmf or [.7, .2, .1], committed_step=0, terminated='finish',
                turns=3, invalid_calls=0, tool_calls=dict(INSPECT=2, COMPARE=0, FIND=0, FINISH=1),
                transcript_images_dropped=0, model_calls=dict(generation=3, readout=1),
                seconds=dict(generation=1., tools=.1, readout=.2, total=1.3), **overrides)
    return runs


def test_agentic_arms_are_scored_on_the_prior_comparison_set():
    data = frozen_input()
    data['agentic_baseline'] = agentic_runs(arms=('full/8', 'indexed/matched'))
    report = analyze(data)
    panel = report['agentic_baseline']
    assert panel['protocol'] == AGENT_PROTOCOL and panel['arms'] == ['full/8', 'indexed/matched']
    assert panel['comparison_set'] == report['root_probability']['variant_comparison_set']
    assert panel['metrics']['full/8']['estimate']['top1'] == 1.
    assert panel['metrics']['full/8']['estimate']['nll'] == pytest.approx(-np.log(.7))
    assert panel['behaviour']['full/8']['commit_top1'] == 1.
    assert panel['behaviour']['full/8']['terminations'] == dict(finish=2)
    assert panel['overhead']['full/8']['all']['mean_seconds'] == pytest.approx(1.3)
    assert panel['exclusions'] == []


def test_incomplete_arm_is_excluded_not_scored_on_a_subset():
    data = frozen_input()
    runs = agentic_runs(arms=('full/8', 'full/4'))
    del runs['full/4']['episode-B']
    data['agentic_baseline'] = runs
    report = analyze(data)
    assert report['agentic_baseline']['arms'] == ['full/8']
    assert report['agentic_baseline']['exclusions'] == [dict(arm='full/4',
        reason='incomplete_coverage_of_the_trajectory_pool', missing_episode_ids=['episode-B'])]
    assert 'agent/full/4' not in report['conditions']


def test_agentic_prior_drives_the_same_scheduler_and_contrast():
    data = frozen_input()
    data['agentic_baseline'] = agentic_runs(arms=('full/8',))
    report = analyze(data)
    assert len(report['paths']['agent/full/8']) == len(report['paths']['time/dp'])
    contrast = report['contrasts']['agent/full/8']
    assert contrast['changed'] == 'agent/full/8' and contrast['baseline'] == 'time/dp'
    assert contrast['inference']['confirmatory'] is False
    assert contrast['inference']['holm_p'] is None
    assert contrast['inference']['agentic_family_holm_p'] is not None
    assert report['agentic_family'] == ['agent/full/8']
    assert report['source_sha256']['agentic_investigator.py']


def test_agentic_family_has_its_own_multiplicity_adjustment():
    data = frozen_input()
    data['agentic_baseline'] = agentic_runs(arms=('full/4', 'full/8', 'indexed/4'))
    report = analyze(data)
    family = report['agentic_family']
    assert len(family) == 3
    raw = [report['contrasts'][label]['inference']['wilcoxon_participants']['p'] for label in family]
    adjusted = [report['contrasts'][label]['inference']['agentic_family_holm_p'] for label in family]
    assert all(a >= r for a, r in zip(adjusted, raw))
    assert max(adjusted) == pytest.approx(min(1., max(raw) * len(family)))
    assert report['contrasts']['policy/dp_scan']['inference']['agentic_family_holm_p'] is None


def test_agentic_panels_appear_only_when_the_baseline_was_run(tmp_path):
    data = frozen_input()
    plain = analyze(data)
    assert 'agentic_baseline' not in plain or plain['agentic_baseline'] is None
    data['agentic_baseline'] = agentic_runs()
    report = analyze(data)
    from socrates.analysis.evaluation import paper_table
    table = paper_table(report)
    assert 'Root localization, agentic baseline' in table and 'Agentic prior, measured time' in table
    assert 'Agentic arm' in table and 'Alternative-prior Holm p' in table
    assert 'Agentic arm' not in paper_table(plain)


def test_prior_readout_latency_is_reported_beside_the_agentic_overhead():
    from socrates.analysis.evaluation import paper_table
    data = frozen_input()
    for episode in data['episodes']:
        episode['prior_result'] = dict(
            readout_seconds=dict(direct=.1, proposals=.3, verification=.6, total=1.),
            readout_calls=dict(direct=1, proposals=3, verification=12))
    data['agentic_baseline'] = agentic_runs()
    report = analyze(data)
    panel = report['root_probability']['overhead']['all']
    assert panel['episodes'] == 2 and panel['mean_seconds'] == pytest.approx(1.)
    assert panel['mean_verification_seconds'] == pytest.approx(.6)
    assert panel['mean_readout_calls'] == pytest.approx(16.)
    assert panel['mean_readout_calls'] == matched_budget(3)
    table = paper_table(report)
    assert 'Prior readout' in table and 'Readout calls' in table
    assert 'Prior readout' not in paper_table(analyze(frozen_input()))


def test_cli_sweeps_the_grid_and_writes_arms(tmp_path):
    root = media(tmp_path)
    source = tmp_path / 'trajectory.json'
    source.write_text(trajectory().model_dump_json(), encoding='utf-8')
    output = tmp_path / 'nested' / 'agent.json'
    args = ['socrates-agent', '--trajectory', str(source), '--media-dir', str(root),
            '--model-path', str(root), '--code-registry', str(root / 'registry.json'),
            '--evidence', 'indexed', '--tool-budget', '2', '--tool-budget', 'matched',
            '--output', str(output)]
    with patch('sys.argv', args), patch('socrates.cli.FrozenQwen') as backend, \
            patch('socrates.cli.investigate') as run:
        run.side_effect = lambda b, t, m, *, config: dict(arm=config.arm, pmf=[1., 0., 0.])
        agent()
    value = json.loads(output.read_text(encoding='utf-8'))
    assert value['protocol'] == AGENT_PROTOCOL and value['episodes'] == 1
    assert value['arms'] == ['indexed/2', 'indexed/matched']
    assert set(value['runs']) == {'indexed/2', 'indexed/matched'}
    assert run.call_count == 2
    with patch('sys.argv', [*args, '--trajectory', str(source), '--episodes', str(source)]):
        with pytest.raises(SystemExit):
            agent()


def test_evaluate_cli_consumes_the_agent_output(tmp_path):
    source, agent_file = tmp_path / 'input.json', tmp_path / 'agent.json'
    source.write_text(json.dumps(frozen_input()), encoding='utf-8')
    agent_file.write_text(json.dumps(dict(protocol=AGENT_PROTOCOL, runs=agentic_runs())), encoding='utf-8')
    before = source.read_bytes()
    output = tmp_path / 'results'
    assert main(['--input', str(source), '--agentic', str(agent_file), '--output', str(output)]) == 0
    assert source.read_bytes() == before
    report = json.loads((output / 'report.json').read_text(encoding='utf-8'))
    assert report['agentic_baseline']['arms'] == ['full/8']
    assert 'agent/full/8' in report['conditions']
    with pytest.raises(SystemExit):
        main(['--agentic', str(agent_file), '--output', str(output)])