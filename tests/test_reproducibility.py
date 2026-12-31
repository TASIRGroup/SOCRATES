"""The provenance manifest: digests of the working tree, protocol parameters read from the implementation, content bindings for caller-supplied inputs, and reachable evaluation commands."""

import hashlib
import json
from unittest.mock import patch

import pytest

from socrates.analysis.reproducibility import (
    ARTIFACTS, EVALUATION_INPUTS, PACKAGE_ROOT, PROCEDURES, bind_artifact, evaluation_bundle, file_digest,
    implementation_digests, manifest, prompt_record, protocol_parameters, repository_state, tree_digest,
)
from socrates.cli import reproduce
from socrates.modules.agentic.prompts import AGENT_TASK_PROMPT
from socrates.modules.agentic.protocol import AGENT_PROTOCOL, EVIDENCE_REGIMES, TOOL_BUDGETS, matched_budget
from socrates.modules.cost.schema import FEATURE_VERSION
from socrates.modules.probability.config import MODEL_NAME
from socrates.modules.probability.prompts import PRIMARY_PROMPT
from socrates.modules.probability.registry import StepCodeRegistry
from socrates.runtime.review import OrderedReview
from socrates.runtime.study_protocol import ALLOCATION_PROTOCOL


def test_implementation_and_prompt_digests_match_the_working_tree():
    digests = implementation_digests()
    assert 'analysis/evaluation.py' in digests and 'modules/probability/prompts.py' in digests
    for name in ('analysis/evaluation.py', 'core/annotation.py', 'modules/probability/prompts.py'):
        assert digests[name] == hashlib.sha256((PACKAGE_ROOT / name).read_bytes()).hexdigest()
    prompts = prompt_record()
    assert prompts['PRIMARY_PROMPT']['text'] == PRIMARY_PROMPT
    assert prompts['PRIMARY_PROMPT']['sha256'] == hashlib.sha256(PRIMARY_PROMPT.encode()).hexdigest()
    assert set(prompts) == {'PRIMARY_PROMPT', 'ALTERNATIVE_PROMPT', 'VERIFY_PROMPT', 'TRANSITION_PROMPT',
                            'CHOICE_PROMPT', 'AGENT_TASK_PROMPT', 'AGENT_CORRECTION', 'AGENT_BUDGET_NOTICE',
                            'AGENT_INDEXED_NOTICE'}
    assert prompts['AGENT_TASK_PROMPT']['sha256'] == hashlib.sha256(AGENT_TASK_PROMPT.encode()).hexdigest()


def test_protocol_parameters_are_read_from_the_implementation():
    protocol = protocol_parameters()
    assert protocol['prior']['model'] == MODEL_NAME
    assert protocol['prior']['decoding'] == 'greedy' and protocol['prior']['optimizer_updates'] == 0
    assert protocol['cost']['feature_version'] == FEATURE_VERSION
    assert protocol['review']['state_version'] == OrderedReview.VERSION
    assert protocol['allocation']['protocol'] == ALLOCATION_PROTOCOL
    assert protocol['analysis']['confirmatory_family'] == ['policy/dp_scan', 'policy/dp_midpoint',
                                                          'policy/dp_probability', 'cost/model', 'prior/predicted']
    agentic = protocol['agentic']
    assert agentic['protocol'] == AGENT_PROTOCOL and agentic['evidence_regimes'] == list(EVIDENCE_REGIMES)
    assert agentic['tool_budgets'] == list(TOOL_BUDGETS) and agentic['optimizer_updates'] == 0
    formula = agentic['matched_budget_formula']
    assert formula['fixed_calls'] + formula['calls_per_step'] * 9 == matched_budget(9)
    assert set(agentic['prompts']) | set(protocol['prior']['prompts']) == set(prompt_record())
    assert not set(agentic['prompts']) & set(protocol['prior']['prompts'])
    assert 'socrates-agent' in PROCEDURES['agent']


def test_absent_artifacts_are_unavailable_rather_than_hashed(tmp_path):
    record = manifest(repository_root=tmp_path)
    assert set(record['artifacts']) == set(ARTIFACTS)
    assert all(not item['available'] for item in record['artifacts'].values())
    assert record['artifacts']['cost_model']['reason'] == 'not supplied to this run'
    missing = bind_artifact('case_artifacts', tmp_path / 'absent')
    assert missing['available'] is False and missing['reason'] == 'path does not exist'
    assert record['availability']['not_claimed'].endswith('not as verified')


def test_file_and_directory_bindings_are_content_digests(tmp_path):
    source = tmp_path / 'timings.json'
    source.write_text('[{"task_id": "t1"}]', encoding='utf-8')
    binding = bind_artifact('study_manifest', source)
    assert binding['sha256'] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert binding['bytes'] == source.stat().st_size and binding['available'] is True
    folder = tmp_path / 'cases'
    folder.mkdir()
    (folder / 'b.png').write_bytes(b'second')
    (folder / 'a.png').write_bytes(b'first')
    first = tree_digest(folder)
    assert first['files'] == 2 and first['bytes'] == 11
    (folder / 'a.png').write_bytes(b'changed')
    assert tree_digest(folder)['sha256'] != first['sha256']
    assert file_digest(source)['sha256'] == binding['sha256']


def test_registry_binding_recomputes_the_declared_digest(tmp_path):
    path = tmp_path / 'registry.json'
    StepCodeRegistry(('AA', 'AB'), (101, 102)).save(path)
    binding = bind_artifact('code_registry', path)
    assert binding['codes'] == 2 and binding['consistent'] is True
    assert binding['recomputed_sha256'] == binding['declared_sha256']
    value = json.loads(path.read_text(encoding='utf-8'))
    value['token_ids'] = [101, 999]
    path.write_text(json.dumps(value), encoding='utf-8')
    assert bind_artifact('code_registry', path)['consistent'] is False


def test_cost_binding_checks_the_feature_contract(tmp_path):
    path = tmp_path / 'model.cbm'
    path.write_bytes(b'estimator')
    contract = tmp_path / 'model.cbm.json'
    contract.write_text(json.dumps(dict(metadata=dict(feature_version=FEATURE_VERSION, training_rows=120))), encoding='utf-8')
    binding = bind_artifact('cost_model', path)
    assert binding['feature_contract_matches'] is True and binding['training_rows'] == 120
    assert binding['contract']['sha256'] == hashlib.sha256(contract.read_bytes()).hexdigest()
    contract.write_text(json.dumps(dict(metadata=dict(feature_version='mismatched-contract'))), encoding='utf-8')
    assert bind_artifact('cost_model', path)['feature_contract_matches'] is False


def samples(path):
    rows = [dict(task_id=task, episode_id=task + '-e', step_index=i, reviewer_id=p, cost_seconds=2.)
            for task in ('t1', 't2') for p in ('p01', 'p02') for i in range(2)]
    path.write_text(json.dumps(rows), encoding='utf-8')
    return path


def test_evaluation_bundle_resolves_runnable_commands(tmp_path):
    offline, predictions = tmp_path / 'offline.json', tmp_path / 'predictions.json'
    export, labels = tmp_path / 'interactive.json', tmp_path / 'annotations.json'
    for path in (offline, predictions, export, labels):
        path.write_text('{}', encoding='utf-8')
    settings = tmp_path / 'settings.json'
    settings.write_text(json.dumps(dict(iterations=4, depth=2)), encoding='utf-8')
    agent_runs = tmp_path / 'agent.json'
    agent_runs.write_text('{}', encoding='utf-8')
    bundle = evaluation_bundle(dict(offline_input=offline, cost_predictions=predictions, interactive_export=export,
                                    annotations=labels, cost_samples=samples(tmp_path / 'timings.json'),
                                    cost_settings=settings, agentic_runs=agent_runs))
    runs = {run['label']: run for run in bundle['runs']}
    assert runs['offline']['status'] == 'runnable'
    assert runs['offline']['command'][:3] == ['socrates-evaluate', '--input', str(offline)]
    assert runs['offline']['inputs']['offline_input'] == hashlib.sha256(offline.read_bytes()).hexdigest()
    assert runs['interactive']['status'] == 'runnable' and '--annotations' in runs['interactive']['command']
    assert runs['cold_start_reviewer']['training_tasks'] == ['t1', 't2']
    assert runs['cold_start_reviewer']['command'].count('--training-task') == 2
    assert runs['cold_start_application']['command'][-1] == 'results/cold-start-application.json'
    assert runs['offline']['outputs'] == ['results/offline/report.json', 'results/offline/summary-tables.md']
    for group in ('reviewer', 'application'):
        run = runs[f'cold_start_{group}']
        assert run['outputs'] == [run['command'][-1]]
        assert run['command'][run['command'].index('--settings') + 1] == str(settings)
        assert run['inputs']['cost_settings'] == hashlib.sha256(settings.read_bytes()).hexdigest()
    assert set(bundle['inputs']) == {'offline_input', 'cost_predictions', 'interactive_export', 'annotations',
                                     'cost_samples', 'cost_settings', 'agentic_runs'}
    assert runs['agentic']['status'] == 'runnable'
    assert runs['agentic']['command'][runs['agentic']['command'].index('--agentic') + 1] == str(agent_runs)
    assert runs['agentic']['outputs'] == ['results/agentic/report.json', 'results/agentic/summary-tables.md']
    assert 'agentic' not in {run['label'] for run in evaluation_bundle(dict(offline_input=offline))['runs']}
    without_pool = evaluation_bundle(dict(agentic_runs=agent_runs))
    assert {run['label']: run for run in without_pool['runs']}['agentic']['missing_inputs'] == ['offline_input']
    unset = evaluation_bundle(dict(cost_samples=samples(tmp_path / 'timings.json')))
    assert '--settings' not in {run['label']: run for run in unset['runs']}['cold_start_reviewer']['command']
    partial = evaluation_bundle(dict(interactive_export=export))
    assert {run['label']: run for run in partial['runs']}['interactive']['missing_inputs'] == ['root_references or annotations']
    assert {run['label']: run for run in partial['runs']}['pool_screening']['status'] == 'inputs not supplied'


def test_repository_state_records_the_commit_and_the_working_tree(tmp_path):
    outside = repository_state(tmp_path)
    assert outside['commit'] is None and outside['dirty'] is None and 'not a repository' in outside['reason']
    inside = repository_state(PACKAGE_ROOT.parent)
    if inside['commit'] is not None:
        assert len(inside['commit']) == 40 and isinstance(inside['dirty'], bool)


def test_cli_writes_the_manifest_and_refuses_to_overwrite_an_input(tmp_path):
    offline = tmp_path / 'offline.json'
    offline.write_text('{}', encoding='utf-8')
    output = tmp_path / 'manifest.json'
    args = ['socrates-reproduce', '--output', str(output), '--offline-input', str(offline),
            '--repository-root', str(tmp_path)]
    with patch('sys.argv', args):
        reproduce()
    record = json.loads(output.read_text(encoding='utf-8'))
    assert record['schema_version'] == 'socrates-provenance'
    assert record['evaluation']['inputs']['offline_input'] == hashlib.sha256(offline.read_bytes()).hexdigest()
    assert record['artifacts']['cost_model']['available'] is False
    assert record['annotation_procedure']['agreement_stage'] == 'before adjudication'
    assert record['repository']['commit'] is None
    with patch('sys.argv', ['socrates-reproduce', '--output', str(offline), '--offline-input', str(offline)]):
        with pytest.raises(SystemExit):
            reproduce()
    assert json.loads(offline.read_text(encoding='utf-8')) == {}


def test_every_declared_evaluation_input_is_reachable_from_the_cli(tmp_path):
    args = ['socrates-reproduce', '--output', str(tmp_path / 'manifest.json')]
    for name in EVALUATION_INPUTS:
        path = tmp_path / f'{name}.json'
        path.write_text('[]', encoding='utf-8')
        args += ['--' + name.replace('_', '-'), str(path)]
    with patch('sys.argv', args):
        reproduce()
    record = json.loads((tmp_path / 'manifest.json').read_text(encoding='utf-8'))
    assert set(record['evaluation']['inputs']) == set(EVALUATION_INPUTS)
