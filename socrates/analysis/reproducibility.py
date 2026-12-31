"""Provenance record binding local evaluation runs to code, prompts, and protocol constants.

Every digest is computed from the working tree at the time of the run. Local
inputs supplied by the caller are bound by their content; any artifact not
supplied is recorded as unavailable. Raw trajectories, screenshots, model
weights, fitted estimators, and participant records are not distributed with the
repository due to privacy and licensing constraints.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

from .evaluation import CONFIRMATORY_FAMILY, CONTRASTS, NOISE_GRID
from ..core.annotation import EXCLUSION_REASONS, LABEL_TYPES, ROOT_CONSTRUCT
from ..core.host import host_environment
from ..modules.agentic.prompts import (
    AGENT_BUDGET_NOTICE, AGENT_CORRECTION, AGENT_INDEXED_NOTICE, AGENT_TASK_PROMPT,
)
from ..modules.agentic.protocol import (
    AGENT_PROTOCOL, EVIDENCE_REGIMES, MATCHED_BUDGET, PRIOR_CALLS_PER_STEP, PRIOR_FIXED_CALLS,
    TOOL_BUDGETS, TOOLS,
)
from ..modules.cost.schema import CATEGORICAL, DEFAULT_SETTINGS, FEATURE_VERSION, NUMERIC, SCHEMA
from ..modules.probability.backend import CONTEXT_LIMIT, GENERATION_TOKENS, PROCESSOR_OPTIONS
from ..modules.probability.config import MODEL_NAME
from ..modules.probability.prompts import (
    ALTERNATIVE_PROMPT, CHOICE_PROMPT, PRIMARY_PROMPT, TRANSITION_PROMPT, VERIFY_PROMPT,
)
from ..modules.probability.registry import StepCodeRegistry
from ..runtime.review import POLICIES, OrderedReview
from ..runtime.study_protocol import (
    ALLOCATION_PROTOCOL, ARM_ASSIGNMENT_VERSION, CONTROL_POLICIES, HALVES, STRATA,
)

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ('code_registry', 'cost_model', 'study_manifest', 'case_artifacts')
EVALUATION_INPUTS = ('offline_input', 'cost_predictions', 'interactive_export', 'root_references',
                     'annotations', 'backgrounds', 'cost_samples', 'cost_settings', 'agentic_runs')

PROCEDURES = {
    'registry': 'socrates-registry --model-path <model_dir> --output <registry.json>',
    'prior': 'socrates-prior --trajectory <trajectory.json> --media-dir <media> --model-path <model_dir> '
             '--code-registry <registry.json> [--backend <backend.json>] --output <prior.json>',
    'agent': 'socrates-agent --episodes <episodes.json> --media-dir <media> --model-path <model_dir> '
             '--code-registry <registry.json> [--backend <backend.json>] [--evidence <regime> ...] '
             '[--tool-budget <budget> ...] --output <agent.json>',
    'cost_fit': 'socrates-fit --samples <timings.json> [--trajectories <episodes.json> --media-dir <media>] '
                '--training-task <task> ... [--settings <catboost.json>] --output <model.cbm>',
    'serve': 'socrates-serve --runtime-dir ./runtime --media-dir ./media --web-dir ./web/dist',
}

AVAILABILITY = {
    'included': ['implementation source under socrates/', 'verbatim prompts with their digests',
                 'protocol constants read from the implementation', 'annotation procedure and screening rules',
                 'interactive web review interface under web/', 'evaluation suite and automated tests'],
    'not_distributed': {
        'model_weights': 'base vision-language model weights are not distributed; obtain them under their own license',
        'case_artifacts': 'raw GUI trajectories and screenshots are withheld for privacy and licensing reasons',
        'cost_model': 'fitted cost-model weights and participant timing records are not distributed',
        'study_manifest': 'participant study logs and private manifests are not distributed',
    },
    'publication_boundary': 'scripts/check_repository.py excludes weights, screenshots, databases, '
                            'manuscript sources and runtime state from the tracked repository',
    'digest_rule': 'a caller-supplied file is bound by the sha256 of its bytes; a directory by the sha256 of '
                   'its sorted relative paths and file digests',
    'not_claimed': 'an artifact absent from this run is recorded as unavailable, not as verified',
}


def file_digest(path):
    path = Path(path)
    return dict(path=str(path), bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def tree_digest(path):
    root = Path(path)
    entries = [(p.relative_to(root).as_posix(), p.stat().st_size, file_digest(p)['sha256'])
               for p in sorted(root.rglob('*')) if p.is_file()]
    payload = json.dumps([[name, digest] for name, _, digest in entries], separators=(',', ':')).encode()
    return dict(path=str(root), files=len(entries), bytes=sum(size for _, size, _ in entries),
                sha256=hashlib.sha256(payload).hexdigest())


def implementation_digests():
    return {p.relative_to(PACKAGE_ROOT).as_posix(): file_digest(p)['sha256']
            for p in sorted(PACKAGE_ROOT.rglob('*.py'))}


PRIOR_PROMPTS = dict(PRIMARY_PROMPT=PRIMARY_PROMPT, ALTERNATIVE_PROMPT=ALTERNATIVE_PROMPT,
                     VERIFY_PROMPT=VERIFY_PROMPT, TRANSITION_PROMPT=TRANSITION_PROMPT, CHOICE_PROMPT=CHOICE_PROMPT)
AGENTIC_PROMPTS = dict(AGENT_TASK_PROMPT=AGENT_TASK_PROMPT, AGENT_CORRECTION=AGENT_CORRECTION,
                       AGENT_BUDGET_NOTICE=AGENT_BUDGET_NOTICE, AGENT_INDEXED_NOTICE=AGENT_INDEXED_NOTICE)


def prompt_record():
    return {name: dict(sha256=hashlib.sha256(text.encode('utf-8')).hexdigest(), text=text)
            for name, text in {**PRIOR_PROMPTS, **AGENTIC_PROMPTS}.items()}


def protocol_parameters():
    """Protocol constants held fixed by the implementation."""
    return dict(
        prior=dict(model=MODEL_NAME, processor_options=PROCESSOR_OPTIONS,
                   context_limit=CONTEXT_LIMIT, generation_tokens=GENERATION_TOKENS, decoding='greedy',
                   optimizer_updates=0, prompts=list(PRIOR_PROMPTS)),
        agentic=dict(protocol=AGENT_PROTOCOL, evidence_regimes=list(EVIDENCE_REGIMES), tools=list(TOOLS),
                     tool_budgets=list(TOOL_BUDGETS), matched_budget=MATCHED_BUDGET,
                     matched_budget_formula=dict(fixed_calls=PRIOR_FIXED_CALLS, calls_per_step=PRIOR_CALLS_PER_STEP),
                     readout='the prior action-code softmax and entropy smoothing, applied to the terminal evidence',
                     optimizer_updates=0, prompts=list(AGENTIC_PROMPTS)),
        cost=dict(schema=SCHEMA, feature_version=FEATURE_VERSION, numeric_features=len(NUMERIC),
                  categorical_features=list(CATEGORICAL), default_settings=DEFAULT_SETTINGS,
                  target='log1p(effective review seconds)', inverse='expm1'),
        review=dict(state_version=OrderedReview.VERSION, policies=list(POLICIES),
                    feedback=('before', 'at', 'after', 'uncertain'),
                    enforced_by='socrates.runtime.study_protocol.validate_study'),
        allocation=dict(protocol=ALLOCATION_PROTOCOL, strata=STRATA, halves=list(HALVES),
                        control_policies=list(CONTROL_POLICIES), arm_assignment_version=ARM_ASSIGNMENT_VERSION),
        analysis=dict(contrasts=CONTRASTS, confirmatory_family=list(CONFIRMATORY_FAMILY),
                      noise_grid=[list(pair) for pair in NOISE_GRID],
                      resampling='participant and task clusters drawn independently with replacement',
                      test='exact Wilcoxon signed-rank on reviewer means, Holm across the confirmatory family',
                      alternative_prior_multiplicity='Holm across alternative-prior arms, separate from the confirmatory family'))


def annotation_procedure():
    return dict(label_types=list(LABEL_TYPES), exclusion_reasons=EXCLUSION_REASONS, construct=ROOT_CONSTRUCT,
                readings='two independent annotators per episode, with disagreements resolved by adjudication',
                screening='socrates.analysis.annotation.screening_ledger',
                agreement='socrates.analysis.annotation.annotation_agreement',
                agreement_stage='before adjudication',
                coefficient='Cohen kappa on the label category and on the exact label signature')


def registry_binding(path):
    value = json.loads(Path(path).read_text(encoding='utf-8'))
    recomputed = StepCodeRegistry(tuple(value['texts']), tuple(value['token_ids'])).sha256
    return dict(**file_digest(path), available=True, codes=len(value['texts']),
                declared_sha256=value.get('sha256'), recomputed_sha256=recomputed,
                consistent=value.get('sha256', recomputed) == recomputed)


def cost_binding(path):
    binding = dict(**file_digest(path), available=True)
    contract = Path(str(path) + '.json')
    if contract.is_file():
        value = json.loads(contract.read_text(encoding='utf-8'))
        metadata = value.get('metadata', {})
        binding.update(contract=file_digest(contract), feature_version=metadata.get('feature_version'),
                       feature_contract_matches=metadata.get('feature_version') == FEATURE_VERSION,
                       training_rows=metadata.get('training_rows'), host=metadata.get('host'))
    return binding


def bind_artifact(name, path):
    if path is None:
        return dict(available=False, reason='not supplied to this run')
    path = Path(path)
    if not path.exists():
        return dict(available=False, path=str(path), reason='path does not exist')
    if name == 'code_registry':
        return registry_binding(path)
    if name == 'cost_model':
        return cost_binding(path)
    return dict(**(tree_digest(path) if path.is_dir() else file_digest(path)), available=True)


def repository_state(root):
    try:
        commit = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
        status = subprocess.check_output(['git', '-C', str(root), 'status', '--porcelain'], text=True)
    except (OSError, subprocess.CalledProcessError):
        return dict(commit=None, dirty=None, reason='git is unavailable or this is not a repository')
    return dict(commit=commit, dirty=bool(status.strip()), root=str(root))


def evaluation_bundle(inputs):
    """The commands that regenerate each reported panel from caller-supplied inputs."""
    supplied = {name: Path(inputs[name]) for name in EVALUATION_INPUTS
                if inputs.get(name) is not None and Path(inputs[name]).is_file()}
    digests = {name: file_digest(path)['sha256'] for name, path in supplied.items()}

    def run(label, command, required):
        missing = [name for name in required if name not in supplied]
        target = command[command.index('--output') + 1]
        return dict(label=label, command=command, inputs={name: digests[name] for name in required if name in digests},
                    outputs=[f'{target}/report.json', f'{target}/summary-tables.md'],
                    status='inputs not supplied' if missing else 'runnable', missing_inputs=missing)

    def argument(name, flag):
        return [flag, str(supplied[name])] if name in supplied else []

    runs = [run('offline', ['socrates-evaluate', *argument('offline_input', '--input'),
                            *argument('cost_predictions', '--predictions'), '--output', 'results/offline'],
                ['offline_input']),
            run('interactive', ['socrates-evaluate', *argument('interactive_export', '--interactive'),
                                *argument('root_references', '--references'), *argument('annotations', '--annotations'),
                                *argument('backgrounds', '--backgrounds'), '--output', 'results/interactive'],
                ['interactive_export']),
            run('pool_screening', ['socrates-evaluate', *argument('annotations', '--annotations'),
                                   *argument('backgrounds', '--backgrounds'), '--output', 'results/pool'],
                ['annotations'])]
    if 'agentic_runs' in supplied:
        runs.append(run('agentic', ['socrates-evaluate', *argument('offline_input', '--input'),
                                    *argument('cost_predictions', '--predictions'),
                                    *argument('agentic_runs', '--agentic'), '--output', 'results/agentic'],
                        ['offline_input', 'agentic_runs']))
    if 'interactive_export' in supplied and not {'root_references', 'annotations'} & supplied.keys():
        runs[1].update(status='inputs not supplied', missing_inputs=['root_references or annotations'])
    if 'cost_samples' in supplied:
        tasks = sorted({row['task_id'] for row in json.loads(supplied['cost_samples'].read_text(encoding='utf-8'))})
        for group in ('reviewer', 'application'):
            runs.append(dict(label=f'cold_start_{group}',
                command=['socrates-coldstart', '--samples', str(supplied['cost_samples']),
                         *[value for task in tasks for value in ('--training-task', task)],
                         *argument('cost_settings', '--settings'),
                         '--group', group, '--output', f'results/cold-start-{group}.json'],
                inputs={name: digests[name] for name in ('cost_samples', 'cost_settings') if name in digests},
                training_tasks=tasks,
                outputs=[f'results/cold-start-{group}.json'], status='runnable', missing_inputs=[]))
    return dict(inputs=digests, runs=runs, procedures=PROCEDURES)


def manifest(*, artifacts=None, evaluation_inputs=None, repository_root=None):
    root = Path(repository_root) if repository_root else PACKAGE_ROOT.parent
    return dict(schema_version='socrates-provenance', generated_by='socrates-reproduce',
                repository=repository_state(root), host=host_environment(),
                implementation_sha256=implementation_digests(), prompts=prompt_record(),
                protocol=protocol_parameters(), annotation_procedure=annotation_procedure(),
                artifacts={name: bind_artifact(name, (artifacts or {}).get(name)) for name in ARTIFACTS},
                evaluation=evaluation_bundle(evaluation_inputs or {}), availability=AVAILABILITY)
