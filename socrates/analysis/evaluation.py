"""Assembly of the reported panels from evaluation inputs and collected sessions.

The comparison set, the contrast list and the confirmatory family are fixed before
any outcome is read. The prior, the cost estimator and the selection policies are
evaluated on that shared set, and the human sessions are joined to the same
trajectories. Each panel carries its own denominator, so a reported mean states
which records produced it."""

import argparse
import hashlib
import json
import math
import zlib
from pathlib import Path

import numpy as np

from .annotation import annotation_agreement, screening_ledger, verified_references
from .metrics import (
    cost_metrics, ideal_answer, noisy_feedback, path_metrics, positive, ranks, replay, root_metrics,
    summarize, summarize_cost,
)
from .stats import crossover_inference, holm, paired_inference
from ..core.annotation import Annotation, ParticipantBackground
from ..core.host import host_environment
from ..modules.agentic.protocol import AGENT_PROTOCOL
from ..modules.cost.schema import NUMERIC
from ..modules.probability.distribution import normalize

ROOT_KEYS = ['top1', 'top3', 'mrr', 'nll', 'brier', 'nrps']
QUERY_KEYS = ['queries', 'cov1', 'cov2', 'cov4', 'cov8', 'query_auc']
TIME_KEYS = ['seconds', 'cost_cov1', 'cost_cov2', 'cost_cov3', 'cost_auc']
OUTCOME_KEYS = ['correct', 'wrong', 'unresolved', 'queries', 'seconds']
SESSION_TIME_KEYS = ['seconds', 'inspection_seconds', 'history_seconds']
FEEDBACK_KEYS = OUTCOME_KEYS + ['direction_error_rate', 'abstain_rate', 'abstentions']
POLICIES = ('scan', 'midpoint', 'probability', 'dp')

# Feedback perturbation grid, varied one failure mode at a time from the
# noiseless ideal-feedback baseline so direction errors and abstentions are
# separately attributable.
NOISE_GRID = ((0., 0.), (.05, 0.), (.1, 0.), (.2, 0.), (.3, 0.), (0., .05), (0., .1), (0., .2))

# Confirmatory and descriptive comparisons. Holm's step-down adjustment is applied across the
# confirmatory family, so the reported significance of any one contrast accounts
# for the others tested on the same sessions. The remaining contrasts decompose
# the same conditions and are reported without confirmatory multiplicity adjustment.
CONTRASTS = {
    'policy/dp_scan': ('time/dp', 'time/scan'),
    'policy/dp_midpoint': ('time/dp', 'time/midpoint'),
    'policy/dp_probability': ('time/dp', 'time/probability'),
    'cost/model': ('ablation/model/predicted', 'ablation/model/equal'),
    'prior/predicted': ('ablation/model/predicted', 'ablation/uniform/predicted'),
    'cost/uniform': ('ablation/uniform/predicted', 'ablation/uniform/equal'),
    'prior/equal': ('ablation/model/equal', 'ablation/uniform/equal'),
    'prior/oracle': ('ablation/model/oracle', 'ablation/uniform/oracle'),
    'regret/model': ('ablation/model/predicted', 'ablation/model/oracle'),
    'regret/uniform': ('ablation/uniform/predicted', 'ablation/uniform/oracle'),
}
CONFIRMATORY_FAMILY = ('policy/dp_scan', 'policy/dp_midpoint', 'policy/dp_probability',
                       'cost/model', 'prior/predicted')
COST_INPUTS = ('equal', 'predicted', 'oracle')
HETEROGENEITY_CONTRASTS = ('policy/dp_scan', 'cost/model')


def bucket(n):
    return 'short' if n <= 10 else 'medium' if n <= 30 else 'long'


def exact_root(e):
    ref = e['reference']
    return ref.get('step_index') if ref.get('status') == 'ROOT_STEP' and ref.get('human_verified') is True else None


def row(e, metrics, person=None, **extra):
    return dict(episode_id=e['id'], task_id=e['task_id'], participant=person,
                length_bucket=bucket(len(e['pmf'])), metrics=metrics, **extra)


def validate(data, predictions):
    people, episodes = data['participants'], data['episodes']
    if len(people) != 6 or len(set(people)) != 6:
        raise ValueError('Declare six distinct participants')
    if len({e['id'] for e in episodes}) != len(episodes):
        raise ValueError('Duplicate episode identity')
    tasks, duplicates = {}, {}
    for e in episodes:
        p, fold = e['pmf'], e['cost_fold']
        normalize(p)
        if fold not in ('A', 'B') or not math.isclose(sum(p), 1., abs_tol=1e-9):
            raise ValueError('Expected A/B folds and normalized PMFs')
        for key, groups in ((e['task_id'], tasks), (e.get('duplicate_group_id'), duplicates)):
            if key is not None:
                if key in groups and groups[key] != fold:
                    raise ValueError('Task or duplicate identity leaks across folds')
                groups[key] = fold
        root = exact_root(e)
        if root is not None and not 0 <= root < len(p):
            raise ValueError('Root index outside episode')
        for person in people:
            for field in ('measured', 'answers'):
                values = e.get(field, {}).get(person)
                if values is not None and len(values) != len(p):
                    raise ValueError('Step records must match the trajectory length')
            pred = predictions.get(e['id'], {}).get(person)
            if pred is not None:
                if pred['fit_fold'] != ('B' if fold == 'A' else 'A'):
                    raise ValueError('Predictions must come from the opposite fold')
                positive(pred['reviewer'], len(p))
    for fold, model in data.get('cost_models', {}).items():
        training_ids = model.get('training_ids', [])
        if fold not in ('A', 'B') or not set(training_ids).issubset({e['id'] for e in episodes}):
            raise ValueError('Unknown cost-model fold or training identity')
        if any(e['cost_fold'] != fold for e in episodes if e['id'] in training_ids):
            raise ValueError('Cost-model training identities cross folds')


def budgets(data):
    result = {}
    for train, test in (('A', 'B'), ('B', 'A')):
        scan = [dict(episode_id=e['id'], participant=p, seconds=sum(e['measured'][p]))
                for e in data['episodes'] if e['cost_fold'] == train for p in data['participants']
                if positive(e.get('measured', {}).get(p))]
        median = float(np.median([r['seconds'] for r in scan])) if scan else None
        result[test] = dict(training_fold=train, complete_scan_pairs=len(scan), median_scan_seconds=median,
                            values=[f * median for f in (.1, .25, .5)] if median else None)
    return result


def probability_evaluation(data):
    methods = {name: [] for name in ('uniform', 'final_step', 'Direct', 'MConfidence', 'MTransition')}
    excluded = []
    inputs = data.get('probability_methods', {})

    def checked(vector, n):
        if len(vector) != n:
            raise ValueError('Probability-method vector length mismatch')
        if not math.isclose(sum(vector), 1., abs_tol=1e-9):
            raise ValueError('Probability methods require final normalized PMFs')
        return vector

    for e in data['episodes']:
        root = exact_root(e)
        prior = e.get('prior_result', {})
        direct = inputs.get('Direct', {}).get(e['id'], prior.get('direct'))
        confidence = inputs.get('MConfidence', {}).get(e['id'], prior.get('mconfidence'))
        missing = [name for name, vector in (('Direct', direct), ('MConfidence', confidence)) if vector is None]
        if root is None or missing:
            excluded.append(dict(episode_id=e['id'], reason='non_exact_reference' if root is None else 'missing_probability_method', methods=missing))
            continue
        n = len(e['pmf'])
        vectors = dict(uniform=[1 / n] * n, final_step=[0.] * (n - 1) + [1.],
                       Direct=direct, MConfidence=confidence, MTransition=e['pmf'])
        for name, vector in vectors.items():
            methods[name].append(row(e, root_metrics(checked(vector, n), root, ranking_only=name == 'final_step')))
    # Alternative vision-language priors are compared on the shared comparison set
    # MTransition was scored on, holding reference roots and trajectories fixed.
    shared = [r['episode_id'] for r in methods['MTransition']]
    lookup = {e['id']: e for e in data['episodes']}
    variants, variant_priors, variant_exclusions = {}, {}, []
    for name, vectors in (data.get('probability_variants') or {}).items():
        missing = [eid for eid in shared if vectors.get(eid) is None]
        if missing:
            variant_exclusions.append(dict(variant=name, reason='incomplete_coverage_of_the_shared_comparison_set',
                                           missing_episode_ids=missing))
            continue
        checked_vectors = {eid: checked(vectors[eid], len(lookup[eid]['pmf'])) for eid in shared}
        variant_priors[name] = checked_vectors
        variants[name] = [row(lookup[eid], root_metrics(checked_vectors[eid], exact_root(lookup[eid]))) for eid in shared]
    return dict(methods={name: summarize(rows, ROOT_KEYS) for name, rows in methods.items()},
                records=methods, exclusions=excluded,
                variants={name: summarize(rows, ROOT_KEYS) for name, rows in variants.items()},
                variant_priors=variant_priors,
                variant_records=variants, variant_exclusions=variant_exclusions,
                variant_comparison_set=shared, overhead=prior_overhead(data['episodes'], shared))


def prior_overhead(episodes, shared):
    """Readout latency of the prior on the comparison set, broken down by query kind."""
    lookup = {e['id']: e for e in episodes}
    rows = [(lookup[eid], lookup[eid]['prior_result']['readout_seconds'], lookup[eid]['prior_result']['readout_calls'])
            for eid in shared if (lookup[eid].get('prior_result') or {}).get('readout_seconds')]
    panels = {}
    for label, group in {'all': rows, **{b: [r for r in rows if r[0]['length_bucket'] == b]
                                         for b in ('short', 'medium', 'long')}}.items():
        if not group:
            continue
        totals = [seconds['total'] for _, seconds, _ in group]
        panels[label] = dict(episodes=len(group),
            mean_steps=float(np.mean([len(e['pmf']) for e, _, _ in group])),
            mean_seconds=float(np.mean(totals)), p95_seconds=float(np.percentile(totals, 95)),
            max_seconds=float(np.max(totals)),
            **{f'mean_{kind}_seconds': float(np.mean([seconds[kind] for _, seconds, _ in group]))
               for kind in ('direct', 'proposals', 'verification')},
            mean_readout_calls=float(np.mean([sum(calls.values()) for _, _, calls in group])))
    return panels


def agentic_evaluation(data, shared):
    """The autonomous-investigation baseline, scored beside the prior.

    An arm is one cell of the evidence-availability by tool-budget grid. An arm
    enters when it covers the whole trajectory pool, so every arm and the prior
    are scored on one denominator. The arm's own committed action is reported
    apart from its read-out distribution: committing is the agent's decision, the
    distribution is what a scheduler uses.
    """
    runs = data.get('agentic_baseline') or {}
    if not runs:
        return None
    lookup = {e['id']: e for e in data['episodes']}
    pool = list(lookup)
    priors, metrics, records, behaviour, overhead, exclusions = {}, {}, {}, {}, {}, []
    for arm, episodes in sorted(runs.items()):
        missing = [eid for eid in pool if episodes.get(eid) is None]
        if missing:
            exclusions.append(dict(arm=arm, reason='incomplete_coverage_of_the_trajectory_pool',
                                   missing_episode_ids=missing))
            continue
        vectors = {}
        for eid in pool:
            vector = episodes[eid]['pmf']
            if len(vector) != len(lookup[eid]['pmf']) or not math.isclose(sum(vector), 1., abs_tol=1e-9):
                raise ValueError('Agentic arms require final normalized PMFs matching the trajectory')
            vectors[eid] = vector
        priors[arm] = vectors
        scored = [eid for eid in shared if eid in lookup]
        rows = [row(lookup[eid], root_metrics(vectors[eid], exact_root(lookup[eid]))) for eid in scored]
        metrics[arm] = summarize(rows, ROOT_KEYS)
        records[arm] = rows
        runs_scored = [episodes[eid] for eid in scored]
        committed = [r for r in runs_scored if r['committed_step'] is not None]
        behaviour[arm] = dict(episodes=len(scored), committed=len(committed),
            commit_rate=len(committed) / len(scored) if scored else None,
            commit_top1=float(np.mean([r['committed_step'] == exact_root(lookup[r['episode_id']])
                                       for r in committed])) if committed else None,
            terminations={reason: sum(r['terminated'] == reason for r in runs_scored)
                          for reason in sorted({r['terminated'] for r in runs_scored})},
            mean_turns=float(np.mean([r['turns'] for r in runs_scored])) if runs_scored else None,
            invalid_calls=sum(r['invalid_calls'] for r in runs_scored),
            transcript_images_dropped=sum(r['transcript_images_dropped'] for r in runs_scored))
        groups = {'all': scored, **{b: [eid for eid in scored if bucket(len(lookup[eid]['pmf'])) == b]
                                    for b in ('short', 'medium', 'long')}}
        overhead[arm] = {}
        for label, ids in groups.items():
            if not ids:
                continue
            cells = [episodes[eid] for eid in ids]
            seconds = [r['seconds']['total'] for r in cells]
            overhead[arm][label] = dict(episodes=len(ids),
                mean_steps=float(np.mean([len(lookup[eid]['pmf']) for eid in ids])),
                mean_seconds=float(np.mean(seconds)), p95_seconds=float(np.percentile(seconds, 95)),
                max_seconds=float(np.max(seconds)),
                mean_generation_calls=float(np.mean([r['model_calls']['generation'] for r in cells])),
                mean_tool_calls=float(np.mean([sum(r['tool_calls'].values()) for r in cells])),
                mean_readout_seconds=float(np.mean([r['seconds']['readout'] for r in cells])))
    return dict(protocol=AGENT_PROTOCOL, comparison_set=shared, arms=sorted(priors), priors=priors,
                metrics=metrics, records=records, behaviour=behaviour, overhead=overhead, exclusions=exclusions)


SIMPLE_BASELINES = ('reviewer_mean', 'step_index', 'density', 'text_length', 'visual_delta', 'ridge')
BASELINE_COLUMNS = {'density': ('interface_density',), 'text_length': ('action_text_length',),
                    'visual_delta': ('visual_delta',), 'ridge': NUMERIC}
RIDGE_PENALTY = 1.


def step_value(e, i, name):
    if name == 'step_index':
        return float(i)
    steps = e.get('steps') or []
    value = (steps[i].get('cost_features') or {}).get(name) if i < len(steps) else None
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else math.nan


def fit_simple_baselines(data, people):
    """Per-reviewer cost baselines fitted on A-fold timings only.

    All linear baselines share the learned model's log1p link so the comparison
    isolates model capacity rather than the response transform. Predictions are
    floored at the reviewer's smallest observed A-fold cost, keeping them inside
    the observed support. reviewer_mean and step_index need no evidence features;
    the feature baselines are fitted wherever cost features exist and carry
    their own denominators.
    """
    fits = {}
    for person in people:
        records = [(e, i, d) for e in data['episodes'] if e['cost_fold'] == 'A'
                   for i, d in enumerate(e.get('measured', {}).get(person, [])) if positive([d])]
        if not records:
            continue
        targets = np.log1p([d for _, _, d in records])
        fits[person, 'reviewer_mean'] = dict(kind='mean', value=float(np.mean([d for _, _, d in records])))
        values = {name: np.array([step_value(e, i, name) for e, i, _ in records])
                  for name in ('step_index', *NUMERIC)}
        for name in SIMPLE_BASELINES[1:]:
            columns = ('step_index',) if name == 'step_index' else BASELINE_COLUMNS[name]
            block = np.column_stack([values[c] for c in columns])
            usable = [j for j in range(block.shape[1]) if np.isfinite(block[:, j]).any()]
            if not usable:
                continue
            block = block[:, usable]
            means = np.nanmean(block, axis=0)
            block = np.where(np.isfinite(block), block, means)
            stds = block.std(axis=0)
            stds[stds == 0] = 1.
            design = (block - means) / stds
            penalty = RIDGE_PENALTY if name == 'ridge' else 0.
            gram = design.T @ design + penalty * np.eye(design.shape[1])
            beta = np.linalg.lstsq(gram, design.T @ (targets - targets.mean()), rcond=None)[0]
            fits[person, name] = dict(kind='linear', columns=[columns[j] for j in usable],
                means=means, stds=stds, beta=beta, intercept=float(targets.mean()),
                floor=float(min(d for _, _, d in records)))
    return fits


def predict_simple(fit, e, i):
    if fit['kind'] == 'mean':
        return fit['value']
    x = np.array([step_value(e, i, c) for c in fit['columns']])
    x = np.where(np.isfinite(x), x, fit['means'])
    value = fit['intercept'] + float(((x - fit['means']) / fit['stds']) @ fit['beta'])
    return max(math.expm1(value), fit['floor'])


def cost_evaluation(data, predictions):
    people = data['participants']
    fit = [(e, p, d) for e in data['episodes'] if e['cost_fold'] == 'A'
           for p in people for d in e.get('measured', {}).get(p, []) if positive([d])]
    methods = {name: [] for name in ('global', 'length', 'reviewer', *SIMPLE_BASELINES)}
    if not fit:
        return dict(methods={}, unavailable='No valid A-fold cost-fit records')
    global_median = float(np.median([d for _, _, d in fit]))
    medians = {(p, b): float(np.median(values)) for p in people for b in ('short', 'medium', 'long')
               if (values := [d for e, person, d in fit if person == p and bucket(len(e['pmf'])) == b])}
    simple = fit_simple_baselines(data, people)
    excluded = []
    for e in data['episodes']:
        if e['cost_fold'] != 'B':
            continue
        for person in people:
            actual = e.get('measured', {}).get(person, [])
            valid = [i for i, d in enumerate(actual) if positive([d])]
            pred = predictions.get(e['id'], {}).get(person)
            if not valid or pred is None or (person, bucket(len(e['pmf']))) not in medians:
                excluded.append(dict(episode_id=e['id'], participant=person, reason='missing_timing_prediction_or_training_stratum'))
                continue
            vectors = {'global': [global_median] * len(valid),
                       'length': [medians[person, bucket(len(e['pmf']))]] * len(valid),
                       'reviewer': [pred['reviewer'][i] for i in valid]}
            for name in SIMPLE_BASELINES:
                if (person, name) in simple:
                    vectors[name] = [predict_simple(simple[person, name], e, i) for i in valid]
            for name, vector in vectors.items():
                metrics = cost_metrics(vector, [actual[i] for i in valid])
                methods[name].append(row(e, metrics, person, valid_steps=len(valid),
                    excluded_step_indices=[i for i in range(len(e['pmf'])) if i not in valid]))
    return dict(fit_fold='A', test_fold='B', fit_records=len(fit), training_median=global_median,
                methods={name: summarize_cost(rows) for name, rows in methods.items()}, records=methods, exclusions=excluded,
                baselines_without_fit=[dict(participant=p, baseline=n) for p in people for n in SIMPLE_BASELINES
                                       if (p, n) not in simple])


def analyze(data, predictions=None):
    predictions = predictions if predictions is not None else data.get('cost_predictions', {})
    validate(data, predictions)
    people, episodes = data['participants'], data['episodes']
    budget = budgets(data)
    probability = probability_evaluation(data)
    agentic = agentic_evaluation(data, probability['variant_comparison_set'])
    variant_priors = probability['variant_priors']
    agent_priors = (agentic or {}).get('priors', {})
    unit = {name: [] for name in POLICIES}
    results = {f'time/{name}': [] for name in POLICIES}
    results.update({f'ablation/{prior}/{cost}': [] for prior in ('uniform', 'model') for cost in COST_INPUTS})
    results.update({f'feedback/{policy}/{feedback}': [] for policy in ('static', 'dp') for feedback in ('ideal', 'recorded')})
    results.update({f'noise/e{error:.2f}_a{abstain:.2f}': [] for error, abstain in NOISE_GRID})
    results.update({f'variant/{name}': [] for name in variant_priors})
    results.update({f'agent/{arm}': [] for arm in agent_priors})
    exclusions, feedback_exclusions, unit_exclusions = [], [], []
    for e in episodes:
        p, root = e['pmf'], exact_root(e)
        n = len(p)
        if root is None:
            unit_exclusions.append(dict(episode_id=e['id'], reason='non_exact_reference'))
            continue
        ideal = lambda i: ideal_answer(root, i)
        for policy in POLICIES:
            path = replay(p, [1.] * n, [1.] * n, policy, ideal, root)
            unit[policy].append(row(e, path_metrics(path), path=path))
        for person in people:
            actual = e.get('measured', {}).get(person)
            pred = predictions.get(e['id'], {}).get(person)
            if not positive(actual) or pred is None or budget[e['cost_fold']]['values'] is None:
                exclusions.append(dict(episode_id=e['id'], participant=person, reason='incomplete_timing_prediction_or_training_budget'))
                continue
            c = pred['reviewer']

            def execute(condition, prior, costs, policy, feedback):
                path = replay(prior, costs, actual, policy, feedback, root)
                results[condition].append(row(e, path_metrics(path, budget[e['cost_fold']]['values']), person, path=path))

            for policy in POLICIES:
                execute('time/' + policy, p, c, policy, ideal)
            # Alternative model priors and agentic priors drive the same cost-aware
            # scheduler on the same predicted costs, isolating the source of the prior.
            for name, vectors in variant_priors.items():
                if e['id'] in vectors:
                    execute('variant/' + name, vectors[e['id']], c, 'dp', ideal)
            for arm, vectors in agent_priors.items():
                execute('agent/' + arm, vectors[e['id']], c, 'dp', ideal)
            for prior in ('uniform', 'model'):
                for cost in COST_INPUTS:
                    # The oracle arm schedules on the reviewer's realized timings, so it
                    # is the best tree available under perfect cost knowledge and the
                    # reference against which prediction regret is measured.
                    execute(f'ablation/{prior}/{cost}', [1 / n] * n if prior == 'uniform' else p,
                            {'equal': [1.] * n, 'predicted': c, 'oracle': actual}[cost], 'dp', ideal)
            for error_rate, abstain_rate in NOISE_GRID:
                # The draw is seeded from the pair and the grid cell, so the sweep is
                # reproducible and independent of episode or participant iteration order.
                rng = np.random.default_rng(zlib.crc32(f"{e['id']}|{person}|{error_rate}|{abstain_rate}".encode()))
                execute(f'noise/e{error_rate:.2f}_a{abstain_rate:.2f}', p, c, 'dp',
                        noisy_feedback(ideal, error_rate=error_rate, abstain_rate=abstain_rate, rng=rng))
            answers = e.get('answers', {}).get(person)
            if answers is None or not all(a in ('before', 'at', 'after', 'uncertain', 'unable') for a in answers):
                feedback_exclusions.append(dict(episode_id=e['id'], participant=person, reason='incomplete_answers'))
                continue
            for policy in ('static', 'dp'):
                for feedback in ('ideal', 'recorded'):
                    execute(f'feedback/{policy}/{feedback}', p, c, policy, ideal if feedback == 'ideal' else lambda i: answers[i])
    summaries = {name: summarize(rows, FEEDBACK_KEYS if name.startswith(('feedback/', 'noise/')) else
                  ['queries', 'seconds', 'cost_auc'] if name.startswith('ablation/') else TIME_KEYS, people)
                 for name, rows in results.items()}
    contrasts = {label: paired_difference(results, changed, baseline, people)
                 for label, (changed, baseline) in CONTRASTS.items()}
    alternative_family = [f'variant/{name}' for name in variant_priors] + [f'agent/{arm}' for arm in agent_priors]
    for label in alternative_family:
        contrasts[label] = paired_difference(results, label, 'time/dp', people)
    adjusted = holm({label: contrasts[label]['inference']['wilcoxon_participants']['p']
                     for label in CONFIRMATORY_FAMILY})
    # Alternative-prior arms (stronger MLLMs and autonomous-investigation arms)
    # share one Holm-adjusted family, separate from the five confirmatory contrasts.
    alt_adjusted = holm({label: contrasts[label]['inference']['wilcoxon_participants']['p']
                         for label in alternative_family}) if alternative_family else {}
    agent_family = [f'agent/{arm}' for arm in agent_priors]
    agent_adjusted = holm({label: contrasts[label]['inference']['wilcoxon_participants']['p']
                           for label in agent_family}) if agent_family else {}
    for label, contrast in contrasts.items():
        contrast['inference']['holm_p'] = adjusted.get(label)
        contrast['inference']['confirmatory'] = label in CONFIRMATORY_FAMILY
        contrast['inference']['alternative_prior_holm_p'] = alt_adjusted.get(label)
        contrast['inference']['agentic_family_holm_p'] = agent_adjusted.get(label)
    counts = {fold: {b: sum(e['cost_fold'] == fold and bucket(len(e['pmf'])) == b for e in episodes)
                    for b in ('short', 'medium', 'long')} for fold in ('A', 'B')}
    return dict(protocol='socrates-evaluation', synthetic=data.get('synthetic'),
        participants=people, root_probability=probability, cost=cost_evaluation(data, predictions),
        agentic_baseline=agentic, agentic_family=agent_family, alternative_prior_family=alternative_family,
        unit_queries={name: summarize(rows, QUERY_KEYS) for name, rows in unit.items()}, unit_paths=unit,
        conditions=summaries, paths=results, contrasts=contrasts, contrast_family=list(CONTRASTS),
        confirmatory_family=list(CONFIRMATORY_FAMILY), budgets=budget,
        heterogeneity=heterogeneity(results, episodes, people),
        scheduler_overhead=scheduler_overhead({**{f'unit/{k}': v for k, v in unit.items()}, **results}, episodes),
        host=host_environment(),
        exclusions=exclusions, feedback_exclusions=feedback_exclusions, unit_exclusions=unit_exclusions,
        design=dict(partitions=counts, matches_strata=all(v == dict(short=8, medium=9, long=8) for v in counts.values())),
        source_sha256={name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in {
            'scheduler.py': Path(__file__).resolve().parents[1] / 'modules' / 'scheduler.py',
            'agentic_investigator.py': Path(__file__).resolve().parents[1] / 'modules' / 'agentic' / 'investigator.py',
            'evaluation.py': Path(__file__), 'evaluation_metrics.py': Path(__file__).with_name('metrics.py'),
            'evaluation_stats.py': Path(__file__).with_name('stats.py')}.items()})


def scheduler_overhead(results, episodes):
    # Selection overhead is host wall time, reported by policy and trajectory length
    # so the O(T^3) precompute can be read against the reviewer's inspection budget.
    steps = {e['id']: len(e['pmf']) for e in episodes}
    panels = {}
    for name, rows in results.items():
        if not rows:
            continue
        groups = {'all': rows, **{b: [r for r in rows if r['length_bucket'] == b]
                                  for b in ('short', 'medium', 'long')}}
        panels[name] = {label: dict(pairs=len(group),
            mean_steps=float(np.mean([steps[r['episode_id']] for r in group])),
            mean_seconds=float(np.mean([r['metrics']['precompute_seconds'] for r in group])),
            p95_seconds=float(np.percentile([r['metrics']['precompute_seconds'] for r in group], 95)),
            max_seconds=float(np.max([r['metrics']['precompute_seconds'] for r in group])))
            for label, group in groups.items() if group}
    return panels


def difference_rows(results, changed, baseline):
    lookup = {(r['episode_id'], r['participant']): r for r in results[baseline]}
    return [dict(episode_id=r['episode_id'], task_id=r['task_id'], participant=r['participant'],
                 length_bucket=r['length_bucket'], metrics=dict(
        seconds_delta=r['metrics']['seconds'] - lookup[r['episode_id'], r['participant']]['metrics']['seconds']))
        for r in results[changed]]


def difference_summary(rows, changed, baseline, people, *, replicates=4000):
    return dict(changed=changed, baseline=baseline, delta='changed - baseline; negative is faster',
                **summarize(rows, ['seconds_delta'], people),
                inference=paired_inference([dict(participant=r['participant'], task=r['task_id'],
                                                 value=r['metrics']['seconds_delta']) for r in rows],
                                           replicates=replicates))


def paired_difference(results, changed, baseline, people):
    return difference_summary(difference_rows(results, changed, baseline), changed, baseline, people)


def application_of(e):
    if e.get('application_id'):
        return e['application_id']
    steps = e.get('steps') or []
    return steps[0].get('application_id') if steps else None


def heterogeneity(results, episodes, people):
    """Subgroup decomposition of the two headline confirmatory contrasts.

    Strata are fixed by trajectory length, by the reviewer's within-trajectory
    cost dispersion, and by application. Each stratum keeps the paired design and
    the reviewer x task clustering; its estimate weights the reviewers present in
    that stratum equally, so stratum denominators are reported alongside it.
    Strata are descriptive and use 4000 bootstrap draws, matching the
    confirmatory family.
    """
    lookup = {e['id']: e for e in episodes}
    dispersion = {}
    for rows in results.values():
        for r in rows:
            values = lookup[r['episode_id']].get('measured', {}).get(r['participant'])
            if positive(values):
                a = np.asarray(values, dtype=float)
                dispersion[r['episode_id'], r['participant']] = float(a.std() / a.mean())
    cuts = np.percentile(list(dispersion.values()), [100 / 3, 200 / 3]) if dispersion else None
    panels = {}
    for label in HETEROGENEITY_CONTRASTS:
        changed, baseline = CONTRASTS[label]
        rows = difference_rows(results, changed, baseline)
        applications = {}
        for r in rows:
            name = application_of(lookup[r['episode_id']])
            if name is not None:
                applications.setdefault(name, []).append(r)
        strata = {
            'length_bucket': {b: [r for r in rows if r['length_bucket'] == b] for b in ('short', 'medium', 'long')},
            'cost_dispersion': {} if cuts is None else {
                'low': [r for r in rows if dispersion.get((r['episode_id'], r['participant']), math.inf) <= cuts[0]],
                'middle': [r for r in rows if cuts[0] < dispersion.get((r['episode_id'], r['participant']), -math.inf) <= cuts[1]],
                'high': [r for r in rows if dispersion.get((r['episode_id'], r['participant']), -math.inf) > cuts[1]]},
            'application': applications,
        }
        panels[label] = {axis: {name: difference_summary(group, changed, baseline,
                                                         sorted({r['participant'] for r in group}), replicates=4000)
                                for name, group in groups.items() if group}
                         for axis, groups in strata.items()}
        panels[label]['cost_dispersion_cuts'] = None if cuts is None else [float(x) for x in cuts]
    return panels


def analyze_interactive(collection, references):
    study, rows, excluded = collection['study'], [], []
    people = study['participants']
    controlled = study['protocol'] == 'interactive-crossover'
    if len(people) != 6 or len(set(people)) != 6 or study['protocol'] not in ('interactive-review', 'interactive-crossover'):
        raise ValueError('Interactive analysis requires the six-person interactive-review or interactive-crossover study')
    episodes = {e['id']: e for e in study['episodes']}
    seen = set()
    for review in collection['reviews']:
        person = review['participant']
        if person not in people:
            raise ValueError('Unknown participant')
        for session in review.get('sessions', []):
            eid = session['episode_id']
            key = eid, person
            if key in seen:
                raise ValueError('Duplicate participant-trajectory session')
            seen.add(key)
            e = episodes[eid]
            reference = references[eid]
            if reference.get('status') != 'ROOT_STEP' or reference.get('human_verified') is not True or session.get('technical_interruption'):
                excluded.append(dict(episode_id=eid, participant=person, reason='technical_interruption_or_non_exact_reference'))
                continue
            if session.get('status') not in ('resolved', 'unresolved'):
                excluded.append(dict(episode_id=eid, participant=person, reason='unfinished_session'))
                continue
            n = len(e['steps'])
            root = reference['step_index']
            submitted = session['submitted_step_offset']
            inspections = session['inspections']
            queries, seconds = session['queries'], session['active_seconds']
            if not 0 <= root < n or submitted is not None and not 0 <= submitted < n:
                raise ValueError('Reference or submitted step outside trajectory')
            if type(queries) is not int or queries != len(inspections) or not 0 <= queries <= 8:
                raise ValueError('Interactive sessions count every inspection, including Revisit, within eight checks')
            if any(type(i['checkpoint']) is not int or not 0 <= i['checkpoint'] < n for i in inspections):
                raise ValueError('Inspection checkpoint outside trajectory')
            if session['status'] == 'resolved':
                if submitted is None or not any(i['checkpoint'] == submitted and i.get('answer') == 'at'
                                                for i in inspections):
                    raise ValueError('Resolved submission must be an inspected checkpoint answered at')
            elif submitted is not None:
                raise ValueError('Unresolved session carries no submitted root')
            times = [i['seconds'] for i in inspections] + [session.get('history_seconds', 0.)]
            if not all(math.isfinite(v) and v >= 0 for v in [*times, seconds]) or not math.isclose(sum(times), seconds, abs_tol=1e-5):
                raise ValueError('Active time must include all inspections and history exactly once')
            outcome = 'unresolved' if submitted is None else 'correct' if submitted == root else 'wrong'
            metrics = {k: float(outcome == k) for k in ('correct', 'wrong', 'unresolved')}
            metrics.update(queries=queries, seconds=seconds,
                inspection_seconds=sum(i['seconds'] for i in inspections),
                history_seconds=session.get('history_seconds', 0.))
            events = session['events']
            revisits = [ev for ev in events if ev['kind'] == 'revisit']
            superseded = {i for ev in revisits for i in ev['superseded']}
            wrong_directions = sum(1 for i in superseded
                                   if events[i]['kind'] == 'answer'
                                   and events[i]['answer'] in ('before', 'at', 'after')
                                   and events[i]['answer'] != ideal_answer(root, events[i]['checkpoint']))
            rows.append(dict(episode_id=eid, task_id=e['task_id'], participant=person,
                length_bucket=bucket(n), metrics=metrics, inspections=inspections,
                arm=session.get('arm', 'socrates'), half=session.get('half'),
                policy_name=session.get('policy_name', 'dp'),
                repeated_inspections=queries - len({i['checkpoint'] for i in inspections}),
                revisits=len(revisits), superseded_wrong_directions=wrong_directions,
                timing_invalid_inspections=sum(i.get('timing_valid') is False for i in inspections)))
    groups = {'overall': rows, **{b: [r for r in rows if r['length_bucket'] == b] for b in ('short', 'medium', 'long')}}
    missing = [dict(episode_id=eid, participant=p) for eid in episodes for p in people if (eid, p) not in seen]
    revisited = [r for r in rows if r['revisits']]
    corrective = [r for r in rows if r['superseded_wrong_directions']]

    def correct_rate(items):
        return float(np.mean([r['metrics']['correct'] for r in items])) if items else None

    return dict(participants=people,
        interactive={name: summarize(items, OUTCOME_KEYS, people) for name, items in groups.items()},
        interactive_time={name: summarize(items, SESSION_TIME_KEYS, people) for name, items in groups.items()},
        interactive_time_valid={name: summarize([r for r in items if not r['timing_invalid_inspections']], SESSION_TIME_KEYS, people)
                                for name, items in groups.items()},
        scorable_sessions=len(rows), excluded=excluded, missing_sessions=missing, records=rows,
        revisit_recovery=dict(revisits=sum(r['revisits'] for r in rows),
            sessions_with_revisit=len(revisited), correct_rate_after_revisit=correct_rate(revisited),
            discarded_wrong_directions=sum(r['superseded_wrong_directions'] for r in rows),
            sessions_discarding_a_wrong_direction=len(corrective),
            correct_rate_after_discarding_a_wrong_direction=correct_rate(corrective)),
        timing_invalid_inspections=sum(r['timing_invalid_inspections'] for r in rows),
        arms=arm_comparison(rows, people) if controlled else None,
        raw_counts={k: sum(r['metrics'][k] for r in rows) for k in ('correct', 'wrong', 'unresolved')})


ARM_METRICS = ('correct', 'wrong', 'unresolved', 'seconds', 'inspection_seconds', 'queries')


def arm_comparison(rows, people):
    """Compare the two policies each reviewer met on their assigned half.

    The reviewer is the pairing unit: every reviewer contributes one mean per
    arm, and the halves are matched on the length profile. Session-level effect
    sizes are descriptive; the test runs on the six reviewer differences
    (SOCRATES minus control).
    """
    arms = sorted({r['arm'] for r in rows})
    if len(arms) == 2 and 'socrates' in arms:
        arms = ['socrates', next(a for a in arms if a != 'socrates')]
    grouped = {arm: [r for r in rows if r['arm'] == arm] for arm in arms}
    return dict(protocol='interactive-crossover', arms=arms,
        policies=sorted({r['policy_name'] for r in rows}),
        sessions={arm: len(group) for arm, group in grouped.items()},
        halves={arm: sorted({r['half'] for r in group if r['half']}) for arm, group in grouped.items()},
        estimates={arm: summarize(group, ARM_METRICS, people) for arm, group in grouped.items()},
        contrasts={key: crossover_inference([dict(participant=r['participant'], task=r['task_id'],
                                                  arm=r['arm'], value=r['metrics'][key]) for r in rows])
                   for key in ARM_METRICS})


BACKGROUND_SOURCES = (('interactive', ('interactive', 'overall')), ('replay_dp', ('conditions', 'time/dp')))
BACKGROUND_KEYS = ('correct', 'seconds', 'queries')


def experience_association(pairs):
    # Six reviewers give six points, so the association between experience and an
    # outcome is reported as a rank correlation with its sample size, not as a test.
    if len(pairs) < 3 or len({x for x, _ in pairs}) < 2 or len({y for _, y in pairs}) < 2:
        return dict(reviewers=len(pairs), rho=None)
    x, y = np.asarray([p[0] for p in pairs]), np.asarray([p[1] for p in pairs])
    return dict(reviewers=len(pairs), rho=float(np.corrcoef(ranks(x), ranks(y))[0, 1]))


def background_panel(backgrounds, report):
    """Reviewer experience joined to that reviewer's own mean outcome."""
    people = report.get('participants')
    if people is not None and sorted(b['participant'] for b in backgrounds) != sorted(people):
        raise ValueError('Participant backgrounds must cover exactly the study roster')
    sources = {}
    for name, path in BACKGROUND_SOURCES:
        node = report
        for key in path:
            node = (node or {}).get(key)
        sources[name] = (node or {}).get('per_participant') or {}
    rows = []
    for background in backgrounds:
        person = background['participant']
        rows.append(dict(**background, outcomes={
            name: {k: (panel.get(person, {}).get('estimate') or {}).get(k) for k in BACKGROUND_KEYS}
            for name, panel in sources.items()}))
    associations = {f'{name}/{key}': experience_association(
                        [(r['gui_agent_years'], r['outcomes'][name][key]) for r in rows
                         if r['outcomes'][name][key] is not None])
                    for name, _ in BACKGROUND_SOURCES for key in BACKGROUND_KEYS}
    return dict(protocol='participant-background', participants=rows,
                experience='gui_agent_years', associations=associations)


def json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return 'Infinity' if value > 0 else '-Infinity' if value < 0 else None
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


def contrast_table(report):
    contrasts = report.get('contrasts', {})
    if not contrasts:
        return ''
    alternative = any(c['inference'].get('alternative_prior_holm_p') is not None for c in contrasts.values())
    headers = ['Contrast', 'Pairs', 'Delta (s)', 'CI low (s)', 'CI high (s)',
               "Cliff's delta", 'Rank-biserial', 'Wilcoxon p', 'Holm p'] + (
        ['Alternative-prior Holm p'] if alternative else [])
    lines = ['| ' + ' | '.join(headers) + ' |',
             '| --- | ' + ' | '.join('---:' for _ in headers[1:]) + ' |']
    for label, contrast in contrasts.items():
        inference = contrast['inference']
        interval = inference['bootstrap'] or {}
        wilcoxon = inference['wilcoxon_participants']
        cells = [contrast.get('pairs'), inference['point'], interval.get('ci_low'), interval.get('ci_high'),
                 inference['cliffs_delta'], wilcoxon['rank_biserial'], wilcoxon['p'], inference.get('holm_p')]
        if alternative:
            cells.append(inference.get('alternative_prior_holm_p'))
        lines.append('| ' + ' | '.join([label, *['n/a' if v is None else f'{v:.4f}' if isinstance(v, float)
                                                 else str(v) for v in cells]]) + ' |')
    return '\n'.join(lines)


def arm_table(report):
    arms = report.get('arms')
    if not arms:
        return ''
    headers = ['Metric', 'Arms', 'Reviewers', 'Delta', 'CI low', 'CI high',
               "Cliff's delta", 'Rank-biserial', 'Wilcoxon p']
    lines = ['| ' + ' | '.join(headers) + ' |',
             '| --- | --- | ' + ' | '.join('---:' for _ in headers[2:]) + ' |']
    for key, contrast in arms['contrasts'].items():
        interval = contrast['bootstrap'] or {}
        wilcoxon = contrast['wilcoxon_participants']
        cells = [len(contrast['per_participant']), contrast['point'], interval.get('ci_low'),
                 interval.get('ci_high'), contrast['cliffs_delta'], wilcoxon['rank_biserial'], wilcoxon['p']]
        lines.append('| ' + ' | '.join([key, f"{contrast['minuend']} - {contrast['subtrahend']}",
                                        *['n/a' if v is None else f'{v:.4f}' if isinstance(v, float) else str(v)
                                          for v in cells]]) + ' |')
    return '\n'.join(lines)


def prior_overhead_table(report):
    panel = (report.get('root_probability') or {}).get('overhead') or {}
    if not panel:
        return ''
    lines = ['| Prior readout | Episodes | Mean steps | Mean (s) | p95 (s) | Max (s) | '
             'Direct (s) | Proposals (s) | Verification (s) | Readout calls |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for label, values in panel.items():
        cells = [values['episodes'], values['mean_steps'], values['mean_seconds'], values['p95_seconds'],
                 values['max_seconds'], values['mean_direct_seconds'], values['mean_proposals_seconds'],
                 values['mean_verification_seconds'], values['mean_readout_calls']]
        lines.append('| ' + ' | '.join([label, *[f'{v:.3f}' if isinstance(v, float) else str(v) for v in cells]]) + ' |')
    return '\n'.join(lines)


def agentic_table(report):
    panel = report.get('agentic_baseline')
    if not panel or not panel['arms']:
        return ''
    lines = ['| Agentic arm | Episodes | Commit rate | Commit top-1 | Mean turns | Invalid calls | Terminations |',
             '| --- | ---: | ---: | ---: | ---: | ---: | --- |']
    for arm in panel['arms']:
        behaviour = panel['behaviour'][arm]
        cells = [behaviour['episodes'], behaviour['commit_rate'], behaviour['commit_top1'],
                 behaviour['mean_turns'], behaviour['invalid_calls']]
        lines.append('| ' + ' | '.join([arm, *[f'{v:.3f}' if isinstance(v, float) else str(v) for v in cells],
                                        ', '.join(f'{k}={v}' for k, v in behaviour['terminations'].items())]) + ' |')
    cost = ['| Agentic arm | Length | Episodes | Mean steps | Mean (s) | p95 (s) | Max (s) | Model calls | Tool calls |',
            '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for arm in panel['arms']:
        for label, values in panel['overhead'][arm].items():
            cells = [values['episodes'], values['mean_steps'], values['mean_seconds'], values['p95_seconds'],
                     values['max_seconds'], values['mean_generation_calls'], values['mean_tool_calls']]
            cost.append('| ' + ' | '.join([arm, label, *[f'{v:.3f}' if isinstance(v, float) else str(v)
                                                         for v in cells]]) + ' |')
    return '\n'.join(lines) + '\n\n' + '\n'.join(cost)


def annotation_table(report):
    blocks = []
    screening = report.get('annotation_screening')
    if screening:
        lines = ['| Pool screening | Episodes | Disposition |', '| --- | ---: | --- |']
        lines.append(f"| ROOT_STEP, causally verified | {screening['exact_roots']} | scored |")
        lines.append(f"| ROOT_STEP, unverified | {screening['unverified']['count']} | "
                     f"excluded: {screening['unverified']['reason']} |")
        for label, exclusion in screening['excluded'].items():
            lines.append(f"| {label} | {exclusion['count']} | excluded: {exclusion['reason']} |")
        lines.append(f"| Unresolved readings | {screening['unresolved']['count']} | "
                     f"excluded: {screening['unresolved']['reason']} |")
        lines.append(f"| Screened | {screening['screened']} | |")
        blocks.append('\n'.join(lines))
    agreement = report.get('annotation_agreement')
    if agreement:
        category, exact = agreement['category'], agreement['exact_label']
        cells = [('Paired episodes', agreement['paired_episodes']),
                 ('Unpaired episodes', agreement['unpaired_episodes']),
                 ('Category observed agreement', category['observed']),
                 ('Category chance agreement', category['expected']),
                 ('Category kappa', category['kappa']),
                 ('Exact-label kappa', exact['kappa']),
                 ('Joint ROOT_STEP pairs', agreement['joint_root_step']),
                 ('Precise-step agreement', agreement['precise_step_agreement']),
                 ('Median step distance', agreement['median_step_distance']),
                 ('Conflicts before adjudication', len(agreement['conflicts'])),
                 ('Adjudicated episodes', agreement['adjudicated_episodes'])]
        lines = [f"| Agreement ({agreement['stage']}) | Value |", '| --- | ---: |']
        lines += [f'| {label} | ' + ('n/a' if value is None else f'{value:.4f}' if isinstance(value, float)
                                     else str(value)) + ' |' for label, value in cells]
        blocks.append('\n'.join(lines))
    return '\n\n'.join(blocks)


def background_table(report):
    panel = report.get('participant_backgrounds')
    if not panel:
        return ''
    outcomes = [f'{name} {key}' for name, _ in BACKGROUND_SOURCES for key in BACKGROUND_KEYS]
    headers = ['Participant', 'Occupation', 'Software years', 'GUI-agent years', 'Debugging', *outcomes]
    lines = ['| ' + ' | '.join(headers) + ' |',
             '| --- | --- | ---: | ---: | --- | ' + ' | '.join('---:' for _ in outcomes) + ' |']
    for item in panel['participants']:
        cells = [item['participant'], item['occupation'], f"{item['software_years']:g}",
                 f"{item['gui_agent_years']:g}", item['debugging_frequency']]
        cells += ['n/a' if (value := item['outcomes'][name][key]) is None else f'{value:.3f}'
                  for name, _ in BACKGROUND_SOURCES for key in BACKGROUND_KEYS]
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def participant_table(report):
    # Headline estimates weight participants equally. This panel exposes each
    # participant's own mean, so between-reviewer spread is readable alongside the
    # aggregate it contributes to.
    panels = [(name.removeprefix('time/'), summary, TIME_KEYS)
              for name, summary in report.get('conditions', {}).items() if name.startswith('time/')]
    panels += [(f'interactive/{name}', summary, OUTCOME_KEYS)
               for name, summary in report.get('interactive', {}).items()]
    panels += [(f'contrast/{name}', summary, ['seconds_delta'])
               for name, summary in report.get('contrasts', {}).items()]
    blocks = []
    for label, summary, keys in panels:
        per = summary.get('per_participant') or {}
        if not per:
            continue
        people = list(per)
        lines = ['| ' + ' | '.join([label, 'Metric', *people]) + ' |',
                 '| --- | --- | ' + ' | '.join('---:' for _ in people) + ' |']
        for key in keys:
            cells = ['n/a' if (value := per[person]['estimate'].get(key)) is None else f'{value:.3f}'
                     for person in people]
            lines.append('| ' + ' | '.join([label, key, *cells]) + ' |')
        blocks.append('\n'.join(lines))
    return '\n\n'.join(blocks)


def paper_table(report):
    conditions = report.get('conditions', {})
    grouped = {prefix: {name.removeprefix(prefix): summary for name, summary in conditions.items()
                        if name.startswith(prefix)} for prefix in ('time/', 'ablation/', 'feedback/', 'noise/', 'variant/', 'agent/')}
    agentic = report.get('agentic_baseline') or {}
    localization = [('Root localization', report.get('root_probability', {}).get('methods', {}), ROOT_KEYS),
                    ('Root localization, alternative models', report.get('root_probability', {}).get('variants', {}), ROOT_KEYS)]
    if agentic.get('arms'):
        localization.append(('Root localization, agentic baseline', agentic['metrics'], ROOT_KEYS))
    inputs = [('Prior and cost inputs', grouped['ablation/'], ['queries', 'seconds', 'cost_auc'])]
    if grouped['variant/']:
        inputs.append(('Alternative-model prior, measured time', grouped['variant/'], TIME_KEYS))
    if agentic.get('arms'):
        inputs.append(('Agentic prior, measured time', grouped['agent/'], TIME_KEYS))
    tables = [
        ('RQ1', [('Interactive sessions', report.get('interactive', {}), OUTCOME_KEYS),
                 ('Session time', report.get('interactive_time', {}), SESSION_TIME_KEYS),
                 ('Session time, uninterrupted', report.get('interactive_time_valid', {}), SESSION_TIME_KEYS),
                 ('Policy arms', (report.get('arms') or {}).get('estimates', {}), ARM_METRICS)]),
        ('RQ2', [*localization,
                 ('Inspection costs', report.get('cost', {}).get('methods', {}), ['mae', 'medae', 'rmse', 'bias', 'rho'])]),
        ('RQ3', [('Unit query costs', report.get('unit_queries', {}), ['queries', 'cov2', 'cov4', 'cov8', 'query_auc']),
                 ('Measured time', grouped['time/'], TIME_KEYS)]),
        ('RQ4', [*inputs,
                 ('Feedback', grouped['feedback/'], FEEDBACK_KEYS),
                 ('Feedback noise', grouped['noise/'], FEEDBACK_KEYS)]),
    ]
    blocks = []
    for rq, panels in tables:
        keys = list(dict.fromkeys(key for _, _, metrics in panels for key in metrics))
        headers = [f'{key} (s)' if key in ('mae', 'medae', 'rmse', 'bias', 'seconds') else key for key in keys]
        if rq == 'RQ1':
            headers.insert(0, 'Scorable sessions')
        lines = ['| ' + ' | '.join([rq, 'Method', *headers]) + ' |',
                 '| --- | --- | ' + ' | '.join('---:' for _ in headers) + ' |']
        for panel, methods, _ in panels:
            for name, summary in (methods or {'n/a': {'estimate': {}}}).items():
                values = summary['estimate']
                formatted = ['n/a' if values.get(k) is None else str(values[k]) if not math.isfinite(values[k]) else f'{values[k]:.3f}' for k in keys]
                if rq == 'RQ1':
                    formatted.insert(0, str(summary.get('pairs', 'n/a')))
                lines.append('| ' + ' | '.join([panel, name, *formatted]) + ' |')
        blocks.append('\n'.join(lines))
    spread = participant_table(report)
    inference = contrast_table(report)
    arms = arm_table(report)
    agentic_panel = agentic_table(report)
    prior_cost = prior_overhead_table(report)
    annotations = annotation_table(report)
    backgrounds = background_table(report)
    return '\n\n'.join(blocks + [panel for panel in (prior_cost, agentic_panel, annotations, backgrounds,
                                                     inference, arms, spread) if panel]) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description='Evaluate RQ1-4 from offline inputs and interactive review exports.')
    parser.add_argument('--input', type=Path, help='Offline evaluation input JSON (RQ2-4)')
    parser.add_argument('--predictions', type=Path, help='Reviewer cost predictions JSON')
    parser.add_argument('--agentic', type=Path, help='socrates-agent output; complete arms are scored beside the prior')
    parser.add_argument('--interactive', type=Path, help='Interactive study export JSON (RQ1)')
    parser.add_argument('--references', type=Path, help='Verified exact-root references for interactive sessions')
    parser.add_argument('--annotations', type=Path, help='Dual-annotator reference labels for the screened pool')
    parser.add_argument('--backgrounds', type=Path, help='Participant background records')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.input is None and args.interactive is None and args.annotations is None:
        parser.error('Provide --input, --interactive or --annotations')
    if args.interactive is None and args.references is not None:
        parser.error('--references must accompany --interactive')
    if args.interactive is not None and args.references is None and args.annotations is None:
        parser.error('--interactive requires --references or --annotations')
    if args.agentic is not None and args.input is None:
        parser.error('--agentic must accompany --input')
    paths = [p for p in (args.input, args.predictions, args.agentic, args.interactive, args.references,
                         args.annotations, args.backgrounds) if p is not None]
    try:
        outputs = [args.output / 'report.json', args.output / 'summary-tables.md']
        if any(p.resolve() in {source.resolve() for source in paths} for p in outputs):
            raise ValueError('Outputs must not overwrite inputs')

        def load(path):
            return json.loads(path.read_text(encoding='utf-8-sig'))

        data = load(args.input) if args.input else None
        if args.agentic:
            data['agentic_baseline'] = load(args.agentic)['runs']
        report = analyze(data, load(args.predictions) if args.predictions else None) if data else {}
        annotations = None
        if args.annotations:
            annotations = [Annotation.model_validate(a).model_dump() for a in load(args.annotations)]
            report['annotation_screening'] = screening_ledger(annotations)
            report['annotation_agreement'] = annotation_agreement(annotations)
        if args.interactive:
            references = load(args.references) if args.references else verified_references(annotations)
            report.update(analyze_interactive(load(args.interactive), references))
        if args.backgrounds:
            report['participant_backgrounds'] = background_panel(
                [ParticipantBackground.model_validate(b).model_dump() for b in load(args.backgrounds)], report)
        report['input_sha256'] = {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        args.output.mkdir(parents=True, exist_ok=True)
        outputs[0].write_text(json.dumps(json_safe(report), indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
        outputs[1].write_text(paper_table(report), encoding='utf-8')
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, f'Evaluation error: {error}\n')
    print(f'Evaluation written to {args.output.resolve()}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
