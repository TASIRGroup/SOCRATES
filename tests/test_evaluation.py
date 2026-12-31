"""The reported panels: rank and probability scores, feedback and budget accounting, shared comparison sets and fold isolation, the crossover contrast, the noise grid, cost baselines, heterogeneity strata, and the interactive session ledger."""

import copy
import json
import math

import numpy as np
import pytest

from socrates.analysis.evaluation import (
    CONTRASTS, SIMPLE_BASELINES, analyze, analyze_interactive, fit_simple_baselines, main, paper_table, predict_simple,
)
from socrates.analysis.metrics import (
    Policy, cost_metrics, ideal_answer, noisy_feedback, path_metrics, replay, root_metrics, summarize, summarize_cost,
)
from socrates.modules.probability import confidence_mixture


def frozen_input():
    people = [f'p{i:02}' for i in range(1, 7)]
    episodes, predictions = [], {}
    for fold in ('A', 'B'):
        eid = 'episode-' + fold
        episodes.append(dict(id=eid, task_id='task-' + fold, cost_fold=fold,
            length_bucket='short', pmf=[.1, .8, .1],
            reference=dict(status='ROOT_STEP', human_verified=True, step_index=0),
            measured={p: [2., 3., 4.] if fold == 'A' else [10., 20., 30.] for p in people},
            answers={p: ['at', 'before', 'before'] for p in people}))
        predictions[eid] = {p: dict(fit_fold='B' if fold == 'A' else 'A', reviewer=[2., 3., 4.]) for p in people}
    return dict(participants=people, episodes=episodes, cost_predictions=predictions,
                probability_methods={name: {e['id']: e['pmf'] for e in episodes} for name in ('Direct', 'MConfidence')})


def interactive_input():
    people = [f'p{i:02}' for i in range(1, 7)]
    episode = dict(id='held-out', task_id='held-out-task', steps=[{}, {}, {}])
    session = dict(episode_id=episode['id'], status='resolved', submitted_step_offset=0, queries=3,
                   active_seconds=11., history_seconds=2., inspections=[
                       dict(checkpoint=1, seconds=2., answer='after'),
                       dict(checkpoint=1, seconds=3., answer='before'),
                       dict(checkpoint=0, seconds=4., answer='at')],
                   events=[dict(kind='answer', checkpoint=1, answer='after'),
                           dict(kind='revisit', target=0, superseded=[0]),
                           dict(kind='answer', checkpoint=1, answer='before'),
                           dict(kind='answer', checkpoint=0, answer='at')])
    collection = dict(study=dict(protocol='interactive-review', participants=people, episodes=[episode]),
                      reviews=[dict(participant=p, sessions=[copy.deepcopy(session)]) for p in people])
    references = {episode['id']: dict(status='ROOT_STEP', human_verified=True, step_index=0)}
    return collection, references


def test_rank_ties_and_probability_scores():
    metrics = root_metrics([.25] * 4, 0)
    assert metrics['top1'] == .25 and metrics['top3'] == .75
    assert metrics['mrr'] == pytest.approx((1 + 1/2 + 1/3 + 1/4) / 4)
    assert metrics['brier'] == .75
    assert root_metrics([1], 0)['nrps'] is None
    assert math.isinf(root_metrics([0, 1], 0)['nll'])


def test_final_step_is_ranking_only():
    metrics = root_metrics([0, 0, 0, 1], 0, ranking_only=True)
    assert metrics['top1'] == 0 and metrics['top3'] == pytest.approx(2/3)
    assert metrics['nll'] is None and metrics['brier'] is None and metrics['nrps'] is None


def test_feedback_and_actual_final_query():
    path = replay([.1, .8, .1], [1] * 3, [10, 20, 30], 'dp', lambda i: ideal_answer(0, i), 0)
    assert [h['step_index'] for h in path['history']] == [1, 0]
    assert [h['step_number'] for h in path['history']] == [2, 1]
    assert path['seconds'] == 30 and path['outcome'] == 'correct'
    assert replay([.1, .8, .1], [1] * 3, [1] * 3, 'dp', lambda i: 'at', 0)['outcome'] == 'wrong'
    assert replay([1], [1], [3], 'dp', lambda i: 'uncertain', 0)['outcome'] == 'unresolved'


def test_static_ignores_direction_and_orders_probability_per_cost():
    policy = Policy([.7, .2, .1], [10, 1, 1], 'static')
    assert policy.next() == 1
    policy.receive(1, 'before')
    assert policy.next() == 2
    assert not hasattr(policy, 'root')


def test_eight_query_coverage_does_not_truncate_replay():
    path = replay([.1] * 10, [1] * 10, [1] * 10, 'scan', lambda i: ideal_answer(9, i), 9)
    assert path['queries'] == 10
    assert path_metrics(path)['cov8'] == 0


def test_cost_metrics_and_two_step_spearman():
    metrics = cost_metrics([1, 4], [2, 3])
    assert metrics['mae'] == 1 and metrics['medae'] == 1 and metrics['bias'] == 0
    assert metrics['rho'] == pytest.approx(1)
    assert cost_metrics([2, 2], [2, 3])['rho'] is None


def test_cost_errors_weight_trajectories_not_steps():
    rows = [dict(episode_id='short', valid_steps=1, metrics=cost_metrics([1], [11])),
            dict(episode_id='long', valid_steps=10, metrics=cost_metrics([1] * 10, [1] * 10))]
    result = summarize_cost(rows)
    assert result['estimate']['mae'] == 5
    assert result['valid_steps'] == 11
    assert result['estimate']['rho'] is None


def test_macro_is_not_pooled_and_requires_six_people():
    people = [str(i) for i in range(6)]
    rows = [dict(episode_id='x', participant=p, metrics=dict(seconds=0.)) for p in people]
    rows += [dict(episode_id=f'y{i}', participant='0', metrics=dict(seconds=12.)) for i in range(3)]
    assert summarize(rows, ['seconds'], people)['estimate']['seconds'] == 1.5
    incomplete = summarize([r for r in rows if r['participant'] != '5'], ['seconds'], people)
    assert incomplete['estimate']['seconds'] is None
    assert incomplete['missing_participants'] == ['5']


def test_nll_infinity_is_not_dropped_from_denominator():
    rows = [dict(episode_id='x', metrics=root_metrics([0, 1], 0)),
            dict(episode_id='y', metrics=root_metrics([.5, .5], 1))]
    result = summarize(rows, ['nll'])
    assert math.isinf(result['estimate']['nll'])
    assert result['denominators']['nll']['records'] == 2


def test_full_frozen_analysis_shared_sets_and_fold_budgets():
    report = analyze(frozen_input())
    assert report['cost']['fit_fold'] == 'A' and report['cost']['test_fold'] == 'B'
    assert report['cost']['training_median'] == 3
    assert report['cost']['methods']['reviewer']['trajectories'] == 1
    assert report['budgets']['B']['values'] == [.9, 2.25, 4.5]
    assert report['budgets']['A']['values'] == [6., 15., 30.]
    assert all(result['pairs'] == 2 for result in report['unit_queries'].values())
    assert all(result['pairs'] == 12 for result in report['conditions'].values())
    assert list(report['contrasts']) == list(CONTRASTS)
    assert report['contrast_family'] == list(CONTRASTS)
    for contrast in report['contrasts'].values():
        inference = contrast['inference']
        assert inference['point'] == pytest.approx(contrast['estimate']['seconds_delta'])
        assert inference['bootstrap']['participant_clusters'] == 6
        assert inference['bootstrap']['task_clusters'] == 2
        if inference['cliffs_delta'] == 0:
            assert inference['wilcoxon_participants']['p'] is None and inference['holm_p'] is None
    assert report['contrasts']['policy/dp_scan']['inference']['wilcoxon_participants']['p'] == 1 / 32
    for key, value in report['conditions'].items():
        if key.startswith('feedback/'):
            metrics = value['estimate']
            assert sum(metrics[k] for k in ('correct', 'wrong', 'unresolved')) == pytest.approx(1)


def test_wrong_uncertain_slow_responses_stay_eligible():
    data = frozen_input()
    data['episodes'][0]['answers']['p01'] = ['at', 'uncertain', 'before']
    data['episodes'][0]['measured']['p01'][1] = 1000.
    report = analyze(data)
    assert report['conditions']['feedback/dp/recorded']['pairs'] == 12
    assert report['conditions']['feedback/dp/recorded']['estimate']['unresolved'] > 0
    assert report['conditions']['time/dp']['pairs'] == 12


def test_missing_answers_changes_only_shared_feedback_denominator():
    data = frozen_input()
    data['episodes'][0]['answers']['p01'][2] = None
    report = analyze(data)
    assert all(result['pairs'] == 11 for key, result in report['conditions'].items() if key.startswith('feedback/'))
    assert report['conditions']['time/dp']['pairs'] == 12


def test_missing_time_shared_all_replay_conditions():
    data = frozen_input()
    data['episodes'][0]['measured']['p01'][2] = None
    report = analyze(data)
    assert all(result['pairs'] == 11 for result in report['conditions'].values())
    assert report['cost']['fit_records'] == 17
    assert report['budgets']['B']['complete_scan_pairs'] == 5


@pytest.mark.parametrize('leak', ['task', 'prediction', 'duplicate'])
def test_fold_leakage_is_rejected(leak):
    data = frozen_input()
    if leak == 'task':
        data['episodes'][1]['task_id'] = data['episodes'][0]['task_id']
    elif leak == 'duplicate':
        for e in data['episodes']:
            e['duplicate_group_id'] = 'same-content'
    else:
        data['cost_predictions']['episode-B']['p01']['fit_fold'] = 'B'
    with pytest.raises(ValueError, match='fold'):
        analyze(data)


def test_non_exact_reference_is_not_in_main_denominator():
    data = frozen_input()
    data['episodes'][0]['reference'] = dict(status='ROOT_INTERVAL', human_verified=True, candidate_indices=[0, 1])
    report = analyze(data)
    assert report['unit_queries']['dp']['trajectories'] == 1
    assert report['root_probability']['methods']['Direct']['trajectories'] == 1


def test_no_repeat_smoothing_and_existing_prediction_argument():
    data = frozen_input()
    predictions = data.pop('cost_predictions')
    original = copy.deepcopy(data)
    report = analyze(data, predictions)
    assert data == original
    assert report['root_probability']['records']['MTransition'][0]['metrics'] == root_metrics([.1, .8, .1], 0)


def test_root_evaluation_accepts_inference_confidence_without_recalibration():
    data = frozen_input()
    data.pop('probability_methods')
    for e in data['episodes']:
        direct = [.2, .6, .2]
        confidence = confidence_mixture(direct, [[1., 0., 0.]], [0.])['pmf']
        e['prior_result'] = dict(direct=direct, mconfidence=confidence)
    original = copy.deepcopy(data)
    report = analyze(data)
    records = report['root_probability']['records']
    assert records['MConfidence'][0]['metrics'] == pytest.approx(root_metrics([.4, .45, .15], 0))
    assert records['Direct'][0]['metrics'] == pytest.approx(root_metrics([.2, .6, .2], 0))
    assert report['root_probability']['exclusions'] == []
    assert data == original


def test_alternative_model_is_scored_on_the_mtransition_comparison_set():
    data = frozen_input()
    ids = [e['id'] for e in data['episodes']]
    data['probability_variants'] = {'InternVL3-38B': {eid: [.9, .05, .05] for eid in ids},
                                    'partial-model': {ids[0]: [.9, .05, .05]}}
    report = analyze(data)['root_probability']
    assert report['variant_comparison_set'] == ids
    assert list(report['variants']) == ['InternVL3-38B']
    assert report['variants']['InternVL3-38B']['estimate']['top1'] == 1
    assert report['methods']['MTransition']['estimate']['top1'] == 0
    assert report['variant_records']['InternVL3-38B'][0]['metrics'] == pytest.approx(
        root_metrics([.9, .05, .05], 0))
    assert report['variant_exclusions'] == [dict(variant='partial-model',
        reason='incomplete_coverage_of_the_shared_comparison_set', missing_episode_ids=[ids[1]])]


def test_alternative_model_requires_a_final_normalized_pmf():
    data = frozen_input()
    data['probability_variants'] = {'unnormalized': {e['id']: [.9, .05, .5] for e in data['episodes']}}
    with pytest.raises(ValueError, match='final normalized PMFs'):
        analyze(data)


def test_alternative_model_prior_is_replayed_and_holm_adjusted():
    data = frozen_input()
    ids = [e['id'] for e in data['episodes']]
    data['probability_variants'] = {'InternVL3-38B': {eid: [.9, .05, .05] for eid in ids}}
    report = analyze(data)
    assert 'variant/InternVL3-38B' in report['conditions']
    assert 'variant/InternVL3-38B' in report['contrasts']
    assert report['alternative_prior_family'] == ['variant/InternVL3-38B']
    contrast = report['contrasts']['variant/InternVL3-38B']
    assert contrast['inference']['alternative_prior_holm_p'] is not None
    assert contrast['inference']['confirmatory'] is False
    table = paper_table(report)
    assert 'Alternative-model prior, measured time' in table
    assert 'Alternative-prior Holm p' in table
    assert 'Rank-biserial' in table


def controlled_input():
    collection, refs = interactive_input()
    people = collection['study']['participants']
    collection['study']['protocol'] = 'interactive-crossover'
    first = collection['study']['episodes'][0]
    second = {**first, 'id': 'held-out-2', 'task_id': 'held-out-task-2'}
    collection['study']['episodes'] = [first, second]
    refs[second['id']] = dict(refs[first['id']])

    def session(eid, *, correct, inspection_seconds):
        share = inspection_seconds/3
        inspections = [dict(checkpoint=1, seconds=share, answer='after'),
                       dict(checkpoint=1, seconds=share, answer='before'),
                       dict(checkpoint=0, seconds=share, answer='at' if correct else 'before')]
        return dict(episode_id=eid, status='resolved' if correct else 'unresolved',
                    submitted_step_offset=0 if correct else None, queries=3,
                    active_seconds=inspection_seconds+2., history_seconds=2., inspections=inspections,
                    events=[dict(kind='answer', checkpoint=i['checkpoint'], answer=i['answer']) for i in inspections])

    for index, review in enumerate(collection['reviews']):
        dp_first = index < 3
        review['sessions'] = []
        for episode, is_first in ((first, True), (second, False)):
            arm = 'socrates' if is_first == dp_first else 'control'
            review['sessions'].append(dict(session(episode['id'], correct=arm == 'socrates',
                                                   inspection_seconds=9. if arm == 'socrates' else 21.),
                                           arm=arm, half='H_a' if is_first else 'H_b',
                                           policy_name='dp' if arm == 'socrates' else 'probability'))
    return collection, refs


def test_crossover_contrast_pairs_each_reviewer_across_the_two_arms():
    collection, refs = controlled_input()
    report = analyze_interactive(collection, refs)
    arms = report['arms']
    assert arms['protocol'] == 'interactive-crossover'
    assert arms['arms'] == ['socrates', 'control'] and arms['policies'] == ['dp', 'probability']
    assert arms['sessions'] == dict(control=6, socrates=6)
    assert arms['halves'] == dict(control=['H_a', 'H_b'], socrates=['H_a', 'H_b'])
    assert arms['estimates']['socrates']['estimate']['correct'] == 1
    assert arms['estimates']['control']['estimate']['correct'] == 0
    accuracy = arms['contrasts']['correct']
    assert accuracy['minuend'] == 'socrates' and accuracy['subtrahend'] == 'control'
    assert accuracy['point'] == 1
    assert set(accuracy['per_participant']) == set(collection['study']['participants'])
    assert accuracy['wilcoxon_participants']['n'] == 6
    assert accuracy['wilcoxon_participants']['p'] == pytest.approx(1/32)
    assert arms['contrasts']['seconds']['point'] == pytest.approx(-12.)
    interval = arms['contrasts']['seconds']['bootstrap']
    assert interval['participant_clusters'] == 6 and interval['task_clusters'] == 2
    assert 0 < interval['defined_replicates'] <= interval['replicates']
    assert interval['ci_low'] <= -12. <= interval['ci_high']


def test_single_arm_study_reports_no_crossover_contrast():
    collection, refs = interactive_input()
    assert analyze_interactive(collection, refs)['arms'] is None


def test_recorded_direction_errors_are_scored_against_the_root():
    data = frozen_input()
    data['episodes'][0]['answers']['p01'] = ['at', 'after', 'after']
    report = analyze(data)
    def pick(condition):
        return next(r['metrics'] for r in report['paths'][condition]
                    if r['episode_id'] == 'episode-A' and r['participant'] == 'p01')
    assert pick('feedback/dp/ideal')['direction_error_rate'] == 0
    assert pick('feedback/dp/recorded')['direction_error_rate'] == 1


def test_noiseless_cell_reproduces_the_unperturbed_policy():
    report = analyze(frozen_input())
    def index(condition):
        return {(r['episode_id'], r['participant']): r['metrics'] for r in report['paths'][condition]}
    baseline, noiseless = index('time/dp'), index('noise/e0.00_a0.00')
    assert baseline.keys() == noiseless.keys()
    assert all(noiseless[k]['seconds'] == v['seconds'] and noiseless[k]['queries'] == v['queries']
               for k, v in baseline.items())


def test_noise_grid_isolates_direction_errors_from_abstentions():
    conditions = analyze(frozen_input())['conditions']
    assert conditions['noise/e0.20_a0.00']['estimate']['correct'] < conditions['noise/e0.00_a0.00']['estimate']['correct']
    assert conditions['noise/e0.20_a0.00']['estimate']['direction_error_rate'] > 0
    assert conditions['noise/e0.20_a0.00']['estimate']['abstentions'] == 0
    abstaining = conditions['noise/e0.00_a0.20']['estimate']
    assert abstaining['direction_error_rate'] == 0 and abstaining['abstentions'] > 0
    assert abstaining['abstain_rate'] > 0
    assert abstaining['unresolved'] > 0


def test_noisy_feedback_perturbs_only_directional_answers():
    rng = np.random.default_rng(0)
    assert noisy_feedback(lambda i: 'before', error_rate=1., abstain_rate=0., rng=rng)(0) == 'after'
    assert noisy_feedback(lambda i: 'after', error_rate=1., abstain_rate=0., rng=rng)(0) == 'before'
    assert noisy_feedback(lambda i: 'before', error_rate=0., abstain_rate=1., rng=rng)(0) == 'uncertain'
    assert noisy_feedback(lambda i: 'at', error_rate=1., abstain_rate=1., rng=rng)(0) == 'at'
    assert noisy_feedback(lambda i: 'uncertain', error_rate=1., abstain_rate=1., rng=rng)(0) == 'uncertain'


def test_oracle_arm_bounds_prediction_regret():
    data = frozen_input()
    data['episodes'][1]['pmf'] = [1 / 3] * 3
    for person in data['participants']:
        data['cost_predictions']['episode-B'][person]['reviewer'] = [30., 20., 10.]
    report = analyze(data)
    oracle = {(r['episode_id'], r['participant']): r['metrics']['seconds']
              for r in report['paths']['ablation/model/oracle']}
    assert all(r['metrics']['seconds'] >= oracle[r['episode_id'], r['participant']]
               for r in report['paths']['ablation/model/predicted'])
    assert report['contrasts']['regret/model']['estimate']['seconds_delta'] > 0
    assert report['contrasts']['regret/model']['inference']['confirmatory'] is False
    assert report['contrasts']['policy/dp_scan']['inference']['confirmatory'] is True
    assert report['confirmatory_family'] == list(CONTRASTS)[:5]


def test_simple_baselines_are_reviewer_specific_and_a_fold_only():
    data = frozen_input()
    for i, person in enumerate(data['participants']):
        data['episodes'][0]['measured'][person] = [2. + i, 3. + i, 4. + i]
    fits = fit_simple_baselines(data, data['participants'])
    person = data['participants'][3]
    assert fits[person, 'reviewer_mean']['value'] == pytest.approx(6.)
    assert fits[person, 'step_index']['floor'] == 5.
    for name in ('reviewer_mean', 'step_index'):
        assert predict_simple(fits[person, name], data['episodes'][1], 0) > 0


def test_feature_baselines_require_frozen_cost_features():
    data = frozen_input()
    assert analyze(data)['cost']['baselines_without_fit'] == [
        dict(participant=p, baseline=n) for p in data['participants']
        for n in ('density', 'text_length', 'visual_delta', 'ridge')]
    for e in data['episodes']:
        e['steps'] = [dict(cost_features=dict(interface_density=i / 3, action_text_length=10. * i,
                                              visual_delta=i / 3)) for i in range(3)]
    cost = analyze(data)['cost']
    assert cost['baselines_without_fit'] == []
    assert cost['methods']['ridge']['valid_steps'] == cost['methods']['reviewer']['valid_steps']


def test_feature_baseline_beats_the_global_median_when_cost_tracks_density():
    data = frozen_input()
    for e in data['episodes']:
        e['steps'] = [dict(cost_features=dict(interface_density=i / 2)) for i in range(3)]
        for person in data['participants']:
            e['measured'][person] = [4., 8., 12.]
    methods = analyze(data)['cost']['methods']
    assert methods['density']['estimate']['mae'] < methods['global']['estimate']['mae']
    assert methods['ridge']['estimate']['mae'] < methods['global']['estimate']['mae']


def test_heterogeneity_strata_keep_the_paired_design():
    data = frozen_input()
    panel = analyze(data)['heterogeneity']['policy/dp_scan']
    assert set(panel) == {'length_bucket', 'cost_dispersion', 'application', 'cost_dispersion_cuts'}
    assert panel['length_bucket']['short']['pairs'] == 12
    assert panel['cost_dispersion']['low']['pairs'] == 6
    assert panel['cost_dispersion']['middle']['pairs'] == 6
    assert panel['application'] == {}
    for e in data['episodes']:
        e['application_id'] = 'app-' + e['cost_fold']
    panel = analyze(data)['heterogeneity']['policy/dp_scan']
    assert set(panel['application']) == {'app-A', 'app-B'}
    assert panel['application']['app-A']['pairs'] == 6
    assert panel['application']['app-A']['inference']['bootstrap']['task_clusters'] == 1


def test_revisit_recovery_separates_corrective_discards():
    collection, refs = interactive_input()
    recovery = analyze_interactive(collection, refs)['revisit_recovery']
    assert recovery['revisits'] == 6 and recovery['sessions_with_revisit'] == 6
    assert recovery['discarded_wrong_directions'] == 6
    assert recovery['correct_rate_after_discarding_a_wrong_direction'] == 1
    session = collection['reviews'][0]['sessions'][0]
    session['events'][0]['answer'] = session['inspections'][0]['answer'] = 'before'
    recovery = analyze_interactive(collection, refs)['revisit_recovery']
    assert recovery['discarded_wrong_directions'] == 5
    assert recovery['sessions_discarding_a_wrong_direction'] == 5


def test_interactive_revisit_and_discarded_time_are_all_counted():
    collection, refs = interactive_input()
    report = analyze_interactive(collection, refs)
    assert report['scorable_sessions'] == 6
    assert report['interactive']['overall']['estimate']['seconds'] == 11
    assert report['interactive']['overall']['estimate']['queries'] == 3
    assert report['records'][0]['repeated_inspections'] == 1
    assert report['interactive']['long']['estimate']['correct'] is None


def test_interactive_unknown_and_incomplete_sessions_reported():
    collection, refs = interactive_input()
    collection['reviews'][0]['sessions'][0]['technical_interruption'] = True
    collection['reviews'][1]['sessions'][0]['status'] = 'active'
    report = analyze_interactive(collection, refs)
    assert report['scorable_sessions'] == 4 and len(report['excluded']) == 2
    assert report['interactive']['overall']['estimate']['correct'] is None


@pytest.mark.parametrize('fault', ['budget', 'time', 'duplicate'])
def test_interactive_invalid_accounting_rejected(fault):
    collection, refs = interactive_input()
    session = collection['reviews'][0]['sessions'][0]
    if fault == 'budget':
        session['queries'] = 9
    elif fault == 'time':
        session['active_seconds'] += session['history_seconds']
    else:
        collection['reviews'][0]['sessions'].append(copy.deepcopy(session))
    with pytest.raises(ValueError):
        analyze_interactive(collection, refs)


@pytest.mark.parametrize('fault', ['unanswered_submission', 'unresolved_submission', 'no_inspection'])
def test_interactive_submission_must_trace_to_an_inspection(fault):
    collection, refs = interactive_input()
    session = collection['reviews'][0]['sessions'][0]
    if fault == 'unanswered_submission':
        session['inspections'][-1]['answer'] = 'before'
    elif fault == 'unresolved_submission':
        session['status'] = 'unresolved'
    else:
        session.update(queries=0, inspections=[], active_seconds=2.)
    with pytest.raises(ValueError):
        analyze_interactive(collection, refs)


def test_interactive_unknown_status_is_unfinished():
    collection, refs = interactive_input()
    collection['reviews'][0]['sessions'][0]['status'] = 'in_progress'
    report = analyze_interactive(collection, refs)
    assert report['scorable_sessions'] == 5
    assert report['excluded'] == [dict(episode_id='held-out', participant='p01', reason='unfinished_session')]


def test_cli_writes_all_panels_without_changing_sources(tmp_path):
    source = tmp_path / 'input.json'
    source.write_text(json.dumps(frozen_input()), encoding='utf-8')
    collection, refs = interactive_input()
    session_file, ref_file = tmp_path / 'sessions.json', tmp_path / 'references.json'
    session_file.write_text(json.dumps(collection), encoding='utf-8')
    ref_file.write_text(json.dumps(refs), encoding='utf-8')
    before = source.read_bytes()
    output = tmp_path / 'results'
    assert main(['--input', str(source), '--interactive', str(session_file), '--references', str(ref_file), '--output', str(output)]) == 0
    assert source.read_bytes() == before
    report = json.loads((output / 'report.json').read_text(encoding='utf-8'))
    table = (output / 'summary-tables.md').read_text(encoding='utf-8')
    blocks = table.strip().split('\n\n')
    assert [block.splitlines()[0].split('|')[1].strip() for block in blocks[:4]] == ['RQ1', 'RQ2', 'RQ3', 'RQ4']
    assert [len(block.splitlines()) - 2 for block in blocks[:4]] == [13, 15, 8, 18]
    assert blocks[4].splitlines()[0].startswith('| Contrast | Pairs |')
    assert 'Rank-biserial' in blocks[4].splitlines()[0]
    assert len(blocks[4].splitlines()) - 2 == len(CONTRASTS)
    spread = blocks[5:]
    assert len(spread) == 18
    assert all('p01' in block.splitlines()[0] and 'p06' in block.splitlines()[0] for block in spread)
    assert all(line.startswith('|') and line.endswith('|') for line in table.splitlines() if line)
    assert 'warnings' not in report
    assert report['interactive']['overall']['pairs'] == 6
    assert report['interactive_time']['overall']['estimate']['history_seconds'] == 2
    assert report['scheduler_overhead']['time/dp']['all']['mean_seconds'] > 0


def test_cli_writes_the_crossover_arm_table(tmp_path):
    collection, refs = controlled_input()
    session_file, ref_file = tmp_path/'sessions.json', tmp_path/'references.json'
    session_file.write_text(json.dumps(collection), encoding='utf-8')
    ref_file.write_text(json.dumps(refs), encoding='utf-8')
    output = tmp_path/'results'
    assert main(['--interactive', str(session_file), '--references', str(ref_file), '--output', str(output)]) == 0
    report = json.loads((output/'report.json').read_text(encoding='utf-8'))
    assert report['arms']['contrasts']['seconds']['point'] == -12.
    blocks = (output/'summary-tables.md').read_text(encoding='utf-8').strip().split('\n\n')
    arms = next(block for block in blocks if block.startswith('| Metric | Arms |'))
    assert len(arms.splitlines()) - 2 == 6
    assert 'socrates - control' in arms
    assert 'Rank-biserial' in arms.splitlines()[0]


def test_cli_refuses_input_overwrite(tmp_path):
    source = tmp_path / 'report.json'
    source.write_text(json.dumps(frozen_input()), encoding='utf-8')
    with pytest.raises(SystemExit) as error:
        main(['--input', str(source), '--output', str(tmp_path)])
    assert error.value.code == 2


def test_tables_mark_undefined_metrics():
    table = paper_table(analyze(frozen_input()))
    assert 'n/a' in table and 'Valid denominators' not in table
    blocks = table.strip().split('\n\n')
    assert [block.splitlines()[0].split('|')[1].strip() for block in blocks[:4]] == ['RQ1', 'RQ2', 'RQ3', 'RQ4']
    assert len(blocks) == 19


def test_heterogeneity_uses_4000_bootstrap_replicates():
    report = analyze(frozen_input())
    length_strata = report['heterogeneity']['cost/model']['length_bucket']
    assert length_strata
    assert all(group['inference']['bootstrap']['replicates'] == 4000 for group in length_strata.values())
