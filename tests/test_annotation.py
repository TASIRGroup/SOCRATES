"""Reference-label contracts and screening: category accounting, adjudication, the verified-root denominator, chance-corrected agreement before adjudication, and the reviewer background panel."""

import json

import pytest

from socrates.analysis.annotation import (
    annotation_agreement, cohen_kappa, label_signature, resolved_label, screening_ledger, verified_references,
)
from socrates.analysis.evaluation import background_panel, exact_root, main
from socrates.analysis.metrics import summarize
from socrates.core.annotation import Annotation, Judgment, ParticipantBackground
from test_evaluation import interactive_input


def judgment(annotator, label='ROOT_STEP', step=0, candidates=None):
    value = dict(annotator_id=annotator, label_type=label)
    if label == 'ROOT_STEP':
        value['step_index'] = step
    elif label == 'ROOT_INTERVAL':
        value['candidate_indices'] = [0, 1] if candidates is None else candidates
    return value


def annotation(eid, first, second, *, adjudicated=None, verified=True):
    value = dict(episode_id=eid, task_id='task-' + eid, initial_judgments=[first, second])
    if adjudicated is not None:
        value['adjudicated'] = adjudicated
    if verified:
        value['verification'] = dict(method='counterfactual replay', evidence='runs/' + eid)
    return value


def pool():
    return [annotation('e1', judgment('a', step=2), judgment('b', step=2)),
            annotation('e2', judgment('a', step=1), judgment('b', step=1), verified=False),
            annotation('e3', judgment('a', 'ROOT_INTERVAL'), judgment('b', 'ROOT_INTERVAL')),
            annotation('e4', judgment('a', 'NO_ROOT'), judgment('b', 'NO_ROOT')),
            annotation('e5', judgment('a', 'INVALID_ENVIRONMENT'), judgment('b', 'INVALID_ENVIRONMENT')),
            annotation('e6', judgment('a', 'UNDECIDABLE'), judgment('b', 'UNDECIDABLE')),
            annotation('e7', judgment('a', step=0), judgment('b', step=3))]


@pytest.mark.parametrize('fault', ['step_missing', 'step_and_interval', 'interval_single', 'interval_unordered',
    'interval_duplicate', 'interval_negative', 'no_root_step', 'undecidable_interval', 'unknown_label', 'extra_field'])
def test_label_contract_binds_the_location_to_the_category(fault):
    value = judgment('a')
    if fault == 'step_missing': value.pop('step_index')
    elif fault == 'step_and_interval': value['candidate_indices'] = [0, 1]
    elif fault == 'interval_single': value = judgment('a', 'ROOT_INTERVAL', candidates=[0])
    elif fault == 'interval_unordered': value = judgment('a', 'ROOT_INTERVAL', candidates=[2, 1])
    elif fault == 'interval_duplicate': value = judgment('a', 'ROOT_INTERVAL', candidates=[1, 1])
    elif fault == 'interval_negative': value = judgment('a', 'ROOT_INTERVAL', candidates=[-1, 0])
    elif fault == 'no_root_step': value = judgment('a', 'NO_ROOT'); value['step_index'] = 0
    elif fault == 'undecidable_interval': value = judgment('a', 'UNDECIDABLE'); value['candidate_indices'] = [0, 1]
    elif fault == 'unknown_label': value['label_type'] = 'MAYBE'
    elif fault == 'extra_field': value['note'] = 'free text'
    with pytest.raises(ValueError):
        Judgment.model_validate(value)


def test_non_localizing_categories_carry_no_root_and_two_readings_are_distinct():
    for label in ('NO_ROOT', 'INVALID_ENVIRONMENT', 'UNDECIDABLE'):
        assert Judgment.model_validate(judgment('a', label)).step_index is None
    assert Judgment.model_validate(judgment('a', 'ROOT_INTERVAL', candidates=[0, 2])).candidate_indices == [0, 2]
    with pytest.raises(ValueError, match='at most two distinct annotators'):
        Annotation.model_validate(annotation('e1', judgment('a'), judgment('a')))
    with pytest.raises(ValueError, match='at most two distinct annotators'):
        Annotation.model_validate(dict(episode_id='e1', task_id='t1',
                                       initial_judgments=[judgment(x) for x in ('a', 'b', 'c')]))
    with pytest.raises(ValueError):
        ParticipantBackground.model_validate(dict(participant='p01', occupation='student', software_years=3.,
                                                  gui_agent_years=1., debugging_frequency='hourly'))


def test_screening_counts_every_category_and_separates_verified_roots():
    ledger = screening_ledger(pool())
    assert ledger['screened'] == 7
    assert ledger['counts'] == dict(ROOT_STEP=2, ROOT_INTERVAL=1, NO_ROOT=1, INVALID_ENVIRONMENT=1, UNDECIDABLE=1)
    assert ledger['exact_roots'] == 1 and ledger['exact_root_ids'] == ['e1']
    assert ledger['exact_root_fraction'] == pytest.approx(1 / 7)
    assert ledger['unverified']['episode_ids'] == ['e2']
    assert ledger['unresolved']['episode_ids'] == ['e7']
    assert ledger['excluded']['ROOT_INTERVAL']['reason'] == 'several actions are jointly consequential'
    assert ledger['excluded']['NO_ROOT']['reason'] == 'visible evidence in the failed trajectory does not support a single root'
    assert ledger['construct']['scoring_rule'].startswith('only a causally verified ROOT_STEP')
    assert screening_ledger([])['exact_root_fraction'] is None


def test_adjudication_resolves_a_conflict_into_the_screened_category():
    records = pool()
    assert resolved_label(records[-1]) is None
    records[-1]['adjudicated'] = judgment('chair', step=0)
    ledger = screening_ledger(records)
    assert ledger['unresolved']['count'] == 0 and ledger['exact_roots'] == 2
    assert label_signature(records[-1]['adjudicated']) == ('ROOT_STEP', 0, ())
    single = dict(episode_id='e8', task_id='t8', initial_judgments=[judgment('a')])
    assert resolved_label(single) is None
    assert screening_ledger([single])['unresolved']['episode_ids'] == ['e8']


def test_verified_references_feed_the_exact_root_denominator():
    references = verified_references(pool())
    assert set(references) == {'e1', 'e2', 'e3', 'e4', 'e5', 'e6'}
    assert exact_root(dict(reference=references['e1'])) == 2
    assert exact_root(dict(reference=references['e2'])) is None
    assert exact_root(dict(reference=references['e3'])) is None
    assert references['e1']['verification']['method'] == 'counterfactual replay'


def test_kappa_matches_the_chance_corrected_two_rater_formula():
    first = ['yes'] * 4 + ['no'] * 4 + ['yes', 'no']
    second = ['yes'] * 4 + ['no'] * 4 + ['no', 'yes']
    result = cohen_kappa(first, second)
    assert result['n'] == 10 and result['categories'] == ['no', 'yes']
    assert result['observed'] == pytest.approx(.8)
    assert result['expected'] == pytest.approx(.5)
    assert result['kappa'] == pytest.approx(.6)
    assert cohen_kappa(['a', 'a', 'b'], ['a', 'a', 'a'])['kappa'] == pytest.approx(0.)
    assert cohen_kappa(['a'] * 5, ['a'] * 5)['kappa'] is None
    assert cohen_kappa([], []) == dict(n=0, categories=[], observed=None, expected=None, kappa=None)
    with pytest.raises(ValueError, match='same items rated twice'):
        cohen_kappa(['a'], [])


def test_agreement_is_measured_before_adjudication():
    records = [annotation(f'e{i}', judgment('a', step=0), judgment('b', step=0)) for i in range(8)]
    records += [annotation('e8', judgment('a', step=0), judgment('b', step=3),
                           adjudicated=judgment('chair', step=0)),
                annotation('e9', judgment('a', 'NO_ROOT'), judgment('b', 'NO_ROOT'),
                           adjudicated=judgment('chair', step=1))]
    agreement = annotation_agreement(records)
    assert agreement['stage'] == 'before adjudication'
    assert agreement['raters'] == ['a', 'b'] and agreement['paired_episodes'] == 10
    assert agreement['adjudicated_episodes'] == 2 and agreement['conflicts'] == ['e8']
    assert agreement['category']['categories'] == ['NO_ROOT', 'ROOT_STEP']
    assert agreement['category']['kappa'] == pytest.approx(1.)
    assert agreement['exact_label']['observed'] == pytest.approx(.9)
    assert agreement['exact_label']['kappa'] == pytest.approx(.17 / .27)
    assert agreement['joint_root_step'] == 9
    assert agreement['precise_step_agreement'] == pytest.approx(8 / 9)
    assert agreement['median_step_distance'] == 0.


def test_agreement_without_paired_readings_reports_no_coefficient():
    agreement = annotation_agreement([dict(episode_id='e1', task_id='t1', initial_judgments=[judgment('a')])])
    assert agreement['paired_episodes'] == 0 and agreement['unpaired_episodes'] == 1
    assert agreement['category']['kappa'] is None and agreement['precise_step_agreement'] is None
    assert agreement['median_step_distance'] is None and agreement['raters'] == []


def backgrounds(people):
    return [dict(participant=p, occupation='graduate student', software_years=2. + i,
                 gui_agent_years=float(i % 3), debugging_frequency='weekly') for i, p in enumerate(people)]


def test_background_panel_joins_each_reviewer_to_their_own_estimate():
    people = [f'p{i:02}' for i in range(1, 7)]
    rows = [dict(episode_id='e1', task_id='t1', participant=p,
                 metrics=dict(correct=float(i % 2), seconds=10. + i, queries=3.)) for i, p in enumerate(people)]
    report = dict(participants=people, interactive=dict(overall=summarize(rows, ['correct', 'seconds', 'queries'], people)))
    panel = background_panel(backgrounds(people), report)
    assert panel['experience'] == 'gui_agent_years'
    assert panel['participants'][0]['outcomes']['interactive']['seconds'] == 10.
    assert panel['participants'][5]['outcomes']['interactive']['correct'] == 1.
    assert panel['associations']['interactive/correct']['reviewers'] == 6
    assert panel['associations']['interactive/correct']['rho'] is not None
    assert panel['associations']['replay_dp/seconds'] == dict(reviewers=0, rho=None)
    with pytest.raises(ValueError, match='exactly the study roster'):
        background_panel(backgrounds(people)[:-1], report)


def test_cli_writes_the_screening_agreement_and_background_panels(tmp_path):
    collection, _ = interactive_input()
    people = collection['study']['participants']
    records = [annotation('held-out', judgment('a', step=0), judgment('b', step=0)),
               annotation('ambiguous', judgment('a', 'ROOT_INTERVAL'), judgment('b', 'ROOT_INTERVAL')),
               annotation('conflict', judgment('a', step=0), judgment('b', step=2),
                          adjudicated=judgment('chair', step=0))]
    sessions, labels = tmp_path / 'sessions.json', tmp_path / 'annotations.json'
    people_file, output = tmp_path / 'backgrounds.json', tmp_path / 'results'
    sessions.write_text(json.dumps(collection), encoding='utf-8')
    labels.write_text(json.dumps(records), encoding='utf-8')
    people_file.write_text(json.dumps(backgrounds(people)), encoding='utf-8')
    assert main(['--interactive', str(sessions), '--annotations', str(labels),
                 '--backgrounds', str(people_file), '--output', str(output)]) == 0
    report = json.loads((output / 'report.json').read_text(encoding='utf-8'))
    assert report['scorable_sessions'] == 6
    assert report['annotation_screening']['exact_roots'] == 2
    assert report['annotation_screening']['excluded']['ROOT_INTERVAL']['count'] == 1
    assert report['annotation_agreement']['conflicts'] == ['conflict']
    assert report['participant_backgrounds']['associations']['interactive/correct']['reviewers'] == 6
    assert str(labels.resolve()) in report['input_sha256']
    table = (output / 'summary-tables.md').read_text(encoding='utf-8')
    assert 'Pool screening' in table and 'before adjudication' in table and 'GUI-agent years' in table
    with pytest.raises(SystemExit):
        main(['--interactive', str(sessions), '--output', str(output)])