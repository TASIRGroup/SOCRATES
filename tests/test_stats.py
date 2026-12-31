"""Crossed-design inference: exact Wilcoxon on reviewer clusters, monotone Holm adjustment, signed Cliff's delta, the two-way bootstrap interval, and the paired crossover contrast."""

import numpy as np
import pytest

from socrates.analysis.stats import (cliffs_delta, cliffs_delta_two_sample, crossed_bootstrap,
                                     crossover_bootstrap, crossover_inference, holm, paired_inference,
                                     wilcoxon_signed_rank)


def test_wilcoxon_exact_small_sample_and_ties():
    assert wilcoxon_signed_rank([1, 2, 3, 4, 5, 6])['p'] == pytest.approx(2 / 64)
    assert wilcoxon_signed_rank([-1, -2, -3, -4, -5, -6])['rank_biserial'] == -1
    assert wilcoxon_signed_rank([1, -1, 2, -2, 3, -3])['p'] == 1
    assert wilcoxon_signed_rank([0, 0, 0]) == dict(n=0, positive=None, negative=None, p=None,
                                                  rank_biserial=None, min_p=None)
    assert wilcoxon_signed_rank([1, 2, 3, 4, 5, 6])['min_p'] == pytest.approx(2 / 64)
    tied = wilcoxon_signed_rank([5, 5, 5, 5])
    assert tied['n'] == 4 and tied['p'] == pytest.approx(2 / 16)
    assert wilcoxon_signed_rank([1, 2, 2, 3, 3, 3, -1])['p'] == pytest.approx(0.046875)
    # Floating-point subtraction ties (e.g., 0.84 - 0.80 vs 0.72 - 0.76) must share midranks.
    diffs = [0.84 - 0.80, 0.72 - 0.76, 0.88 - 0.80, 0.88 - 0.76, 0.92 - 0.76, 0.92 - 0.72]
    res = wilcoxon_signed_rank(diffs)
    assert res['rank_biserial'] == pytest.approx(18 / 21)
    assert res['p'] == pytest.approx(6 / 64)


def test_wilcoxon_uses_reviewer_clusters_not_pairs():
    people = [f'p{i:02}' for i in range(1, 7)]
    tasks = [f't{i:02}' for i in range(1, 51)]
    rows = [dict(participant=p, task=t, value=1.0 + 0.01 * i) for i, (p, t) in enumerate(
        (p, t) for p in people for t in tasks)]
    inference = paired_inference(rows, replicates=200)
    assert inference['wilcoxon_participants']['n'] == 6
    assert inference['wilcoxon_participants']['p'] == pytest.approx(2 / 64)
    assert inference['bootstrap']['pairs'] == 300


def test_holm_step_down_is_monotone_and_bounded():
    adjusted = holm({'a': .01, 'b': .04, 'c': .03, 'd': .002, 'e': None})
    assert adjusted == {'a': .03, 'b': .06, 'c': .06, 'd': .008, 'e': None}
    assert holm({'a': .5, 'b': .6}) == {'a': 1., 'b': 1.}
    assert holm({}) == {}


def test_cliffs_delta_is_signed_and_bounded():
    assert cliffs_delta([1, 2, 3]) == 1
    assert cliffs_delta([-1, -2, -3]) == -1
    assert cliffs_delta([1, -1, 0]) == 0
    assert cliffs_delta([]) is None


def crossed_rows(participant_effect, seed=5, people=6, tasks=50):
    rng = np.random.default_rng(seed)
    return [dict(participant=f'p{i:02}', task=f't{j:02}',
                 value=float(participant_effect * i + rng.normal(0, 1)))
            for i in range(people) for j in range(tasks)]


def naive_bootstrap(rows, replicates=4000, seed=17):
    values = np.asarray([r['value'] for r in rows])
    rng = np.random.default_rng(seed)
    draws = values[rng.integers(0, len(values), (replicates, len(values)))]
    return np.percentile(draws.mean(axis=1), [2.5, 97.5])


def test_crossed_interval_widens_for_between_reviewer_variance():
    rows = crossed_rows(participant_effect=2.0)
    crossed = crossed_bootstrap(rows, replicates=4000)
    low, high = naive_bootstrap(rows)
    assert crossed['ci_high'] - crossed['ci_low'] > high - low
    assert crossed['participant_clusters'] == 6 and crossed['task_clusters'] == 50
    assert crossed['ci_low'] < crossed['ci_high']


def test_crossed_estimator_matches_reported_participant_mean():
    rows = crossed_rows(participant_effect=0.3)
    inference = paired_inference(rows, replicates=1000)
    means = [np.mean([r['value'] for r in rows if r['participant'] == p])
             for p in sorted({r['participant'] for r in rows})]
    assert inference['point'] == pytest.approx(float(np.mean(means)))
    assert inference['bootstrap']['ci_low'] <= inference['point'] <= inference['bootstrap']['ci_high']


def test_duplicate_recordings_share_one_task_cluster():
    rows = [dict(participant=f'p{i:02}', task='t01', value=float(i)) for i in range(6) for _ in range(3)]
    interval = crossed_bootstrap(rows, replicates=500)
    assert interval['pairs'] == 18 and interval['task_clusters'] == 1
    assert interval['ci_low'] < 2.5 < interval['ci_high']
    single = crossed_bootstrap([dict(participant=f'p{i:02}', task='t01', value=float(i)) for i in range(6)],
                               replicates=500)
    assert (interval['ci_low'], interval['ci_high']) == (single['ci_low'], single['ci_high'])


def test_bootstrap_is_reproducible_under_a_fixed_seed():
    rows = crossed_rows(participant_effect=0.5)
    first = crossed_bootstrap(rows, replicates=500, seed=17)
    second = crossed_bootstrap(rows, replicates=500, seed=17)
    assert first == second
    assert crossed_bootstrap([], replicates=10) is None
    assert paired_inference([])['point'] is None

def crossover_rows(effect=2.0, people=6, tasks=20):
    rows = []
    for i in range(people):
        person = f'p{i:02}'
        dp_first = i < people//2
        for j in range(tasks):
            first_half = j < tasks//2
            arm = 'socrates' if first_half == dp_first else 'control'
            rows.append(dict(participant=person, task=f't{j:02}', arm=arm,
                             value=10. + (0. if arm == 'socrates' else effect)))
    return rows


def test_crossover_pairs_reviewers_not_sessions():
    rows = crossover_rows()
    inference = crossover_inference(rows, replicates=500)
    assert inference['arms'] == ['socrates', 'control']
    assert inference['minuend'] == 'socrates' and inference['subtrahend'] == 'control'
    assert inference['point'] == pytest.approx(-2.0)
    assert inference['per_participant'] == {f'p{i:02}': pytest.approx(-2.0) for i in range(6)}
    assert inference['wilcoxon_participants']['n'] == 6
    assert inference['wilcoxon_participants']['p'] == pytest.approx(2 / 64)
    assert inference['bootstrap']['sessions'] == 120
    assert inference['bootstrap']['ci_low'] <= -2.0 <= inference['bootstrap']['ci_high']


def test_crossover_effect_size_compares_the_two_arm_samples():
    rows = crossover_rows(effect=2.0)
    inference = crossover_inference(rows, replicates=200)
    assert inference['cliffs_delta'] == -1
    assert cliffs_delta_two_sample([1, 2, 3], [1, 2, 3]) == 0
    assert cliffs_delta_two_sample([2, 3], [1]) == 1
    assert cliffs_delta_two_sample([], [1]) is None


def test_crossover_needs_both_arms_and_reports_undefined_draws():
    single = [dict(participant='p01', task='t01', arm='socrates', value=1.)]
    inference = crossover_inference(single, replicates=50)
    assert inference['point'] is None and inference['bootstrap'] is None
    assert inference['wilcoxon_participants']['p'] is None
    two_tasks = [dict(participant=f'p{i:02}', task=f't{j}', arm='socrates' if j == 0 else 'control', value=float(j))
                 for i in range(6) for j in range(2)]
    interval = crossover_bootstrap(two_tasks, replicates=400, seed=17)
    assert 0 < interval['defined_replicates'] < interval['replicates']
    assert interval == crossover_bootstrap(two_tasks, replicates=400, seed=17)
