"""Inference for the crossed participant x task review design.

Each reviewer inspects every trajectory, so a participant-trajectory pair is
correlated with other pairs sharing its reviewer and with pairs sharing its
task. Intervals and tests below resample or aggregate on those two axes rather
than treating pairs as independent observations.
"""

from __future__ import annotations

import numpy as np

from .metrics import ranks


def cliffs_delta(differences):
    d = np.asarray(differences, dtype=float)
    if not len(d):
        return None
    return float((np.sum(d > 0) - np.sum(d < 0)) / len(d))


def cliffs_delta_two_sample(first, second):
    a, b = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if not len(a) or not len(b):
        return None
    d = a[:, None] - b[None, :]
    return float((np.sum(d > 0) - np.sum(d < 0)) / d.size)


def wilcoxon_signed_rank(differences, *, tol=1e-12):
    """Exact conditional permutation test on the supplied differences.

    Zero differences (within floating-point tolerance) carry no directional
    information and are dropped; tied magnitudes share midranks. The null
    distribution is enumerated over sign assignments by subset-sum dynamic
    programming, so the p-value needs no normal approximation and no continuity
    correction at small cluster counts.
    """
    d = np.asarray([float(x) for x in differences if abs(float(x)) > tol], dtype=float)
    n = len(d)
    if n == 0:
        return dict(n=0, positive=None, negative=None, p=None, rank_biserial=None, min_p=None)
    scaled = np.rint(ranks(np.abs(d), tol=tol) * 2).astype(np.int64)
    total = int(scaled.sum())
    counts = np.zeros(total + 1)
    counts[0] = 1.
    for rank in scaled:
        counts[rank:] += counts[:-rank].copy()
    observed = int(scaled[d > 0].sum())
    center = total / 2
    extreme = np.abs(np.arange(total + 1) - center) >= abs(observed - center) - 1e-9
    return dict(n=n, positive=int((d > 0).sum()), negative=int((d < 0).sum()),
                p=float(counts[extreme].sum() / counts.sum()),
                rank_biserial=float((2 * observed - total) / total),
                min_p=float(2 / 2 ** n))


def holm(pvalues):
    ordered = sorted(((k, p) for k, p in pvalues.items() if p is not None), key=lambda item: item[1])
    adjusted, running = {}, 0.
    for i, (key, p) in enumerate(ordered):
        running = max(running, min(1., (len(ordered) - i) * p))
        adjusted[key] = running
    return {key: adjusted.get(key) for key in pvalues}


def crossed_bootstrap(rows, *, replicates=4000, seed=17, levels=(0.025, 0.975)):
    """Percentile interval for the equal-weight participant mean.

    Reviewer clusters and task clusters are drawn independently with
    replacement and combined as product weights, the two-way cluster bootstrap
    for a crossed design. The resampled statistic reproduces the reported
    estimator: within a reviewer, pairs are averaged; reviewers then contribute
    equally. Task identity, not trajectory identity, defines the cluster, so
    duplicate recordings of one task stay inside a single draw.
    """
    people = sorted({r['participant'] for r in rows})
    tasks = sorted({r['task'] for r in rows})
    if not people or not tasks:
        return None
    total, count = cluster_sums(rows, people, tasks)
    rng = np.random.default_rng(seed)
    estimates = np.empty(replicates)
    for b in range(replicates):
        w = np.bincount(rng.integers(0, len(people), len(people)), minlength=len(people)).astype(float)
        v = np.bincount(rng.integers(0, len(tasks), len(tasks)), minlength=len(tasks)).astype(float)
        numerator, denominator = total @ v, count @ v
        defined = denominator > 0
        estimates[b] = np.average(numerator[defined] / denominator[defined], weights=w[defined])
    low, high = np.percentile(estimates, [100 * x for x in levels])
    return dict(estimator='equal-weight participant mean of within-participant pair means',
                resampling='participant and task clusters drawn independently with replacement',
                replicates=replicates, seed=seed, levels=list(levels),
                participant_clusters=len(people), task_clusters=len(tasks), pairs=len(rows),
                ci_low=float(low), ci_high=float(high), bootstrap_se=float(estimates.std(ddof=1)))


def cluster_sums(rows, people, tasks):
    pi, ti = {p: i for i, p in enumerate(people)}, {t: i for i, t in enumerate(tasks)}
    total = np.zeros((len(people), len(tasks)))
    count = np.zeros_like(total)
    for r in rows:
        i, j = pi[r['participant']], ti[r['task']]
        total[i, j] += r['value']
        count[i, j] += 1
    return total, count


def ordered_arms(rows):
    """Order two crossover arms with 'socrates' as the minuend when present."""
    arms = sorted({r['arm'] for r in rows})
    if len(arms) == 2 and 'socrates' in arms:
        other = next(a for a in arms if a != 'socrates')
        return ['socrates', other]
    return arms


def crossover_bootstrap(rows, *, replicates=4000, seed=17, levels=(0.025, 0.975)):
    """Interval for a within-reviewer contrast between two disjoint item halves.

    Each reviewer meets one policy on one half and the other policy on the other
    half, so the pairing is the reviewer and the contrast is a difference of two
    within-reviewer means (SOCRATES minus control when present). Reviewer
    clusters and task clusters are drawn independently; a drawn reviewer
    contributes only when the drawn tasks reach both of that reviewer's arms.
    """
    people = sorted({r['participant'] for r in rows})
    tasks = sorted({r['task'] for r in rows})
    arms = ordered_arms(rows)
    if not people or not tasks or len(arms) != 2:
        return None
    sums = {arm: cluster_sums([r for r in rows if r['arm'] == arm], people, tasks) for arm in arms}
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(replicates):
        w = np.bincount(rng.integers(0, len(people), len(people)), minlength=len(people)).astype(float)
        v = np.bincount(rng.integers(0, len(tasks), len(tasks)), minlength=len(tasks)).astype(float)
        (na, da), (nb, db) = [(total @ v, count @ v) for total, count in (sums[arm] for arm in arms)]
        # A task draw that misses one half leaves no reviewer holding both arms, so
        # the contrast is undefined for that replicate and it carries no information.
        defined = (da > 0) & (db > 0) & (w > 0)
        if defined.any():
            estimates.append(float(np.average(na[defined] / da[defined] - nb[defined] / db[defined], weights=w[defined])))
    if not estimates:
        return None
    low, high = np.percentile(estimates, [100 * x for x in levels])
    return dict(estimator='equal-weight participant mean of (first-arm mean - second-arm mean)',
                resampling='participant and task clusters drawn independently with replacement',
                arms=arms, replicates=replicates, defined_replicates=len(estimates), seed=seed, levels=list(levels),
                participant_clusters=len(people), task_clusters=len(tasks), sessions=len(rows),
                ci_low=float(low), ci_high=float(high), bootstrap_se=float(np.std(estimates, ddof=1)))


def crossover_inference(rows, *, replicates=4000, seed=17):
    """Point estimate and exact test for one crossover contrast.

    Rows carry an arm label; 'socrates' is placed first as the minuend when
    present, so the reported contrast is SOCRATES minus control. The
    confirmatory test runs on the reviewer differences, so its sample size is the
    number of reviewers who met both arms.
    """
    arms = ordered_arms(rows)
    if len(arms) != 2:
        return dict(arms=arms, point=None, per_participant={}, cliffs_delta=None,
                    wilcoxon_participants=wilcoxon_signed_rank([]), bootstrap=None)
    first, second = arms
    means = {}
    for r in rows:
        means.setdefault(r['participant'], {}).setdefault(r['arm'], []).append(r['value'])
    differences = {p: float(np.mean(v[first]) - np.mean(v[second]))
                   for p, v in sorted(means.items()) if first in v and second in v}
    return dict(arms=arms, minuend=first, subtrahend=second,
                point=float(np.mean(list(differences.values()))) if differences else None,
                per_participant=differences,
                cliffs_delta=cliffs_delta_two_sample([r['value'] for r in rows if r['arm'] == first],
                                                     [r['value'] for r in rows if r['arm'] == second]),
                wilcoxon_participants=wilcoxon_signed_rank(list(differences.values())),
                bootstrap=crossover_bootstrap(rows, replicates=replicates, seed=seed))


def paired_inference(rows, *, replicates=4000, seed=17):
    """Point estimate, effect sizes, and interval for one confirmatory contrast.

    The confirmatory test runs on reviewer means, so its sample size is the
    number of reviewer clusters. Cliff's delta is reported at pair level as a
    descriptive effect size and is not a cluster-level test.
    """
    if not rows:
        return dict(point=None, cliffs_delta=None, wilcoxon_participants=wilcoxon_signed_rank([]), bootstrap=None)
    grouped = {}
    for r in rows:
        grouped.setdefault(r['participant'], []).append(r['value'])
    means = [float(np.mean(grouped[p])) for p in sorted(grouped)]
    return dict(point=float(np.mean(means)),
                cliffs_delta=cliffs_delta([r['value'] for r in rows]),
                wilcoxon_participants=wilcoxon_signed_rank(means),
                bootstrap=crossed_bootstrap(rows, replicates=replicates, seed=seed))
