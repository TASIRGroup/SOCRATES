"""Localization and cost scores, and the offline replay of a selection policy.

Rank scores treat tied probabilities as sharing the ranks they span; cost scores
are computed in seconds and aggregated within participant and then within
trajectory. The replay drives a policy with a feedback function under a query
budget, which is how the ideal-feedback, noisy-feedback and static conditions are
compared on one recorded execution."""

import math
import time

import numpy as np

from ..core.numbers import positive
from ..modules.probability.distribution import normalize
from ..modules.scheduler import _interval_dp

POLICIES = ('scan', 'midpoint', 'probability', 'dp')


def root_metrics(probabilities, root, *, ranking_only=False):
    p = np.asarray(normalize(probabilities))
    if not 0 <= root < len(p):
        raise ValueError('Root index outside vector')
    higher, tied = int((p > p[root]).sum()), int((p == p[root]).sum())

    def hit(k):
        return max(0, min(tied, min(k, len(p)) - higher)) / tied

    y = np.zeros(len(p))
    y[root] = 1
    return dict(top1=hit(1), top3=hit(3),
                mrr=float(np.mean([1 / (higher + j) for j in range(1, tied + 1)])),
                nll=None if ranking_only else -math.log(p[root]) if p[root] else math.inf,
                nll_infinite=not ranking_only and bool(p[root] == 0),
                brier=None if ranking_only else float(((p - y) ** 2).sum()),
                nrps=None if ranking_only or len(p) == 1 else float(np.mean(
                    (np.cumsum(p)[:-1] - np.cumsum(y)[:-1]) ** 2)))


def ranks(values, *, tol=1e-12):
    """Assign 1-based midranks, clustering values within floating-point tolerance."""
    x = np.asarray(values, dtype=float)
    if not len(x):
        return np.empty(0, dtype=float)
    order = np.argsort(x, kind='mergesort')
    sorted_x = x[order]
    result = np.empty(len(x), dtype=float)
    start = 0
    while start < len(sorted_x):
        end = start + 1
        while end < len(sorted_x) and abs(sorted_x[end] - sorted_x[start]) <= tol:
            end += 1
        result[order[start:end]] = (start + end + 1) / 2
        start = end
    return result


def cost_metrics(predicted, measured):
    p, y = np.asarray(predicted, dtype=float), np.asarray(measured, dtype=float)
    if p.shape != y.shape or not positive(p) or not positive(y):
        raise ValueError('Cost scoring requires matching positive finite vectors')
    e = p - y
    rho = None
    if len(p) > 1 and np.ptp(p) > 0 and np.ptp(y) > 0:
        rho = float(np.corrcoef(ranks(p), ranks(y))[0, 1])
    return dict(mae=float(np.abs(e).mean()), medae=float(np.median(np.abs(e))),
                rmse=float(np.sqrt(np.mean(e * e))), bias=float(e.mean()), rho=rho)


def average(metrics, keys=None):
    keys = keys or sorted({k for row in metrics for k in row})
    return {k: float(np.mean(values)) if (values := [r[k] for r in metrics
            if r.get(k) is not None]) else None for k in keys}


def summarize(rows, keys, participants=None):
    groups = [[r for r in rows if r['participant'] == p] for p in participants] if participants else [rows]
    estimates, denominators = {}, {}
    for k in keys:
        valid = [[r['metrics'][k] for r in g if r['metrics'].get(k) is not None] for g in groups]
        estimates[k] = float(np.mean([np.mean(g) for g in valid])) if all(valid) else None
        denominators[k] = dict(records=sum(map(len, valid)),
                               participant_counts={p: len(g) for p, g in zip(participants or [], valid)})
    return dict(estimate=estimates, pairs=len(rows), trajectories=len({r['episode_id'] for r in rows}),
                per_participant={p: dict(pairs=len(g), estimate=average([r['metrics'] for r in g], keys))
                                 for p, g in zip(participants or [], groups)},
                denominators=denominators,
                missing_participants=[p for p, g in zip(participants or [], groups) if not g])


def summarize_cost(rows):
    keys = ['mae', 'medae', 'rmse', 'bias']
    ids = sorted({r['episode_id'] for r in rows})
    grouped = [dict(episode_id=i, metrics=average(
        [r['metrics'] for r in rows if r['episode_id'] == i], keys)) for i in ids]
    result = summarize(grouped, keys)
    rho = [r['metrics']['rho'] for r in rows if r['metrics']['rho'] is not None]
    result['estimate']['rho'] = float(np.mean(rho)) if rho else None
    result['denominators']['rho'] = dict(records=len(rho), unit='participant-trajectory pair')
    result['participant_trajectory_pairs'] = len(rows)
    result['valid_steps'] = sum(r['valid_steps'] for r in rows)
    result['aggregation'] = 'Within-pair error, within-trajectory participant mean, equal trajectory mean; rho: equal valid pairs'
    return result


class Policy:
    def __init__(self, p, costs, name):
        self.p = normalize(p)
        self.c = positive(costs, len(self.p))
        if name not in (*POLICIES, 'static'):
            raise ValueError(name)
        self.name = name
        self.left, self.right = 0, len(self.p) - 1
        self.done = False
        self.visited = set()
        self.submitted = None
        self.reason = None
        self.precompute_seconds = 0.
        if name == 'dp':
            started = time.perf_counter()
            _, self.split = _interval_dp([0., *self.p], [0., *self.c], len(self.p))
            self.precompute_seconds = time.perf_counter() - started
        self.order = sorted(range(len(self.p)), key=lambda i: (-self.p[i] / self.c[i], i))

    def next(self):
        if self.done or self.left > self.right:
            return None
        if self.name == 'static':
            return next((i for i in self.order if i not in self.visited), None)
        if self.name == 'scan':
            return self.left
        if self.name == 'midpoint':
            return (self.left + self.right) // 2
        if self.name == 'dp':
            return self.split[self.left + 1][self.right + 1] - 1
        indices = list(range(self.left, self.right + 1))
        if self.name == 'probability':
            return max(indices, key=lambda i: (self.p[i], -i))

    def receive(self, i, answer):
        self.visited.add(i)
        if answer == 'at':
            self.submitted, self.done, self.reason = i, True, 'submitted'
        elif answer in ('unable', 'uncertain'):
            self.done, self.reason = True, 'unable'
        elif answer not in ('before', 'after'):
            raise ValueError('Invalid feedback')
        elif self.name != 'static':
            if answer == 'before':
                self.right = i - 1
            else:
                self.left = i + 1
            if self.left > self.right:
                self.done, self.reason = True, 'empty_interval'


def ideal_answer(root, i):
    return 'at' if root == i else 'before' if root < i else 'after'


def ideal_feedback(root):
    return lambda index: ideal_answer(root, index)


def replay(p, predicted, measured, policy, feedback, root=None, max_queries=None):
    measured = positive(measured, len(p))
    search = Policy(p, predicted, policy)
    history = []
    while not search.done:
        if max_queries is not None and len(history) >= max_queries:
            search.reason = 'query_budget'
            break
        i = search.next()
        if i is None:
            search.reason = 'exhausted'
            break
        answer = feedback(i)
        history.append({'step_index': i, 'step_number': i + 1, 'answer': answer, 'seconds': float(measured[i])})
        search.receive(i, answer)
    outcome = 'unresolved' if search.submitted is None else 'unscored' if root is None else 'correct' if search.submitted == root else 'wrong'
    judged = [h for h in history if h['answer'] in ('before', 'at', 'after')]
    return {'history': history, 'queries': len(history), 'seconds': sum(h['seconds'] for h in history),
            'precompute_seconds': search.precompute_seconds,
            'judged': len(judged), 'abstentions': len(history) - len(judged),
            'direction_errors': None if root is None else sum(
                h['answer'] != ideal_answer(root, h['step_index']) for h in judged),
            'submitted': search.submitted, 'outcome': outcome, 'reason': search.reason}


def path_metrics(result, budgets=None):
    q, seconds, correct = result['queries'], result['seconds'], result['outcome'] == 'correct'
    # Scheduler wall time is machine-side selection overhead. It is reported apart
    # from inspection seconds, which measure the reviewer's cost, not the host's.
    return dict(queries=q, seconds=seconds, precompute_seconds=result['precompute_seconds'],
                correct=float(correct), wrong=float(result['outcome'] == 'wrong'),
                unresolved=float(result['outcome'] == 'unresolved'),
                cov1=float(correct and q <= 1), cov2=float(correct and q <= 2),
                cov4=float(correct and q <= 4), cov8=float(correct and q <= 8),
                query_auc=float(sum(correct and q <= b for b in range(1, 9)) / 8),
                cost_cov1=float(correct and seconds <= budgets[0]) if budgets else None,
                cost_cov2=float(correct and seconds <= budgets[1]) if budgets else None,
                cost_cov3=float(correct and seconds <= budgets[2]) if budgets else None,
                cost_auc=max(0., 1 - seconds / budgets[2]) if correct and budgets else 0. if budgets else None,
                abstentions=float(result['abstentions']),
                abstain_rate=float(result['abstentions'] / q) if q else 0.,
                direction_error_rate=None if result['direction_errors'] is None or not result['judged']
                else result['direction_errors'] / result['judged'])


def noisy_feedback(feedback, *, error_rate, abstain_rate, rng):
    """Perturb directional answers along the two failure modes the protocol admits.

    A direction error flips before/after to its opposite; an abstention replaces a
    directional answer with uncertain, which pauses the review instead of
    narrowing the interval. Answers already at or uncertain pass through, so the
    perturbation acts only on the directional judgments the scheduler consumes.
    """
    def draw(index):
        answer = feedback(index)
        if answer not in ('before', 'after'):
            return answer
        if rng.random() < abstain_rate:
            return 'uncertain'
        if rng.random() < error_rate:
            return 'after' if answer == 'before' else 'before'
        return answer
    return draw
