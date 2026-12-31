"""Cold-start cost prediction for reviewers and applications unseen at fit time.

The deployed system meets a reviewer or an application it has never timed. Each
fold therefore holds out one whole group, fits on the remaining groups, and
predicts the held-out rows with their own identifiers, so the estimator sees the
same unseen-category condition it would face in deployment. Task content groups
stay intact inside every training partition, and held-out errors are aggregated
within each reviewer-trajectory pair (yielding within-trace Spearman rho and
trajectory-equal error metrics) before averaging equally across held-out groups.
"""

from __future__ import annotations

from collections import defaultdict
import time

from .metrics import average, cost_metrics, summarize_cost
from ..core.host import host_environment
from ..modules.cost.model import ReviewerCostModel

GROUPS = ('reviewer', 'application')
COLD_START_KEYS = ['mae', 'medae', 'rmse', 'bias', 'rho']


def group_of(sample, group):
    if group == 'reviewer':
        return str(sample['reviewer_id'])
    value = (sample.get('features') or {}).get('application_id')
    return None if value is None else str(value)


def _fold_cost_summary(samples, predicted):
    grouped = defaultdict(list)
    for sample, pred in zip(samples, predicted):
        grouped[(str(sample['reviewer_id']), str(sample['episode_id']))].append(
            (pred, float(sample['cost_seconds'])))
    pair_rows = [
        dict(episode_id=episode_id, participant=reviewer_id, valid_steps=len(pairs),
             metrics=cost_metrics([p for p, _ in pairs], [y for _, y in pairs]))
        for (reviewer_id, episode_id), pairs in sorted(grouped.items())
    ]
    return summarize_cost(pair_rows)


def cold_start_evaluation(samples, *, training_task_ids, group='reviewer', settings=None, training=None):
    if group not in GROUPS:
        raise ValueError('Cold-start group must be reviewer or application')
    permitted = set(map(str, training_task_ids))
    eligible = [s for s in samples if str(s['task_id']) in permitted]
    held_out = sorted({g for s in eligible if (g := group_of(s, group)) is not None})
    if len(held_out) < 2:
        raise ValueError('Cold-start evaluation needs at least two distinct groups')
    folds = []
    for value in held_out:
        train = [s for s in eligible if group_of(s, group) != value]
        test = [s for s in eligible if group_of(s, group) == value]
        if not train or not test:
            continue
        started = time.perf_counter()
        model = ReviewerCostModel.fit(train, training_task_ids=permitted, settings=settings, training=training)
        fit_seconds = time.perf_counter() - started
        started = time.perf_counter()
        predicted, unknown = [], []
        for sample in test:
            seconds, metadata = model.predict_with_metadata(sample['features'], sample['reviewer_id'])
            predicted.append(seconds)
            unknown.append(metadata['unknown_reviewer'])
        predict_seconds = time.perf_counter() - started
        training_tasks = {str(s['task_id']) for s in train}
        test_tasks = {str(s['task_id']) for s in test}
        summary = _fold_cost_summary(test, predicted)
        folds.append(dict(held_out=value, training_rows=len(train), test_rows=len(test),
            trajectories=summary['trajectories'],
            participant_trajectory_pairs=summary['participant_trajectory_pairs'],
            training_groups=sorted({g for s in train if (g := group_of(s, group)) is not None}),
            training_tasks=sorted(training_tasks), held_out_tasks=sorted(test_tasks),
            tasks_shared_with_training=sorted(training_tasks & test_tasks),
            unknown_reviewer_predictions=sum(unknown),
            metrics=summary['estimate'],
            settings=model.metadata['settings'],
            fit_seconds=fit_seconds, predict_seconds=predict_seconds,
            predict_seconds_per_step=predict_seconds / len(test)))
    if not folds:
        raise ValueError('No cold-start fold has both training and held-out rows')
    return dict(protocol='cost-cold-start', group=group, folds=folds,
                estimate=average([f['metrics'] for f in folds], COLD_START_KEYS),
                aggregation='within-pair error and within-trace rho, trajectory-equal per fold, equal weight per held-out group',
                fit_seconds=sum(f['fit_seconds'] for f in folds),
                predict_seconds=sum(f['predict_seconds'] for f in folds),
                held_out_groups=len(folds), host=host_environment())
