"""Fitting procedure and task-grouped model selection.

Folds hold out whole task-content groups, so one task and one reviewer never
straddle a split. In grouped mode a declared candidate list is scored by the mean
absolute error in seconds, aggregated within participant and then within
trajectory, and the selected candidate is refitted on the whole training
partition. Fixed mode fits the declared settings directly."""

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from ...core.partitions import task_content_groups


@dataclass(frozen=True)
class TrainingConfig:
    mode: str = 'fixed'
    folds: int = 3
    seed: int = 17
    correlation_threshold: float = .98
    candidates: list[dict] | None = None

    def __post_init__(self):
        if self.mode not in ('fixed', 'grouped_cv'):
            raise ValueError('Training mode must be fixed or grouped_cv')
        if self.mode == 'grouped_cv' and self.folds < 2:
            raise ValueError('Task-grouped validation requires at least two folds')
        if not 0 < self.correlation_threshold <= 1:
            raise ValueError('Correlation threshold must be in (0, 1]')
        if self.mode == 'fixed' and self.candidates is not None:
            raise ValueError('Candidate selection requires grouped_cv mode')


def default_candidates():
    settings = ({}, dict(depth=2, iterations=150, l2_leaf_reg=20.),
                dict(depth=3, iterations=200, l2_leaf_reg=30.))
    return [dict(name=f'{name}-{features}', settings=parameters, features=features)
            for name, parameters in zip(('original', 'shallow', 'regularized'), settings)
            for features in ('full', 'compact')]


def task_folds(identities, count, seed, duplicates=None):
    tasks = [identity[0] for identity in identities]
    groups = task_content_groups(tasks, duplicates or [None]*len(tasks))
    sizes = Counter(groups)
    if len(sizes) < count:
        raise ValueError('Training tasks must be at least as numerous as CV folds')
    tasks = sorted(sizes)
    np.random.default_rng(seed).shuffle(tasks)
    tasks.sort(key=lambda task: -sizes[task])
    buckets, loads = [[] for _ in range(count)], [0]*count
    for task in tasks:
        index = min(range(count), key=lambda i: (loads[i], i))
        buckets[index].append(task)
        loads[index] += sizes[task]
    return [([i for i, task in enumerate(groups) if task not in held],
             [i for i, task in enumerate(groups) if task in held]) for held in map(set, buckets)]


def compact_columns(rows, numeric_count, names, threshold):
    numeric, signatures = [], []
    for j in range(numeric_count):
        a = np.asarray([row[j] for row in rows], dtype=float)
        signature = tuple(None if np.isnan(v) else float(v) for v in a)
        if len(set(signature)) <= 1 or signature in signatures:
            continue
        valid = np.isfinite(a)
        redundant = False
        for k in numeric:
            b = np.asarray([row[k] for row in rows], dtype=float)
            if np.array_equal(valid, np.isfinite(b)) and valid.sum() >= 3:
                if np.ptp(a[valid]) > 0 and np.ptp(b[valid]) > 0:
                    if abs(np.corrcoef(a[valid], b[valid])[0, 1]) >= threshold:
                        redundant = True
                        break
        if not redundant:
            numeric.append(j)
            signatures.append(signature)
    keep = [*numeric, *(numeric_count+j for j in numeric)]
    categorical_signatures = []
    for j in range(2*numeric_count, len(names)):
        signature = tuple(row[j] for row in rows)
        protected = names[j] in ('application_id', 'reviewer_id')
        if protected or len(set(signature)) > 1 and signature not in categorical_signatures:
            keep.append(j)
            categorical_signatures.append(signature)
    return keep


def project(rows, columns):
    return [[row[j] for j in columns] for row in rows]


def inverse_seconds(values):
    seconds = np.expm1(np.asarray(values, dtype=float))
    if np.any(~np.isfinite(seconds)) or np.any(seconds <= 0):
        raise ValueError('Predicted costs must be finite and positive before scheduling')
    return seconds


def validation_scores(predicted, targets, identities):
    errors = np.abs(predicted-np.expm1(targets))
    pairs = defaultdict(list)
    for error, identity in zip(errors, identities):
        pairs[identity[:3]].append(float(error))
    trajectories = defaultdict(list)
    for identity, values in pairs.items():
        trajectories[identity[:2]].append(float(np.mean(values)))
    return dict(mae=float(np.mean([np.mean(values) for values in trajectories.values()])),
                step_mae=float(np.mean(errors)))


def fit_estimator(rows, targets, identities, *, names, numeric_count, settings, training=None, duplicates=None):
    from catboost import CatBoostRegressor, Pool
    config = training if isinstance(training, TrainingConfig) else TrainingConfig(**(training or {}))
    full = list(range(len(names)))

    def parameters(overrides):
        result = {**settings, **overrides}
        if result['task_type'] != 'CPU' or result['loss_function'] != 'RMSE':
            raise ValueError('This implementation requires CPU training with RMSE on log1p seconds')
        return result

    def columns(train, features):
        if features == 'full':
            return full
        if features == 'compact':
            return compact_columns(train, numeric_count, names, config.correlation_threshold)
        raise ValueError('Candidate features must be full or compact')

    def pool(values, keep, target=None):
        return Pool(project(values, keep), label=target,
                    cat_features=[i for i, j in enumerate(keep) if j >= 2*numeric_count],
                    feature_names=[names[j] for j in keep])

    def fit(train, target, keep, parameters):
        model = CatBoostRegressor(**parameters)
        model.fit(pool(train, keep, target))
        return model

    report = dict(mode=config.mode, selected_feature_indices=full,
                  selected_feature_names=list(names), settings=parameters({}))
    if config.mode == 'fixed':
        return fit(rows, targets, full, report['settings']), report

    splits = task_folds(identities, config.folds, config.seed, duplicates)
    candidates = config.candidates if config.candidates is not None else default_candidates()
    if not candidates or len({c['name'] for c in candidates}) != len(candidates):
        raise ValueError('Provide nonempty candidates with distinct names')
    results = []
    for candidate in candidates:
        predictions = np.empty(len(rows))
        features = candidate.get('features', 'full')
        candidate_settings = parameters(candidate.get('settings', {}))
        retained = []
        for train, valid in splits:
            x = [rows[i] for i in train]
            keep = columns(x, features)
            model = fit(x, [targets[i] for i in train], keep, candidate_settings)
            predictions[valid] = inverse_seconds(model.predict(pool([rows[i] for i in valid], keep)))
            retained.append([names[j] for j in keep])
        results.append(dict(name=candidate['name'], features=features, settings=candidate_settings,
                            scores=validation_scores(predictions, np.asarray(targets), identities),
                            fold_features=retained))
    selected = min(results, key=lambda result: result['scores']['mae'])
    keep = columns(rows, selected['features'])
    report.update(selected_candidate=selected['name'], selected_feature_indices=keep,
                  selected_feature_names=[names[j] for j in keep], settings=selected['settings'],
                  selection_metric='MAE(seconds): participant mean within trajectory, equal trajectory mean',
                  seed=config.seed, correlation_threshold=config.correlation_threshold,
                  folds=[dict(train_tasks=sorted({identities[i][0] for i in train}),
                              validation_tasks=sorted({identities[i][0] for i in valid}),
                              train_rows=len(train), validation_rows=len(valid)) for train, valid in splits],
                  candidates=results, selection_uses_training_partition_only=True)
    return fit(rows, targets, keep, selected['settings']), report
