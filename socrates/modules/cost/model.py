"""The fitted reviewer cost estimator and its provenance record.

Training reads only timings from the declared task partition, targets the
logarithm of one plus the measured seconds, and records the sample identities,
the feature contract, the settings and the wall times of extraction and fitting.
Prediction projects a feature row onto the columns the fitted model selected and
inverts the link back to positive seconds."""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

from ...core.contracts import Trajectory, feature_steps
from ...core.host import host_environment
from ...core.numbers import finite
from ...core.partitions import task_content_groups, validate_duplicate_partitions
from .evidence import FEATURE_DEFINITIONS, apply_availability
from .features import feature_row, trajectory_features
from .schema import DEFAULT_SETTINGS, FEATURE_NAMES, FEATURE_VERSION, NUMERIC, SCHEMA
from .training import fit_estimator, inverse_seconds, project


def sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


class ReviewerCostModel:
    schema_version = SCHEMA
    model_name = 'catboost_log1p_reviewer_cost'
    reviewer_aware = True

    def __init__(self, estimator, metadata):
        self.estimator, self.metadata = estimator, metadata
        self.model_revision = metadata['model_revision']
        self.fit_sample_count = metadata['fit_sample_count']
        self.columns = metadata.get('training', {}).get('selected_feature_indices', list(range(len(FEATURE_NAMES))))
        if (not self.columns or any(type(j) is not int or not 0 <= j < len(FEATURE_NAMES) for j in self.columns)
                or self.columns != sorted(set(self.columns))):
            raise ValueError('Cost selected-feature contract mismatch')
        names = [FEATURE_NAMES[j] for j in self.columns]
        if metadata.get('training', {}).get('selected_feature_names', names) != names:
            raise ValueError('Cost selected-feature contract mismatch')

    @classmethod
    def fit_trajectories(cls, episodes, timings, *, media_dir, training_task_ids,
                         model_revision='fit-local', settings=None, training=None):
        permitted, features, samples = set(map(str, training_task_ids)), {}, []
        feature_seconds = 0.
        validate_duplicate_partitions((e.get('duplicate_group_id'), 'fit' if str(e['task_id']) in permitted else 'outside')
                                      for e in episodes.values())
        for sample in timings:
            if str(sample['task_id']) not in permitted:
                raise ValueError('Cost training sample is outside the permitted task partition')
            episode_id = str(sample['episode_id'])
            if episode_id not in features:
                trajectory = Trajectory.model_validate(episodes[episode_id])
                if trajectory.task_id != str(sample['task_id']):
                    raise ValueError('Training trajectory task ID mismatch')
                # Evidence extraction reads the recorded screenshots, so its wall time
                # is reported apart from estimator fitting.
                started = time.perf_counter()
                rows = trajectory_features(feature_steps(trajectory, media_dir), instruction=trajectory.instruction)
                feature_seconds += time.perf_counter() - started
                features[episode_id] = (trajectory.task_id, rows)
            task_id, rows = features[episode_id]
            index = sample['step_index']
            if task_id != str(sample['task_id']) or not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(rows):
                raise ValueError('Training timing must reference a matching task and zero-based step')
            samples.append({**sample, 'features': rows[index],
                            'duplicate_group_id': episodes[episode_id].get('duplicate_group_id')})
        return cls.fit(samples, training_task_ids=permitted, model_revision=model_revision, settings=settings,
                       training=training, feature_seconds=feature_seconds)

    @classmethod
    def fit(cls, samples, *, training_task_ids, model_revision='fit-local', settings=None, training=None,
            feature_seconds=None):
        rows, targets, identities, duplicates, seen = [], [], [], [], set()
        permitted = set(map(str, training_task_ids))
        for sample in samples:
            if str(sample['task_id']) not in permitted:
                raise ValueError('Cost training sample is outside the permitted task partition')
            identity = (str(sample['task_id']), str(sample['episode_id']),
                        str(sample['reviewer_id']), int(sample['step_index']))
            if identity in seen:
                raise ValueError('Duplicate timing for the same reviewer and step')
            seen.add(identity)
            duration = finite(sample.get('cost_seconds'))
            if duration is None or duration <= 0:
                raise ValueError('Training durations must be finite positive seconds; no cleaning or imputation is performed')
            identities.append(identity)
            duplicates.append(sample.get('duplicate_group_id'))
            rows.append(feature_row(sample['features'], sample['reviewer_id']))
            targets.append(math.log1p(duration))
        if not rows:
            raise ValueError('No valid human review timings were supplied')
        task_content_groups([i[0] for i in identities], duplicates)
        config = {**DEFAULT_SETTINGS, **(settings or {})}
        started = time.perf_counter()
        estimator, selection = fit_estimator(rows, targets, identities, names=FEATURE_NAMES,
            numeric_count=len(NUMERIC), settings=config, training=training, duplicates=duplicates)
        fit_seconds = time.perf_counter() - started
        return cls(estimator, dict(model_revision=model_revision, fit_sample_count=len(rows),
            training_task_ids=sorted(permitted), observed_task_ids=sorted({x[0] for x in identities}),
            training_reviewers=sorted({x[2] for x in identities}), settings=selection['settings'], training=selection,
            training_identity_sha256=sha(identities), training_data_sha256=sha([
                dict(identity=i, features=[None if isinstance(v,float) and math.isnan(v) else v for v in x], target=y)
                for i,x,y in zip(identities, rows, targets)]),
            feature_version=FEATURE_VERSION,
            training_duplicate_groups=sorted({g for g in duplicates if g is not None}),
            feature_definitions=FEATURE_DEFINITIONS,
            task_weighting='equal_steps',
            fit_seconds=fit_seconds, feature_extraction_seconds=feature_seconds, host=host_environment(),
            fit_objective='RMSE(log1p(effective_review_seconds))', inverse='expm1; nonpositive rejected',
            reviewer_multiplier=False, tuning='fixed settings; no holdout tuning' if selection['mode'] == 'fixed'
                else 'task-grouped training-only CV; selected features and settings; full training refit'))

    def predict_many(self, features, reviewer_id):
        rows = project([feature_row(f,reviewer_id) for f in features], self.columns)
        return inverse_seconds(self.estimator.predict(rows)).tolist()

    def predict(self, features, reviewer_id):
        return self.predict_many([features], reviewer_id)[0]

    def predict_with_metadata(self, features, reviewer_id):
        features = apply_availability(features)
        return self.predict(features,reviewer_id), dict(fitted=True, cost_status='fitted',
            reviewer_id=reviewer_id, unknown_reviewer=reviewer_id not in self.metadata['training_reviewers'],
            feature_contract=FEATURE_VERSION, missing={n:finite(features.get(n)) is None for n in NUMERIC})

    def save(self, path):
        path = Path(path)
        self.estimator.save_model(str(path))
        path.with_suffix(path.suffix + ".json").write_text(json.dumps(
            {"feature_names": FEATURE_NAMES, "model_feature_names": [FEATURE_NAMES[j] for j in self.columns],
             "metadata": self.metadata}), encoding="utf-8")

    @classmethod
    def load(cls, path):
        from catboost import CatBoostRegressor
        path = Path(path)
        contract = json.loads(path.with_suffix(path.suffix + ".json").read_text(encoding="utf-8"))
        if contract["feature_names"] != list(FEATURE_NAMES) or contract["metadata"].get('feature_version') != FEATURE_VERSION:
            raise ValueError("Cost feature contract mismatch")
        estimator = CatBoostRegressor()
        estimator.load_model(str(path))
        model = cls(estimator, contract["metadata"])
        names = [FEATURE_NAMES[j] for j in model.columns]
        if estimator.feature_names_ != names or contract.get('model_feature_names', names) != names:
            raise ValueError('Cost selected-feature contract mismatch')
        return model
