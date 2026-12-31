"""The cost feature contract: column order, names and estimator settings.

Every numeric feature is accompanied by an explicit missingness indicator, so an
unobserved channel and an observed zero are different inputs. The version string
binds a fitted model to the extraction that produced its columns, and training
and prediction read the same declaration."""

from .evidence import EVIDENCE_FEATURES

SCHEMA = 'socrates-cost-model'
FEATURE_VERSION = 'socrates-cost-features'
NUMERIC = (*EVIDENCE_FEATURES,
           'action_text_length', 'action_x', 'action_y', 'action_duration',
           'pre_available', 'post_available')
CATEGORICAL = ('action_type', 'action_direction', 'post_source', 'application_id', 'reviewer_id')
FEATURE_NAMES = (*NUMERIC, *(f'{n}_missing' for n in NUMERIC), *CATEGORICAL)
DEFAULT_SETTINGS = dict(iterations=300, depth=4, learning_rate=.05, l2_leaf_reg=3.,
                        loss_function='RMSE', random_seed=17, thread_count=4,
                        task_type='CPU', boosting_type='Ordered', verbose=False,
                        allow_writing_files=False, nan_mode='Min')
