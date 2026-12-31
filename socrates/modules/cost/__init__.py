"""Reviewer-aware inspection-time estimation.

The public surface is the checkpoint feature contract, the trajectory feature
extraction and the fitted CatBoost estimator. A cost is the number of seconds one
named reviewer spends inspecting one checkpoint, predicted from the recorded
evidence available before the review begins."""

from .features import action_fields, checkpoint_features, feature_row, trajectory_features
from .model import ReviewerCostModel
from .schema import CATEGORICAL, DEFAULT_SETTINGS, FEATURE_NAMES, FEATURE_VERSION, NUMERIC, SCHEMA
