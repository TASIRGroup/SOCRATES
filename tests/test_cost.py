"""The cost feature contract end to end: missing versus observed zero, the inverse link's admissibility rule, and a fit-save-load round trip inside the training boundary."""

import math
import numpy as np
import pytest
from PIL import Image

from socrates.modules.cost import ReviewerCostModel, trajectory_features, feature_row, NUMERIC


def test_features_missing_and_observed_zero(tmp_path):
    image = tmp_path / "screen.png"
    Image.new("RGB", (10,10), "white").save(image)
    rows = trajectory_features([
        {"action": {"type": "open_app", "arguments": {"package_name": "unit.app"}}},
        {"action": {"type": "tap", "tap_position_normalized": {"x": .25, "y": .75}},
         "pre_screenshot": str(image), "post_screenshot": str(image)}
    ])
    assert rows[0]["visual_delta"] is None
    assert rows[1]["visual_delta"] == 0.
    assert rows[1]["application_id"] == "unit.app"
    assert rows[1]["action_x"] == .25
    f0, f1 = feature_row(rows[0], "r"), feature_row(rows[1], "r")
    assert math.isnan(f0[0]) and f0[len(NUMERIC)] == 1
    assert f1[0] == 0 and f1[len(NUMERIC)] == 0


def test_inverse_rejects_invalid_predictions():
    class Estimator:
        def predict(self, rows): return [math.log1p(3)] * len(rows)
    model = ReviewerCostModel(Estimator(), {"model_revision": "unit", "fit_sample_count": 1})
    assert model.predict({}, "r") == pytest.approx(3.)
    model.estimator.predict = lambda rows: np.array([-1.])
    with pytest.raises(ValueError):
        model.predict({}, "r")


def test_catboost_fit_save_load_training_boundary(tmp_path):
    pytest.importorskip("catboost")
    samples = [dict(task_id="train", episode_id="unit", step_index=i, reviewer_id="r",
                    cost_seconds=float(i+1), features={"action_text_length": i, "action_type": "input_text"})
               for i in range(8)]
    model = ReviewerCostModel.fit(samples, training_task_ids=["train"], settings={"iterations": 5})
    path = tmp_path / "cost.cbm"
    model.save(path)
    restored = ReviewerCostModel.load(path)
    assert restored.predict(samples[0]["features"], "r") == pytest.approx(model.predict(samples[0]["features"], "r"))
    with pytest.raises(ValueError):
        ReviewerCostModel.fit(samples, training_task_ids=["other"])
