"""Checkpoint feature extraction: structure, checker and agent channels, lexical ambiguity, availability masking, prefix-only context, and identical inputs at training and prediction time."""

import copy
import math
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

from socrates.core.contracts import Trajectory, feature_steps
from socrates.modules.cost import FEATURE_NAMES, ReviewerCostModel, feature_row, trajectory_features
from socrates.web.server import create_app


def test_structure_detects_content_layout_state_and_hierarchy():
    element = dict(text="Save", resource_id="save", bounds=[0, 0, 10, 10], enabled=True)
    base = dict(action={"type": "tap"}, ui_elements_pre=[element], ui_elements_post=[element])
    assert trajectory_features([base], compute_visual=False)[0]["structural_delta"] == 0
    changes = [dict(element, text="Delete"), dict(element, bounds=[1, 0, 11, 10]),
               dict(element, enabled=False), dict(role="container", children=[element])]
    for post in changes:
        row = trajectory_features([{**base, "ui_elements_post": [post]}], compute_visual=False)[0]
        assert row["structural_delta"] > 0
    row = trajectory_features([dict(action={}, ui_elements_pre=[], ui_elements_post=[])], compute_visual=False)[0]
    assert row["structural_delta"] == 0
    assert row["interface_density"] == 0
    assert trajectory_features([{"action": {}}], compute_visual=False)[0]["structural_delta"] is None
    left, right = dict(role="container", id="left", children=[element]), dict(role="container", id="right", children=[])
    swapped = [dict(left, children=[]), dict(right, children=[element])]
    row = trajectory_features([dict(action={}, ui_elements_pre=[left, right], ui_elements_post=swapped)], compute_visual=False)[0]
    assert row["structural_delta"] > 0


def test_checker_agent_and_lexical_ambiguity_are_extracted_from_evidence():
    step = dict(action={"type": "tap"},
                ui_elements_pre=[{"text": "Save"}, {"text": "Save"}, {"text": "Cancel"}],
                checker_evidence={"conditions": [{"target": "file", "predicate": "exists"},
                                                  {"target": "file", "predicate": "matches requested name"}]},
                agent_signals={"context_steps": [], "action_confidence": .6, "candidate_count": 3, "retry_count": 2})
    row = trajectory_features([step], compute_visual=False)[0]
    assert row["checker_condition_count"] == 2
    assert row["checker_target_count"] == 1
    assert row["checker_complexity"] > 0
    assert row["semantic_ambiguity"] == pytest.approx(1/3)
    assert row["agent_context"] == 0
    assert row["agent_confidence"] == .6
    assert row["agent_candidate_count"] == 3
    assert row["agent_retry_count"] == 2
    empty = trajectory_features([dict(action={}, checker_evidence={"conditions": []})], compute_visual=False)[0]
    assert empty["checker_complexity"] == 0
    assert trajectory_features([{"action": {}}], compute_visual=False)[0]["checker_complexity"] is None


def test_unavailable_evidence_cannot_be_restored_by_recorded_values():
    recorded = {"visual_delta": .5, "structural_delta": .4, "checker_complexity": 2,
                "checker_condition_count": 8, "agent_context": 3,
                "visual_available": False, "structural_available": False,
                "checker_available": False, "agent_context_available": False}
    row = trajectory_features([dict(action={}, cost_features=recorded)], compute_visual=False)[0]
    vector = dict(zip(FEATURE_NAMES, feature_row(row, "p1")))
    for name in ("visual_delta", "structural_delta", "checker_complexity", "checker_condition_count", "agent_context"):
        assert row[name] is None
        assert math.isnan(vector[name])
        assert vector[f"{name}_missing"] == 1
    row = trajectory_features([dict(action={}, cost_features={"checker_complexity": 2, "agent_confidence": .9},
        checker_evidence={"available": False}, agent_signals={"available": False})], compute_visual=False)[0]
    assert row["checker_complexity"] is None and row["agent_confidence"] is None


@pytest.mark.parametrize("flag,names", [
    ("visual_available", ("visual_delta",)),
    ("structural_available", ("structural_delta",)),
    ("checker_available", ("checker_complexity", "checker_condition_count", "checker_target_count")),
    ("agent_context_available", ("agent_context",)),
])
def test_direct_and_extracted_inputs_honor_the_same_availability(flag, names):
    supplied = {flag: False, **{name: 2. for name in names}}
    extracted = trajectory_features([dict(action={}, cost_features=supplied)], compute_visual=False)[0]
    for source in (supplied, extracted):
        vector = dict(zip(FEATURE_NAMES, feature_row(source, "r")))
        for name in names:
            assert math.isnan(vector[name])
            assert vector[f"{name}_missing"] == 1
    assert supplied[names[0]] == 2.


def test_available_zero_and_missing_values_have_distinct_masks():
    for value, available, missing in ((0., True, 0), (0., None, 0), (None, True, 1), (float('inf'), True, 1)):
        vector = dict(zip(FEATURE_NAMES, feature_row({"visual_delta": value, "visual_available": available}, "r")))
        assert vector["visual_delta_missing"] == missing
        assert math.isnan(vector["visual_delta"]) if missing else vector["visual_delta"] == 0


def test_prediction_metadata_reports_the_effective_mask():
    class Estimator:
        def predict(self, rows):
            vector = dict(zip(FEATURE_NAMES, rows[0]))
            assert math.isnan(vector["checker_complexity"])
            assert vector["checker_complexity_missing"] == 1
            return [math.log1p(3.)]
    model = ReviewerCostModel(Estimator(), {"model_revision": "unit", "fit_sample_count": 1, "training_reviewers": ["r"]})
    prediction, metadata = model.predict_with_metadata({"checker_complexity": 2., "checker_available": False}, "r")
    assert prediction == pytest.approx(3.)
    assert metadata["missing"]["checker_complexity"] is True


def test_training_ignores_values_from_unavailable_channels():
    pytest.importorskip("catboost")
    supplied = [dict(task_id="train", episode_id="unit", step_index=i, reviewer_id="r", cost_seconds=float(i+1),
                     features={"action_text_length": i, "checker_complexity": 999.+i, "checker_available": False}) for i in range(8)]
    masked = [{**sample, "features": {**sample["features"], "checker_complexity": None}} for sample in supplied]
    first = ReviewerCostModel.fit(supplied, training_task_ids=["train"], settings={"iterations": 5})
    second = ReviewerCostModel.fit(masked, training_task_ids=["train"], settings={"iterations": 5})
    assert first.metadata["training_data_sha256"] == second.metadata["training_data_sha256"]
    assert first.predict_many([sample["features"] for sample in supplied], "r") == pytest.approx(
        second.predict_many([sample["features"] for sample in masked], "r"))


def test_context_uses_recorded_dependencies_and_prefix_only():
    steps = [dict(action={"type": "input_text", "text": "alarm"}, dependency_steps=[]),
             dict(action={"type": "wait"}, dependency_steps=[0], agent_signals={"context_steps": [0]}),
             dict(action={"type": "input_text", "text": "alarm"}, dependency_steps=[1])]
    rows = trajectory_features(steps, compute_visual=False)
    assert [r["context_depth"] for r in rows] == [0, 1, 2]
    assert rows[2]["context_span"] == 2
    assert rows[2]["related_history_count"] == 1
    assert rows[2]["related_history_span"] == 2
    assert rows[1]["related_history_span"] is None
    assert rows[1]["agent_context"] == 1
    assert trajectory_features(steps[:2], compute_visual=False) == rows[:2]
    unknown = trajectory_features([dict(action={}), dict(action={}, dependency_steps=[0])], compute_visual=False)
    assert unknown[1]["context_depth"] is None
    assert unknown[1]["context_span"] is None
    with pytest.raises(ValueError, match="previous zero-based"):
        trajectory_features([dict(action={}, dependency_steps=[0])], compute_visual=False)


def test_pixel_complexity_repetition_and_missing_images(tmp_path):
    blank, clutter = tmp_path / "blank.png", tmp_path / "clutter.png"
    Image.new("L", (128, 128), 0).save(blank)
    Image.fromarray(((np.indices((128, 128)).sum(axis=0) % 2)*255).astype("uint8")).save(clutter)
    a = dict(action={"type": "tap", "tap_position_normalized": {"x": .5, "y": .5}},
             pre_screenshot=str(blank), post_screenshot=str(blank))
    b = {**a, "pre_screenshot": str(clutter), "post_screenshot": str(clutter)}
    rows = trajectory_features([a, a, b, a])
    assert rows[0]["layout_edge_density"] == 0
    assert rows[2]["layout_edge_density"] > 0
    assert rows[2]["layout_entropy"] > rows[0]["layout_entropy"]
    assert rows[2]["tap_region_edge_density"] > 0
    assert rows[3]["same_screen_action_count"] == 2
    assert rows[3]["related_history_span"] == 3
    assert rows[3]["preceding_unchanged_run"] == 3
    missing = trajectory_features([{"action": {}}])[0]
    assert missing["layout_edge_density"] is None
    assert missing["same_screen_action_count"] is None
    other = tmp_path / "other.png"
    Image.new("L", (128, 128), 255).save(other)
    alternating = trajectory_features([a, {**a, "pre_screenshot": str(other), "post_screenshot": str(blank)}, a])
    assert alternating[2]["same_screen_action_count"] == 1
    assert alternating[2]["related_history_span"] == 2


def test_features_ignore_human_feedback_and_agent_reasoning():
    steps = [dict(action={"type": "input_text", "text": "alarm"}),
             dict(action={"type": "input_text", "text": "alarm"})]
    changed = copy.deepcopy(steps)
    for step in changed:
        step.update(root_step=1, answer="at", cost_seconds=999, context_view_seconds=999)
        step["action"].update(thought="alarm", raw_text="alarm", answer="alarm")
    assert trajectory_features(steps, compute_visual=False) == trajectory_features(changed, compute_visual=False)


def test_schema_accepts_only_explicit_checker_and_agent_signal_contracts():
    trajectory = Trajectory.model_validate(dict(task_id="unit", instruction="Inspect unit task", steps=[
        dict(action={}, checker_evidence={"conditions": [{"predicate": "exists", "target": "file"}]},
             agent_signals={"context_steps": [], "action_confidence": .5}, dependency_steps=[])]))
    rows = trajectory_features(feature_steps(trajectory, "."), compute_visual=False)
    assert rows[0]["checker_target_count"] == 1
    assert rows[0]["agent_confidence"] == .5
    with pytest.raises(ValidationError):
        Trajectory.model_validate(dict(task_id="unit", instruction="Unit", steps=[
            dict(action={}, agent_signals={"human_answer": "at"})]))


def test_training_and_online_prediction_use_identical_features(tmp_path):
    pytest.importorskip("catboost")
    steps = [dict(action={"type": "input_text", "text": "alarm"}, dependency_steps=[i-1] if i else [],
                  checker_evidence={"conditions": [{"predicate": "exists", "target": "alarm"}]},
                  agent_signals={"context_steps": list(range(i)), "candidate_count": i}) for i in range(8)]
    raw = dict(task_id="train", instruction="Create a unit alarm", steps=steps)
    timings = [dict(task_id="train", episode_id="episode", step_index=i, reviewer_id="r", cost_seconds=float(i+1)) for i in range(8)]
    trajectory = Trajectory.model_validate(raw)
    features = trajectory_features(feature_steps(trajectory, tmp_path), instruction=trajectory.instruction)
    direct = ReviewerCostModel.fit([{**t, "features": features[i]} for i,t in enumerate(timings)],
                                   training_task_ids=["train"], settings={"iterations": 5})
    model = ReviewerCostModel.fit_trajectories({"episode": raw}, timings, media_dir=tmp_path,
        training_task_ids=["train"], settings={"iterations": 5})
    assert direct.metadata["training_data_sha256"] == model.metadata["training_data_sha256"]
    path = tmp_path / "cost.cbm"
    model.save(path)
    with TestClient(create_app(tmp_path / "runtime", tmp_path, cost_path=path)) as client:
        identifier = client.post("/api/trajectories", json=raw).json()["id"]
        response = client.post("/api/reviews", json={"trajectory_id": identifier, "reviewer_id": "r", "pmf": [1/8]*8})
        assert response.status_code == 200, response.text
        exported = client.get(f'/api/reviews/{response.json()["id"]}/export').json()
        assert exported["state"]["base_costs"] == pytest.approx(model.predict_many(features, "r"))
    contract_path = path.with_suffix('.cbm.json')
    contract = json.loads(contract_path.read_text(encoding='utf-8'))
    contract['metadata']['feature_version'] = 'mismatched-feature-contract'
    contract_path.write_text(json.dumps(contract), encoding='utf-8')
    with pytest.raises(ValueError, match="contract mismatch"):
        ReviewerCostModel.load(path)
    with pytest.raises(ValueError, match="partition"):
        ReviewerCostModel.fit_trajectories({"episode": raw}, timings, media_dir=tmp_path, training_task_ids=["other"])
