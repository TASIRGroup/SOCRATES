"""The review service: input contracts without implicit models, checkpoint evidence across both interfaces, persistence and revision conflicts, browsing records, and restart and exit pauses."""

from fastapi.testclient import TestClient
from PIL import Image

from socrates.web.server import create_app
from study_fixtures import seed_study


def setup(tmp_path):
    media = tmp_path / "media"
    media.mkdir()
    Image.new("RGB", (8,8), "white").save(media / "screen.png")
    app = create_app(tmp_path / "runtime", media)
    client = TestClient(app)
    client.runtime_db = tmp_path / 'runtime' / 'reviews.sqlite3'
    return client, media


def add(client):
    return client.post("/api/trajectories", json={
        "task_id": "unit", "instruction": "Inspect the action.",
        "steps": [{"action": {"type": "tap", "tap_position_normalized": {"x": .5, "y": .5}},
                   "pre_screenshot": "screen.png"}]
    }).json()["id"]


def test_input_contract_and_no_implicit_models(tmp_path):
    client, media = setup(tmp_path)
    identifier = add(client)
    assert client.post("/api/reviews", json={"trajectory_id": identifier, "reviewer_id": "r"}).status_code == 422
    assert client.post("/api/reviews", json={"trajectory_id": identifier, "reviewer_id": "r", "pmf": [1], "costs": [0]}).status_code == 422
    assert client.get("/api/media", params={"path": "../secret.txt"}).status_code == 404
    assert client.get("/api/media", params={"path": "screen.png"}).status_code == 200


def test_checkpoint_ui_and_checker_evidence_survives_both_interfaces(tmp_path):
    client, _ = setup(tmp_path)
    step = dict(action={'type': 'tap'}, pre_screenshot='screen.png',
                ui_elements_pre=[{'text': 'Save'}], ui_elements_post=[],
                checker_evidence={'available': True, 'conditions': [{'predicate': 'exists', 'target': 'note'}]})
    identifier = client.post('/api/trajectories', json=dict(task_id='evidence', instruction='Save the note.', steps=[step])).json()['id']
    review = client.post('/api/reviews', json=dict(trajectory_id=identifier, reviewer_id='r', pmf=[1], costs=[2])).json()
    study = seed_study(client, dict(name='evidence', mode='interactive',
        participants=['r'], trajectory_ids=[identifier],
        frozen_inputs={'episodes': {identifier: {'pmf': [1], 'costs': {'r': [2]}}}}))
    packet = client.get('/api/random-inspection/studies/'+study+'/current', headers={'X-SOCRATES-Reviewer': 'r'}).json()['packet']
    for displayed in (review['steps'][0], packet['step'], packet['context'][0]):
        assert displayed['ui_elements_pre'] == step['ui_elements_pre']
        assert displayed['ui_elements_post'] == []
        assert displayed['checker_evidence']['conditions'][0] == step['checker_evidence']['conditions'][0]
        assert 'cost_features' not in displayed
    assert packet['mtransition_pmf'] == [1]


def test_review_group_survives_import_start_and_listing(tmp_path):
    client, media = setup(tmp_path)
    for group in ("timing", "interactive"):
        result = client.post("/api/trajectories", json={
            "task_id": group, "instruction": "Inspect the action.", "review_group": group,
            "steps": [{"action": {"type": "wait"}, "pre_screenshot": "screen.png"}],
        })
        assert result.status_code == 200
        identifier = result.json()["id"]
        value = client.post("/api/reviews", json={"trajectory_id": identifier,
            "reviewer_id": "r", "pmf": [1], "costs": [2]}).json()
        assert value["review_group"] == group
        assert client.get("/api/trajectories/" + identifier).json()["review_group"] == group
    assert {row["review_group"] for row in client.get("/api/trajectories").json()} == {"timing", "interactive"}
    assert {row["review_group"] for row in client.get("/api/reviews").json()} == {"timing", "interactive"}


def test_review_persistence_conflicts_browsing_and_export(tmp_path):
    client, media = setup(tmp_path)
    identifier = add(client)
    value = client.post("/api/reviews", json={"trajectory_id": identifier, "reviewer_id": "r",
                                            "pmf": [1], "costs": [2]}).json()
    assert value["state"]["queries"] == 0
    assert value["steps"][0]["tap"] == {"x": .5, "y": .5}
    path = "/api/reviews/" + value["id"]
    def event(operation, **extra):
        nonlocal value
        r = client.post(path + "/events", json={"revision": value["revision"], "operation": operation, **extra})
        assert r.status_code == 200, r.text
        value = r.json()
    event("ready")
    assert value["state"]["queries"] == 1
    assert client.post(path + "/events", json={"revision": 0, "operation": "answer", "answer": "at"}).status_code == 409
    event("browse", scroll_pixels=42, wheel_delta=10)
    event("pause")
    event("ready")
    assert value["state"]["queries"] == 1
    event("answer", answer="at")
    assert value["state"]["status"] == "resolved"
    exported = client.get(path + "/export").json()
    assert exported["browsing"][0]["scroll_pixels"] == 42
    assert exported["state"]["queries"] == 1
    other = TestClient(create_app(tmp_path / "runtime", media))
    assert other.get(path).json()["state"]["submitted"] == 0
    assert len(other.get("/api/reviews").json()) == 1


def test_restart_does_not_charge_downtime_and_hidden_guidance(tmp_path):
    client, media = setup(tmp_path)
    identifier = add(client)
    value = client.post("/api/reviews", json={"trajectory_id": identifier, "reviewer_id": "r",
                                            "pmf": [1], "costs": [2], "show_guidance": False}).json()
    path = "/api/reviews/" + value["id"]
    client.post(path + "/events", json={"revision": 0, "operation": "ready"})
    restarted = TestClient(create_app(tmp_path / "runtime", media))
    value = restarted.get(path).json()
    assert value["state"]["clock"] is None
    assert value["state"]["queries"] == 1
    assert value["pmf"] is None
    assert value["summary"] is None


def test_exit_pause_is_idempotent_and_does_not_change_answer(tmp_path):
    client, media = setup(tmp_path)
    identifier = add(client)
    value = client.post("/api/reviews", json={"trajectory_id": identifier, "reviewer_id": "r",
                                            "pmf": [1], "costs": [2]}).json()
    path = "/api/reviews/" + value["id"]
    client.post(path + "/events", json={"revision": 0, "operation": "ready"})
    assert client.post(path + "/pause").status_code == 200
    paused = client.get(path).json()
    assert paused["state"]["clock"] is None
    assert paused["state"]["queries"] == 1
    assert client.post(path + "/pause").status_code == 200
    assert client.get(path).json()["revision"] == paused["revision"]


def test_platform_contract_and_reused_browsing_samples(tmp_path):
    client, media = setup(tmp_path)
    identifier = add(client)
    platform = client.get("/api/platform").json()
    assert platform["review"] is True
    assert platform["device_execution"] is False
    assert platform["agent_recovery"] is False
    assert platform["probability_model_configured"] is False
    assert client.post("/api/run/start", json={}).status_code == 501
    assert client.get("/api/trajectories/" + identifier).json()["task_id"] == "unit"
    value = client.post("/api/reviews", json={"trajectory_id": identifier, "reviewer_id": "r",
                                            "pmf": [1], "costs": [2]}).json()
    path = "/api/reviews/" + value["id"]
    value = client.post(path + "/events", json={"revision": 0, "operation": "ready"}).json()
    sample = dict(kind="wheel", started_at_ms=1000, ended_at_ms=1250, duration_ms=250,
                  scroll_active_ms=100, scroll_distance_px=42, scroll_from_px=0, scroll_to_px=42,
                  viewport_width_px=800, visible_step_indices=[0], center_step_index=0,
                  context_view=False, wheel_delta_x=0, wheel_delta_y=10, wheel_delta_mode=0)
    response = client.post(path + "/events", json={"revision": value["revision"], "operation": "browse", "samples": [sample]})
    assert response.status_code == 200
    assert response.json()["current_check_seconds"] >= 0
    exported = client.get(path + "/export").json()
    assert exported["browsing"][0]["samples"] == [sample]
    assert exported["state"]["queries"] == 1
    client.post(path + "/events", json={"revision": response.json()["revision"], "operation": "pause"})
    assert client.post(path + "/events", json={"revision": response.json()["revision"] + 1, "operation": "browse", "samples": [sample]}).status_code == 422
