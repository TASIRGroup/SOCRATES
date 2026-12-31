"""Study sessions over HTTP: final step judgments, revision conflicts, reproducible per-reviewer order, the interactive roster and block breaks, and the interruption ledger across restarts."""

import hashlib
import json
import random

from test_server import setup
from study_fixtures import seed_study


def create(client, mode="random", count=3, trajectories=1, participants=("p01", "p02")):
    ids = []
    for i in range(trajectories):
        value = client.post("/api/trajectories", json={"task_id": f"unit-{i}", "instruction": "Inspect the recorded action.",
            "review_group": "timing" if mode == "random" else "interactive",
            "steps": [{"action": {"type": "tap", "tap_position_normalized": {"x": .5, "y": .5}},
                       "pre_screenshot": "screen.png", "post_screenshot": "screen.png"} for _ in range(count)]})
        assert value.status_code == 200, value.text
        ids.append(value.json()["id"])
    identifier = seed_study(client, {"name": "unit study", "participants": participants,
        "trajectory_ids": ids, "mode": mode, "fold": "A" if mode == "random" else None,
        "frozen_inputs": {"episodes": {tid: {"pmf": [1 / count] * count, "costs": {p: [2] * count for p in participants}} for tid in ids}}})
    return identifier, ids


def driver(client, identifier):
    path = "/api/random-inspection/studies/" + identifier
    headers = {"X-SOCRATES-Reviewer": "p01"}
    result = client.get(path + "/current", headers=headers)
    assert result.status_code == 200, result.text
    current = result.json()

    def event(operation, **extra):
        nonlocal current
        result = client.post(path + "/event", headers=headers, json={"ordinal": current["cursor"],
            "revision": current["revision"], "operation": operation, "interface_version": "socrates-review-ui", **extra})
        assert result.status_code == 200, result.text
        current = result.json()
        return current

    return path, headers, current, event


def sample():
    return dict(kind="wheel", started_at_ms=1000, ended_at_ms=1200, duration_ms=200,
        scroll_active_ms=50, scroll_distance_px=40, scroll_from_px=0, scroll_to_px=40,
        viewport_width_px=800, visible_step_indices=[0, 1], center_step_index=1, context_view=True,
        wheel_delta_x=0, wheel_delta_y=100, wheel_delta_mode=0)


def test_timing_answers_are_final_and_duplicate_submission_preserves_session(tmp_path):
    client, media = setup(tmp_path)
    identifier, ids = create(client)
    path, headers, current, event = driver(client, identifier)
    current = event("ready")
    submitted = {"ordinal": current["cursor"], "revision": current["revision"],
                 "operation": "answer", "answer": "before", "interface_version": "socrates-review-ui"}
    current = event("answer", answer="at")
    assert not current["completed"]
    assert current["answers_saved"] == 1
    saved = client.get(path + "/export").json()["sessions"]["p01"]["answers"]["0"]
    event("ready")
    state = client.get(path + "/export").json()
    assert client.post(path + "/event", headers=headers, json=submitted).status_code == 409
    assert client.get(path + "/export").json() == state
    event("pause")
    assert client.get(path + "/export").json()["sessions"]["p01"]["answers"]["0"] == saved
    event("ready")
    current = event("answer", answer="before")
    assert current["cursor"] == 2
    answers = client.get(path + "/export").json()["sessions"]["p01"]["answers"]
    assert len(answers) == 2 and answers["0"] == saved and answers["1"]["answer"] == "before"


def test_timing_rejects_saved_cursor_without_restarting_or_overwriting(tmp_path):
    import sqlite3
    client, _ = setup(tmp_path)
    identifier, _ = create(client)
    path, headers, current, event = driver(client, identifier)
    event("ready")
    event("answer", answer="at")
    current = event("ready")
    state = client.get(path + "/export").json()["sessions"]["p01"]
    state["cursor"] = 0
    with sqlite3.connect(tmp_path / "runtime" / "reviews.sqlite3") as conn:
        conn.execute("UPDATE platform_sessions SET payload=? WHERE study=? AND reviewer=?",
                     (json.dumps(state), identifier, "p01"))
    saved = client.get(path + "/export").json()
    for operation in ("ready", "answer"):
        result = client.post(path + "/event", headers=headers, json={"ordinal": 0,
            "revision": current["revision"], "operation": operation, "answer": "before"})
        assert result.status_code == 422
        assert client.get(path + "/export").json() == saved


def test_timing_rejects_unsupported_reset_controls_without_changing_session(tmp_path):
    client, media = setup(tmp_path)
    identifier, ids = create(client)
    path, headers, current, event = driver(client, identifier)
    current = event("ready")
    batch = dict(ordinal=current["cursor"], revision=current["revision"], episode_id=ids[0],
                 step_offset=current["packet"]["step_offset"], batch_id="one", samples=[sample()])
    assert client.post(path + "/browsing", headers=headers, json=batch).status_code == 200
    event("answer", answer="after")
    current = event("ready")
    saved = client.get(path + "/export").json()
    assert saved["sessions"]["p01"]["answers"]["0"]["answer"] == "after"
    assert saved["sessions"]["p01"]["browsing"]
    assert saved["sessions"]["p01"]["clock"] is not None
    for operation in ("reset", "reset_trajectory", "last", "reannotate"):
        response = client.post(path + "/event", headers=headers, json={"ordinal": current["cursor"],
            "revision": current["revision"], "operation": operation})
        assert response.status_code == 422
        assert client.get(path + "/export").json() == saved


def test_interactive_uses_core_dp_revisit_and_rejects_unsupported_controls(tmp_path):
    client, media = setup(tmp_path)
    identifier, ids = create(client, "interactive", count=5)
    path, headers, current, event = driver(client, identifier)
    assert current["queries_current"] == 0
    current = event("ready")
    saved = client.get(path + "/export").json()
    for operation in ("reset", "reset_trajectory", "resume", "last", "reannotate"):
        response = client.post(path + "/event", headers=headers, json={"ordinal": current["cursor"],
            "revision": current["revision"], "operation": operation})
        assert response.status_code == 422
        assert client.get(path + "/export").json() == saved
    current = event("pause")
    event("ready")
    assert current["queries_current"] == 1
    current = event("answer", answer="before")
    event("ready")
    current = event("answer", answer="unable")
    assert current["review_status"] == "paused" and current["history_packet"]
    current = event("revisit", target=current["revisit_answers"][0]["event_id"])
    event("ready")
    current = event("answer", answer="at")
    assert current["completed"] and current["sessions_completed"] == 1
    result = client.get(path + "/export").json()["sessions"]["p01"]["reviews"][ids[0]]
    assert result["state"]["queries"] == 3
    assert result["state"]["status"] == "resolved"
    roster = client.get(path + "/interactive-roster", headers=headers).json()
    assert roster["completed"] == 1
    for extra in ({"reset": True}, {}):
        response = client.post(path + "/interactive-open", headers=headers, json={"episode_id": ids[0],
            "ordinal": roster["ordinal"], "revision": roster["revision"], **extra})
        assert response.status_code == 422
    assert client.get(path + "/export").json()["sessions"]["p01"]["reviews"][ids[0]] == result


def test_interactive_next_trajectory_and_block_break_do_not_retrain(tmp_path):
    client, media = setup(tmp_path)
    identifier, ids = create(client, "interactive", count=1, trajectories=6)
    path, headers, current, event = driver(client, identifier)
    for i in range(5):
        event("ready")
        current = event("answer", answer="at")
        assert current["sessions_completed"] == i + 1
    assert current["block_break_due"]
    assert current["packet"] is None
    saved = client.get(path + "/export").json()
    assert len(saved["sessions"]["p01"]["reviews"]) == 5
    for operation in ("ready", "answer", "history", "revisit"):
        result = client.post(path + "/event", headers=headers, json={"ordinal": current["cursor"],
            "revision": current["revision"], "operation": operation, "answer": "at"})
        assert result.status_code == 422
    next_id = saved["sessions"]["p01"]["selected"]
    assert client.post(path + "/interactive-open", headers=headers, json={"ordinal": current["cursor"],
        "revision": current["revision"], "episode_id": next_id}).status_code == 422
    assert client.get(path + "/export").json() == saved
    event("continue_block")
    event("ready")
    current = event("answer", answer="at")
    assert current["completed"]
    assert len(client.get(path + "/export").json()["sessions"]["p01"]["reviews"]) == 6
    assert not current["block_break_due"]


def test_platform_missing_model_errors_and_restart_pauses_clock(tmp_path):
    client, media = setup(tmp_path)
    identifier, ids = create(client)
    path, headers, current, event = driver(client, identifier)
    event("ready")
    from fastapi.testclient import TestClient
    from socrates.web.server import create_app
    restarted = TestClient(create_app(tmp_path / "runtime", media))
    assert not restarted.get(path + "/current", headers=headers).json()["timing_active"]
    imported = client.post("/api/trajectories", json={"task_id": "no-model", "instruction": "Inspect.",
        "review_group": "interactive", "steps": [{"action": {"type": "wait"}, "pre_screenshot": "screen.png"}]}).json()["id"]
    study = seed_study(client, {"name": "no model", "participants": ["p01"],
        "trajectory_ids": [imported], "mode": "interactive"})
    result = client.get("/api/random-inspection/studies/" + study + "/current", headers=headers)
    assert result.status_code == 422 and "No probability model" in result.text


def test_each_reviewer_has_reproducible_trajectory_and_step_order(tmp_path):
    client, _ = setup(tmp_path)
    people = [f"p{i:02}" for i in range(1, 7)]
    identifier, ids = create(client, count=5, trajectories=8, participants=people)
    path = "/api/random-inspection/studies/" + identifier
    for person in people:
        headers = {"X-SOCRATES-Reviewer": person}
        first = client.get(path + "/current", headers=headers).json()
        assert client.get(path + "/current", headers=headers).json()["packet"] == first["packet"]
    sessions = client.get(path + "/export").json()["sessions"]
    for person, state in sessions.items():
        rng = random.Random(17 + int(hashlib.sha256(person.encode()).hexdigest()[:8], 16))
        order = list(ids)
        rng.shuffle(order)
        expected = []
        for tid in order:
            steps = list(range(5))
            rng.shuffle(steps)
            expected.extend([[tid, index] for index in steps])
        assert state["trajectory_order"] == order
        assert state["queue"] == expected
        assert state["events"][0]["presentation_order"] == expected
    assert len({tuple(s["trajectory_order"]) for s in sessions.values()}) > 1


def test_interactive_follows_reviewer_order_and_rejects_early_roster_jumps(tmp_path):
    client, _ = setup(tmp_path)
    identifier, ids = create(client, "interactive", count=1, trajectories=4)
    path, headers, current, event = driver(client, identifier)
    order = client.get(path + "/export").json()["sessions"]["p01"]["trajectory_order"]
    roster = client.get(path + "/interactive-roster", headers=headers).json()
    assert [r["episode_id"] for r in roster["rows"]] == order
    assert [r["episode_id"] for r in roster["rows"] if r["can_open"]] == order[:1]
    assert client.post(path + "/interactive-open", headers=headers, json={"episode_id": order[1],
        "ordinal": current["cursor"], "revision": current["revision"]}).status_code == 422
    assert client.post(path + "/event", headers=headers, json={"operation": "continue_block",
        "ordinal": current["cursor"], "revision": current["revision"]}).status_code == 422
    for tid in order:
        assert current["packet"]["episode_id"] == tid
        event("ready")
        current = event("answer", answer="at")
    assert current["completed"]


def test_timing_history_preserves_final_answers_browsing_and_pause_union(tmp_path, monkeypatch):
    import socrates.web.platform as platform
    now = [100.]
    monkeypatch.setattr(platform.time, "time", lambda: now[0])
    client, _ = setup(tmp_path)
    identifier, ids = create(client)
    path, headers, current, event = driver(client, identifier)
    first = current["packet"]["step_offset"]
    event("ready", interface_version="socrates-review-ui")
    batch = dict(ordinal=current["cursor"], revision=current["revision"], episode_id=ids[0],
        step_offset=first, batch_id="original", samples=[sample()], interface_version="socrates-review-ui")
    assert client.post(path + "/browsing", headers=headers, json=batch).status_code == 200
    now[0] = 104.
    event("pause")
    now[0] = 109.
    event("pause")
    now[0] = 114.
    event("ready", interface_version="socrates-review-ui")
    now[0] = 117.
    current = event("answer", answer="at")
    original = client.get(path + "/export").json()["sessions"]["p01"]["answers"]["0"]
    assert original["active_seconds"] == 7.
    assert original["interface_version"] == "socrates-review-ui"
    state = client.get(path + "/export").json()["sessions"]["p01"]
    assert len(state["answers"]) == 1 and state["answers"]["0"] == original
    assert state["browsing"] == [batch]
    answers = [e for e in state["events"] if e["kind"] == "answer"]
    assert [(e["answer"], e["active_seconds"]) for e in answers] == [("at", 7.)]
    assert all(e["interface_version"] == "socrates-review-ui" for e in answers)
    pauses = [e for e in state["events"] if e["kind"] == "excluded_interval" and e["reason"] == "manual_pause"]
    assert len(pauses) == 1 and pauses[0]["seconds"] == 10.
    assert any(e["kind"] == "browsing" and e["batch"]["batch_id"] == "original" for e in state["events"])
    active_answers, active_browsing = state["answers"], state["browsing"]
    late_batch = {**batch, "batch_id": "late"}
    assert client.post(path + "/browsing", headers=headers, json=late_batch).json()["saved"]
    state = client.get(path + "/export").json()["sessions"]["p01"]
    assert state["answers"] == active_answers and state["browsing"] == active_browsing + [late_batch]
    assert any(e["kind"] == "browsing" and e["batch"]["batch_id"] == "late" for e in state["events"])
    assert client.post(path + "/browsing", headers=headers, json=late_batch).json()["saved"]
    assert client.get(path + "/export").json()["sessions"]["p01"] == state


def test_interruptions_and_restart_are_logged_without_fabricating_time(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from socrates.web.server import create_app
    import socrates.web.platform as platform
    now = [100.]
    monkeypatch.setattr(platform.time, "time", lambda: now[0])
    client, media = setup(tmp_path)
    identifier, _ = create(client)
    path, headers, current, event = driver(client, identifier)
    event("ready", interface_version="socrates-review-ui")
    now[0] = 104.
    event("pause", reason="window_blur")
    now[0] = 110.
    event("ready")
    now[0] = 120.
    restarted = TestClient(create_app(tmp_path / "runtime", media))
    current = restarted.get(path + "/current", headers=headers).json()
    assert not current["timing_active"] and current["active_seconds"] == 4.
    state = restarted.get(path + "/export").json()["sessions"]["p01"]
    interruptions = [e for e in state["events"] if e["kind"] == "interruption"]
    assert [e["reason"] for e in interruptions] == ["window_blur", "server_restart"]
    assert interruptions[-1]["start"] == 110. and interruptions[-1]["end"] == 120.
    assert interruptions[-1]["unconfirmed"] is True
    now[0] = 130.
    result = restarted.post(path + "/event", headers=headers, json={"ordinal": current["cursor"],
        "revision": current["revision"], "operation": "ready", "interface_version": "socrates-review-ui"})
    assert result.status_code == 200
    now[0] = 133.
    result = restarted.post(path + "/event", headers=headers, json={"ordinal": current["cursor"],
        "revision": current["revision"], "operation": "answer", "answer": "unable"})
    assert result.status_code == 200
    answer = restarted.get(path + "/export").json()["sessions"]["p01"]["answers"]["0"]
    assert answer["active_seconds"] == 7. and answer["timing_valid"] is False
    assert answer["original_response"] == "unable" and answer["answer"] == "uncertain"
