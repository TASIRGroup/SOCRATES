"""Study sessions, presentation order and the event ledger.

Each reviewer receives a reproducible trajectory order seeded from the study seed
and their own identifier. Step timing presents one action at a time in randomized
order and records one final judgment with its active seconds; interactive review
delegates to the ordered-review machine and adds block breaks. Every operation,
pause and excluded interval is appended to the session ledger that the export
carries."""

import copy
import hashlib
import json
import random
import time
import uuid
from typing import Literal

from fastapi import APIRouter, Header, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from ..runtime.review import OrderedReview
from ..runtime.study_protocol import validate_study

TIMING_VERSION = "step-timing-events"
RANDOMIZATION_VERSION = "participant-seeded-order"
EXPORT_SCHEMA = "socrates-study-export"
REVIEWER_HEADER = "X-SOCRATES-Reviewer"


def record_event(state, kind, *, now=None, interface_version=None, **data):
    events = state.setdefault("events", [])
    event = dict(event_id=len(events), kind=kind, at=time.time() if now is None else now,
                 revision=state["revision"], interface_version=interface_version or
                 state.get("interface_version") or "unspecified-client", **data)
    events.append(copy.deepcopy(event))
    return event


def timing_position(state):
    cursor = state["cursor"]
    if cursor >= len(state["queue"]):
        return dict(ordinal=cursor)
    tid, index = state["queue"][cursor]
    return dict(ordinal=cursor, episode_id=tid, step_offset=index)


def pause_timing(state, now, reason):
    if state.get("pause_interval") is None:
        state["pause_interval"] = dict(start=now, reason=reason,
            interface_version=state.get("interface_version", "unspecified-client"), **timing_position(state))
    state["clock"] = None


def close_pause(state, now):
    interval = state.pop("pause_interval", None)
    if interval is not None:
        record_event(state, "excluded_interval", now=now, **interval, end=now,
                     seconds=max(0., now - interval["start"]))


def ensure_session_defaults(state):
    state.setdefault("events", [])
    state.setdefault("trajectory_order", list(dict.fromkeys(tid for tid, _ in state["queue"])))
    state.setdefault("randomization_version", RANDOMIZATION_VERSION)
    state.setdefault("timing_version", TIMING_VERSION)
    state.setdefault("timing_unconfirmed", {})


class StudyInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1)
    participants: list[str] = Field(min_length=1)
    trajectory_ids: list[str] = Field(default_factory=list)
    mode: Literal["random", "interactive"] = "random"
    fold: Literal["A", "B"] | None = None
    seed: int = 17
    allocation: dict | None = None
    practice_task_ids: list[str] = Field(default_factory=list)
    prompt_development_task_ids: list[str] = Field(default_factory=list)
    frozen_inputs: dict | None = None
    query_budget: int = Field(default=8, ge=1)
    seconds_budget: float | None = Field(default=None, ge=0)
    control_policy: Literal["probability", "midpoint", "scan"] | None = None


class PlatformEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ordinal: int
    revision: int
    operation: Literal["ready", "pause", "answer",
                       "revisit", "history", "missing", "abandon", "continue_block"]
    answer: Literal["before", "at", "after", "unable", "uncertain"] | None = None
    target: int | None = None
    interface_version: str | None = None
    reason: str | None = None


class RosterOpen(BaseModel):
    model_config = ConfigDict(extra="forbid")
    episode_id: str
    ordinal: int
    revision: int


def install_platform(app, connect, lock, load, start_review, display_steps, sample_model):
    router = APIRouter(prefix="/api/random-inspection")
    with connect() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS platform_studies(id TEXT PRIMARY KEY,payload TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS platform_sessions(study TEXT,reviewer TEXT,payload TEXT NOT NULL,
            PRIMARY KEY(study,reviewer));
        """)
        for study, reviewer, payload in conn.execute("SELECT study,reviewer,payload FROM platform_sessions").fetchall():
            value = json.loads(payload)
            now = time.time()
            ensure_session_defaults(value)
            if value["clock"] is not None:
                record_event(value, "interruption", now=now, reason="server_restart",
                             start=value["clock"], end=now, unconfirmed=True, **timing_position(value))
                value["timing_unconfirmed"][str(value["cursor"])] = True
                pause_timing(value, now, "server_restart")
            conn.execute("UPDATE platform_sessions SET payload=? WHERE study=? AND reviewer=?",
                         (json.dumps(value), study, reviewer))

    def save(conn, identifier, person, state):
        conn.execute("INSERT OR REPLACE INTO platform_sessions VALUES (?,?,?)",
                     (identifier, person, json.dumps(state)))

    def get(conn, identifier, person):
        study = load(conn, "platform_studies", identifier)
        if person not in study["participants"]:
            raise HTTPException(403, "Select a reviewer registered in this study")
        row = conn.execute("SELECT payload FROM platform_sessions WHERE study=? AND reviewer=?",
                           (identifier, person)).fetchone()
        if row:
            state = json.loads(row[0])
            ensure_session_defaults(state)
            return study, state
        rng = random.Random(study["seed"] + int(hashlib.sha256(person.encode()).hexdigest()[:8], 16))
        order = list(study["trajectory_ids"])
        rng.shuffle(order)
        queue = []
        for tid in order:
            indices = list(range(len(load(conn, "trajectories", tid)["steps"])))
            if study["mode"] == "random":
                rng.shuffle(indices)
            queue.extend([[tid, i] for i in indices])
        state = dict(queue=queue, cursor=0, revision=0, clock=None, seconds=0., answers={},
                     browsing=[], review_ids={}, selected=order[0],
                     ordinal=0, block_due=False, trajectory_order=order,
                     randomization_version=RANDOMIZATION_VERSION, events=[],
                     timing_version=TIMING_VERSION, timing_unconfirmed={})
        record_event(state, "session_created", seed=study["seed"], participant=person,
                     trajectory_order=order, presentation_order=queue)
        if study["mode"] == "random":
            pause_timing(state, time.time(), "initial_loading")
        save(conn, identifier, person, state)
        return study, state

    def tick(state, now=None, *, record=True):
        if state["clock"] is not None:
            now = time.time() if now is None else now
            elapsed = max(0., now - state["clock"])
            if record:
                record_event(state, "active_interval", now=now, start=state["clock"], end=now,
                             seconds=elapsed, **timing_position(state))
            state["seconds"] += elapsed
            state["clock"] = now

    def arm_of(study, person, tid):
        assignment = (study.get('arm_assignment') or {}).get(person)
        if assignment is None:
            return dict(policy_name='dp', arm='socrates', half=None,
                        arm_assignment_version=None, guidance_shown=study.get('guidance_shown', True))
        half = next(g for g, ids in study['halves'].items() if tid in ids)
        policy = assignment['arms'][half]
        return dict(policy_name=policy, arm='socrates' if policy == 'dp' else 'control', half=half,
                    arm_assignment_version=study['arm_assignment_version'], guidance_shown=study['guidance_shown'])

    def dp(conn, study, person, state):
        tid = state["selected"]
        rid = state["review_ids"].get(tid)
        if not rid:
            inputs = (study.get("frozen_inputs") or {}).get("episodes", {}).get(tid, {})
            costs = inputs.get("costs", {})
            result = start_review(dict(trajectory_id=tid, reviewer_id=person, pmf=inputs.get("pmf"),
                costs=costs.get(person) if isinstance(costs, dict) else costs,
                query_budget=study["query_budget"], seconds_budget=study["seconds_budget"],
                policy=arm_of(study, person, tid)['policy_name'],
                show_guidance=study.get("guidance_shown", True)), conn)
            rid = state["review_ids"][tid] = result["id"]
        value = load(conn, "reviews", rid)
        return rid, value, OrderedReview(value["state"])

    def save_dp(conn, rid, value, review):
        value["state"] = review.snapshot()
        conn.execute("UPDATE reviews SET revision=revision+1,payload=? WHERE id=?", (json.dumps(value), rid))

    def packet(conn, study, tid, index, pmf=None):
        raw = load(conn, "trajectories", tid)
        steps = [{**step, "step_index": i,
                  "pre_screenshot_url": "/api/media?path=" + step["pre_screenshot"] if step.get("pre_screenshot") else None,
                  "post_screenshot_url": "/api/media?path=" + step["post_screenshot"] if step.get("post_screenshot") else None}
                 for i, step in enumerate(display_steps(raw))]
        return dict(episode_id=tid, task_id=raw["task_id"], instruction=raw["instruction"], step_offset=index,
                    **{key: raw.get(key) for key in ("task_family", "environment_version",
                       "agent_configuration", "evaluator_outcome")},
                    step_count=len(steps), step=steps[index], context=steps, context_range=[0, len(steps) - 1],
                    mtransition_pmf=pmf)

    def progress(conn, study, state):
        completed = []
        for tid, rid in state["review_ids"].items():
            if load(conn, "reviews", rid)["state"]["status"] in ("resolved", "unresolved"):
                completed.append(tid)
        return completed

    def present(conn, identifier, person, study, state):
        result = dict(study_id=identifier, participant=person, revision=state["revision"],
                      protocol=study["protocol"],
                      timing_version=state["timing_version"], interface_version=state.get("interface_version"),
                      randomization_version=state["randomization_version"],
                      packet=None)
        if study["mode"] == "random":
            current = dict(state)
            tick(current, record=False)
            cursor, queue = state["cursor"], state["queue"]
            result.update(cursor=cursor, total=len(queue), completed=cursor >= len(queue),
                          active_seconds=current["seconds"], timing_active=state["clock"] is not None,
                          answers_saved=len(state["answers"]), cost_fold=study["fold"],
                          fold_trajectory_count=len(study["trajectory_ids"]))
            if cursor < len(queue):
                tid, index = queue[cursor]
                inputs = (study.get("frozen_inputs") or {}).get("episodes", {}).get(tid, {})
                result.update(packet=packet(conn, study, tid, index, inputs.get("pmf")),
                              fold_trajectory_number=state["trajectory_order"].index(tid) + 1)
        else:
            completed = progress(conn, study, state)
            result.update(cursor=state["ordinal"], total=len(study["trajectory_ids"]),
                          sessions_completed=len(completed), sessions_total=len(study["trajectory_ids"]),
                          completed=len(completed) == len(study["trajectory_ids"]),
                          query_budget=study["query_budget"], block_break_due=state["block_due"],
                          blocks_completed=len(completed) // 5, timing_active=False, active_seconds=0.,
                          queries_current=0)
            if not result["completed"] and not state["block_due"]:
                rid, value, review = dp(conn, study, person, state)
                review._tick(time.time())
                s = review.state
                result.update(review_status=s["status"], timing_active=s["clock"] is not None,
                              active_seconds=s["seconds"], queries_current=s["queries"],
                              current_check_seconds=s["inspections"][s["pending"]]["seconds"] if s["pending"] is not None else 0.,
                              revisit_answers=review.revisitable())
                if s["checkpoint"] is not None:
                    result["packet"] = packet(conn, study, state["selected"], s["checkpoint"], s["pmf"])
                elif s["inspections"]:
                    result["history_packet"] = packet(conn, study, state["selected"], s["inspections"][-1]["checkpoint"], s["pmf"])
        return result

    def timing_event(study, state, payload):
        cursor, queue = state["cursor"], state["queue"]
        op = payload.operation
        if cursor >= len(queue):
            if op == "pause":
                return
            raise ValueError("All steps have been annotated")
        if op not in ("ready", "pause", "answer"):
            raise ValueError("This operation belongs to interactive review, not step timing")
        if op in ("ready", "answer") and str(cursor) in state["answers"]:
            raise ValueError("This step has already been annotated")
        tid, index = queue[cursor]
        now = time.time()
        tick(state, now)
        state["interface_version"] = payload.interface_version or "unspecified-client"
        if op == "ready":
            close_pause(state, now)
            state["clock"] = now
            record_event(state, "ready", now=now, **timing_position(state))
        elif op == "pause":
            reason = payload.reason or "manual_pause"
            pause_timing(state, now, reason)
            record_event(state, "pause" if reason == "manual_pause" else "interruption", now=now,
                         reason=reason, unconfirmed=False, **timing_position(state))
        elif op == "answer":
            if state["clock"] is None or payload.answer is None:
                raise ValueError("Start timing and choose before, at, after or uncertain")
            state["answers"][str(cursor)] = dict(ordinal=cursor, episode_id=tid, step_offset=index,
                answer="uncertain" if payload.answer == "unable" else payload.answer,
                original_response=payload.answer, active_seconds=state["seconds"], submitted_at=now,
                interface_version=state.get("interface_version", "unspecified-client"),
                timing_valid=not state["timing_unconfirmed"].get(str(cursor), False))
            record_event(state, "answer", now=now, **state["answers"][str(cursor)])
            target = next((i for i in range(cursor + 1, len(queue)) if str(i) not in state["answers"]), len(queue))
            state.update(cursor=target, seconds=0., clock=None, revision=state["revision"] + 1)
            if target < len(queue):
                pause_timing(state, now, "checkpoint_loading")

    def interactive_event(conn, study, person, state, payload):
        state["interface_version"] = payload.interface_version or state.get("interface_version", "unspecified-client")
        if payload.operation == "continue_block":
            if not state["block_due"]:
                raise ValueError("No block break is pending")
            state["block_due"] = False
            state["revision"] += 1
            record_event(state, "block_continue", interface_version=payload.interface_version)
            return
        if state["block_due"]:
            if payload.operation == "pause":
                return
            raise ValueError("Take the block break and select Continue before starting another trajectory")
        rid, value, review = dp(conn, study, person, state)
        op = payload.operation
        operation = "stop" if op == "abandon" else op
        checkpoint = review.state["checkpoint"]
        now = time.time()
        review.operate(operation, now=now, answer=payload.answer, target=payload.target,
                       reason=payload.reason, interface_version=state["interface_version"])
        record_event(state, operation, now=now, episode_id=state["selected"], checkpoint=checkpoint,
                     original_response=payload.answer, reason=payload.reason)
        save_dp(conn, rid, value, review)
        if op not in ("ready", "pause", "history"):
            state["revision"] += 1
            state["ordinal"] += 1
        if review.state["status"] in ("resolved", "unresolved"):
            completed = progress(conn, study, state)
            remaining = [tid for tid in state["trajectory_order"] if tid not in completed]
            if remaining:
                state["selected"] = remaining[0]
                state["block_due"] = len(completed) % 5 == 0
                if state["block_due"]:
                    record_event(state, "block_break", completed=len(completed))

    @router.get("/studies")
    def studies():
        with connect() as conn:
            return [dict(id=identifier, name=value["name"], participants=value["participants"],
                         protocol=value["protocol"], fold=value["fold"],
                         control_policy=value.get("control_policy"),
                         trajectory_count=len(value["trajectory_ids"]),
                         dataset={"evaluation_role": "formal_study" if value.get("configuration_version")
                                  else "external_study"})
                    for identifier, payload in conn.execute("SELECT id,payload FROM platform_studies")
                    for value in [json.loads(payload)]]

    @router.post("/studies")
    def create_study(payload: StudyInput):
        with lock, connect() as conn:
            try:
                trajectories = {tid: json.loads(raw) for tid, raw in conn.execute("SELECT id,payload FROM trajectories")}
                existing = [json.loads(raw) for (raw,) in conn.execute("SELECT payload FROM platform_studies")]
                value = validate_study(payload.model_dump(), trajectories, existing)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            identifier = uuid.uuid4().hex
            conn.execute("INSERT INTO platform_studies VALUES (?,?)", (identifier, json.dumps(value)))
        return {"id": identifier, "name": value["name"], "protocol": value["protocol"]}

    @router.get("/studies/{identifier}/current")
    def current(identifier: str, person: str = Header(alias=REVIEWER_HEADER)):
        with lock, connect() as conn:
            study, state = get(conn, identifier, person)
            rid = state["review_ids"].get(state["selected"]) if study["mode"] == "interactive" else None
            if rid:
                value = load(conn, "reviews", rid)
                review = OrderedReview(value["state"])
                if review.state["clock"] is not None:
                    review.interrupt(now=time.time(), reason="client_reload")
                    save_dp(conn, rid, value, review)
            result = present(conn, identifier, person, study, state)
            save(conn, identifier, person, state)
        return result

    @router.post("/studies/{identifier}/event")
    def event(identifier: str, payload: PlatformEvent, person: str = Header(alias=REVIEWER_HEADER)):
        with lock, connect() as conn:
            study, state = get(conn, identifier, person)
            cursor = state["cursor"] if study["mode"] == "random" else state["ordinal"]
            if payload.ordinal != cursor or payload.revision != state["revision"]:
                raise HTTPException(409, "Review changed; reload before submitting")
            try:
                if study["mode"] == "random":
                    timing_event(study, state, payload)
                elif len(progress(conn, study, state)) == len(study["trajectory_ids"]):
                    if payload.operation != "pause":
                        raise ValueError("Study has already ended")
                else:
                    interactive_event(conn, study, person, state, payload)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            result = present(conn, identifier, person, study, state)
            save(conn, identifier, person, state)
        return result

    @router.post("/studies/{identifier}/browsing")
    def browsing(identifier: str, payload: dict, person: str = Header(alias=REVIEWER_HEADER)):
        samples = [sample_model.model_validate(s).model_dump() for s in payload.get("samples", [])]
        with lock, connect() as conn:
            study, state = get(conn, identifier, person)
            if payload["episode_id"] not in study["trajectory_ids"]:
                raise HTTPException(422, "Browsing must refer to a trajectory in this study")
            if not any(b["batch_id"] == payload["batch_id"] for b in state["browsing"]):
                value = {**payload, "samples": samples}
                value.setdefault("interface_version", "unspecified-client")
                state["browsing"].append(value)
                if study["mode"] == "random":
                    record_event(state, "browsing", batch=value)
                if study["mode"] == "interactive":
                    rid = state["review_ids"].get(payload["episode_id"])
                    if rid:
                        review = load(conn, "reviews", rid)
                        review["browsing"].append(value)
                        conn.execute("UPDATE reviews SET payload=? WHERE id=?", (json.dumps(review), rid))
                save(conn, identifier, person, state)
        return {"saved": True}

    @router.get("/studies/{identifier}/interactive-roster")
    def roster(identifier: str, person: str = Header(alias=REVIEWER_HEADER)):
        with lock, connect() as conn:
            study, state = get(conn, identifier, person)
            if study["mode"] != "interactive":
                raise HTTPException(422, "Select an interactive study")
            rows = []
            completed = progress(conn, study, state)
            for order_number, tid in enumerate(state["trajectory_order"], 1):
                raw = load(conn, "trajectories", tid)
                rid = state["review_ids"].get(tid)
                s = load(conn, "reviews", rid)["state"] if rid else {}
                rows.append(dict(episode_id=tid, number=study["trajectory_ids"].index(tid) + 1,
                    presentation_number=order_number, can_open=not state["block_due"] and tid == state["selected"] and tid not in completed,
                    task_id=raw["task_id"], instruction=raw["instruction"],
                    step_count=len(raw["steps"]), status="completed" if tid in completed else "in_progress" if rid else "not_started",
                    queries=s.get("queries", 0), active_seconds=s.get("seconds", 0.)))
        return dict(rows=rows, completed=len(completed), total=len(rows), ordinal=state["ordinal"],
                    revision=state["revision"], block_break_due=state["block_due"])

    @router.post("/studies/{identifier}/interactive-open")
    def open_trajectory(identifier: str, payload: RosterOpen, person: str = Header(alias=REVIEWER_HEADER)):
        with lock, connect() as conn:
            study, state = get(conn, identifier, person)
            if study["mode"] != "interactive" or payload.episode_id not in study["trajectory_ids"]:
                raise HTTPException(422, "Select a trajectory in the interactive roster")
            if payload.ordinal != state["ordinal"] or payload.revision != state["revision"]:
                raise HTTPException(409, "Review changed; refresh the roster")
            if payload.episode_id in progress(conn, study, state):
                raise HTTPException(422, "This trajectory's review has already ended")
            if state["block_due"]:
                raise HTTPException(422, "Take the block break and select Continue before opening another trajectory")
            if payload.episode_id != state["selected"]:
                raise HTTPException(422, "Follow your assigned randomized trajectory order")
            old = state["review_ids"].get(state["selected"])
            if old:
                value = load(conn, "reviews", old)
                review = OrderedReview(value["state"])
                if review.state["status"] not in ("resolved", "unresolved"):
                    review.operate("pause", now=time.time())
                    save_dp(conn, old, value, review)
            state.update(selected=payload.episode_id)
            result = present(conn, identifier, person, study, state)
            save(conn, identifier, person, state)
        return result

    @router.get("/studies/{identifier}/export")
    def export(identifier: str):
        with lock, connect() as conn:
            study = load(conn, "platform_studies", identifier)
            study["episodes"] = [{"id": tid, **load(conn, "trajectories", tid)} for tid in study["trajectory_ids"]]
            for episode in study["episodes"]:
                if episode.get('duplicate_group_id') is None:
                    episode['duplicate_group_id'] = (study.get('allocation') or {}).get('duplicate_groups', {}).get(episode['id'])
            sessions = {person: json.loads(payload) for person, payload in conn.execute(
                "SELECT reviewer,payload FROM platform_sessions WHERE study=?", (identifier,))}
            for state in sessions.values():
                state["reviews"] = {tid: load(conn, "reviews", rid) for tid, rid in state["review_ids"].items()}
            reviews = []
            if study["mode"] == "interactive":
                for person, state in sessions.items():
                    records = []
                    for tid, value in state["reviews"].items():
                        s = value["state"]
                        records.append(dict(episode_id=tid, task_id=value["trajectory"]["task_id"],
                            status=s["status"], submitted_step_offset=s["submitted"], queries=s["queries"],
                            active_seconds=s["seconds"], history_seconds=s["history_seconds"], reason=s["reason"],
                            inspections=s["inspections"], events=s["events"], active_answers=s["active_answers"],
                            interface_version=s.get("interface_version"),
                            technical_interruption=s.get("technical_interruption", False),
                            **arm_of(study, person, tid),
                            prior_identity=value.get("prior_identity"), cost_identity=study.get("frozen_inputs", {}).get("cost_identity"),
                            browsing_batches=value["browsing"]))
                    reviews.append(dict(participant=person, presentation_order=state["trajectory_order"], sessions=records))
        return JSONResponse(dict(export_schema=EXPORT_SCHEMA, study=study, sessions=sessions, reviews=reviews),
            headers={"Content-Disposition": f'attachment; filename="study-{identifier}.json"'})

    app.include_router(router)
