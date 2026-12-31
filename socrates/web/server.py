"""The local review service and its public state.

The app stores trajectories, reviews and sessions in a runtime SQLite file and
serves screenshots from a read-only media directory. A review is created from a
final probability vector and a cost vector, supplied by the caller or produced by
the configured local prior and cost estimator. The public state carries the
checkpoint, interval, budget and timing; the selection rule stays server-side."""

import argparse
import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from ..core.actions import action_fields
from ..core.contracts import Trajectory, feature_steps, media_path
from ..core.coordinates import image_dimensions
from ..core.trajectory import normalize_task_record
from ..modules.cost import ReviewerCostModel, trajectory_features
from ..modules.probability import FrozenQwen, infer, normalize
from ..runtime.review import OrderedReview
from .platform import install_platform


class Start(BaseModel):
    model_config = ConfigDict(extra="forbid")
    trajectory_id: str
    reviewer_id: str = Field(min_length=1)
    pmf: list[FiniteFloat] | None = None
    costs: list[FiniteFloat] | None = None
    query_budget: int = Field(default=8, ge=1)
    seconds_budget: FiniteFloat | None = Field(default=None, ge=0)
    show_guidance: bool = True
    policy: Literal["dp", "probability", "midpoint", "scan"] = "dp"


class RecordedTask(BaseModel):
    model_config = ConfigDict(extra="forbid")
    record: dict
    framework: str | None = None


class BrowseSample(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["wheel", "scroll", "dwell", "flush"]
    started_at_ms: FiniteFloat
    ended_at_ms: FiniteFloat
    duration_ms: FiniteFloat = Field(ge=0)
    scroll_active_ms: FiniteFloat = Field(ge=0)
    scroll_distance_px: FiniteFloat = Field(ge=0)
    scroll_from_px: FiniteFloat
    scroll_to_px: FiniteFloat
    viewport_width_px: FiniteFloat = Field(gt=0)
    visible_step_indices: list[int]
    center_step_index: int | None
    context_view: bool
    wheel_delta_x: FiniteFloat
    wheel_delta_y: FiniteFloat
    wheel_delta_mode: int


class Event(BaseModel):
    model_config = ConfigDict(extra="forbid")
    revision: int
    operation: Literal["ready", "pause", "history", "answer", "revisit", "missing", "stop", "browse"]
    answer: Literal["before", "at", "after", "uncertain"] | None = None
    target: int | None = None
    interface_version: str | None = None
    reason: str | None = None
    scroll_pixels: FiniteFloat | None = None
    wheel_delta: FiniteFloat | None = None
    samples: list[BrowseSample] = Field(default_factory=list, max_length=256)


def create_app(runtime_dir, media_dir, *, model_path=None, cost_path=None, web_dir=None, code_registry_path=None):
    root, media = Path(runtime_dir).resolve(), Path(media_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    db = root / "reviews.sqlite3"
    lock, inference_lock = threading.RLock(), threading.Lock()
    models = {}

    def connect():
        conn = sqlite3.connect(db)
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    with connect() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS trajectories(id TEXT PRIMARY KEY, payload TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS reviews(id TEXT PRIMARY KEY, revision INTEGER NOT NULL, payload TEXT NOT NULL);
        """)
        for identifier, revision, payload in conn.execute("SELECT id, revision, payload FROM reviews").fetchall():
            value = json.loads(payload)
            if value["state"]["clock"] is not None:
                review = OrderedReview(value["state"])
                review.interrupt(now=time.time(), reason="server_restart")
                value["state"] = review.snapshot()
                conn.execute("UPDATE reviews SET revision=?, payload=? WHERE id=?",
                             (revision + 1, json.dumps(value), identifier))

    app = FastAPI(title="SOCRATES Review Service", version="1.0.0")

    def load(conn, table, identifier):
        row = conn.execute(f"SELECT payload FROM {table} WHERE id=?", (identifier,)).fetchone()
        if not row:
            raise HTTPException(404, "Not found")
        return json.loads(row[0])

    def display_steps(trajectory):
        steps = []
        for step in trajectory["steps"]:
            row = dict(step)
            image = media_path(media, row["pre_screenshot"]) if row.get("pre_screenshot") else None
            f = action_fields(row["action"], image_size=image_dimensions(image))
            row["tap"] = {"x": f["action_x"], "y": f["action_y"]} if f.get("action_type") == "tap" and f.get("action_x") is not None else None
            if row["tap"]:
                row["action"] = {**row["action"], "tap_position_normalized": row["tap"]}
            row.pop("cost_features", None)
            row.pop("agent_signals", None)
            row.pop("dependency_steps", None)
            steps.append(row)
        return steps

    def response(identifier, revision, value):
        review = OrderedReview(json.loads(json.dumps(value["state"])))
        review._tick(time.time())
        state = review.snapshot()
        trajectory = value["trajectory"]
        steps = display_steps(trajectory)
        checkpoint = state["checkpoint"]
        summary = None
        if value["show_guidance"] and checkpoint is not None:
            def stats(p):
                return {"maximum": max(p, default=0.), "cumulative": sum(p), "average": sum(p) / len(p) if p else 0.}
            summary = {"before": stats(state["pmf"][:checkpoint]), "after": stats(state["pmf"][checkpoint + 1:])}
        public_state = {key: state[key] for key in ("status", "reason", "checkpoint", "interval", "queries",
                        "query_budget", "seconds", "seconds_budget", "clock", "submitted", "pending")}
        check_seconds = state["inspections"][state["pending"]]["seconds"] if state["pending"] is not None else 0.
        return dict(id=identifier, revision=revision, reviewer_id=value["reviewer_id"],
                    review_group=trajectory.get("review_group"),
                    instruction=trajectory["instruction"], task_id=trajectory["task_id"], steps=steps,
                    **{key: trajectory.get(key) for key in ("task_family", "environment_version",
                       "agent_configuration", "evaluator_outcome")},
                    state=public_state, summary=summary,
                    pmf=state["pmf"] if value["show_guidance"] else None,
                    revisitable=review.revisitable(), current_check_seconds=check_seconds)

    @app.get("/api/health")
    def health():
        return {"status": "ok"}

    @app.get("/api/platform")
    def platform():
        return {"mode": "review", "review": True, "external_trajectories": True,
                "device_execution": False, "agent_recovery": False, "administration": False,
                "probability_model_configured": bool(model_path), "cost_model_configured": bool(cost_path)}

    @app.get("/api/trajectories")
    def trajectories():
        with connect() as conn:
            return [{"id": identifier, "task_id": (value := json.loads(payload))["task_id"],
                     "review_group": value.get("review_group"),
                     "instruction": value["instruction"], "steps": len(value["steps"])}
                    for identifier, payload in conn.execute("SELECT id,payload FROM trajectories")]

    @app.post("/api/trajectories")
    def add_trajectory(trajectory: Trajectory):
        try:
            feature_steps(trajectory, media)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        identifier = uuid.uuid4().hex
        with lock, connect() as conn:
            conn.execute("INSERT INTO trajectories VALUES (?,?)", (identifier, trajectory.model_dump_json()))
        return {"id": identifier}

    @app.get("/api/trajectories/{identifier}")
    def trajectory(identifier: str):
        with connect() as conn:
            return load(conn, "trajectories", identifier)

    @app.post("/api/trajectory-records")
    def add_task_record(payload: RecordedTask):
        try:
            trajectory = normalize_task_record(payload.record, framework=payload.framework)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return add_trajectory(trajectory)

    @app.get("/api/reviews")
    def reviews():
        with connect() as conn:
            return [{"id": identifier, "task_id": (value := json.loads(payload))["trajectory"]["task_id"],
                     "review_group": value["trajectory"].get("review_group"),
                     "reviewer_id": value["reviewer_id"], "status": value["state"]["status"]}
                    for identifier, payload in conn.execute("SELECT id,payload FROM reviews")]

    def create_review(payload: Start, target_conn=None):
        with connect() as conn:
            raw = load(conn, "trajectories", payload.trajectory_id)
        trajectory = Trajectory.model_validate(raw)
        try:
            with inference_lock:
                if payload.pmf is None:
                    if not model_path:
                        raise ValueError("No probability model configured: supply a final PMF or --model-path")
                    if "prior" not in models:
                        models["prior"] = FrozenQwen(model_path, code_registry_path=code_registry_path)
                    prior_result = infer(models["prior"], trajectory, media)
                    pmf = prior_result["pmf"]
                else:
                    prior_result, pmf = {"source": "caller_final_prior"}, normalize(payload.pmf)
                if payload.costs is None:
                    if not cost_path:
                        raise ValueError("No fitted cost model configured: supply costs or --cost-path")
                    if "cost" not in models:
                        models["cost"] = ReviewerCostModel.load(cost_path)
                    features = trajectory_features(feature_steps(trajectory, media), instruction=trajectory.instruction)
                    costs = models["cost"].predict_many(features, payload.reviewer_id)
                else:
                    costs = list(payload.costs)
            if len(pmf) != len(trajectory.steps) or len(costs) != len(trajectory.steps):
                raise ValueError("One probability and one cost are required per action")
            review = OrderedReview.create(pmf, costs, query_budget=payload.query_budget,
                                          seconds_budget=payload.seconds_budget, policy=payload.policy)
        except (ValueError, FileNotFoundError, ImportError) as exc:
            raise HTTPException(422, str(exc)) from exc
        identifier = uuid.uuid4().hex
        value = dict(trajectory=raw, reviewer_id=payload.reviewer_id, show_guidance=payload.show_guidance,
                     policy_name=payload.policy, prior_identity=prior_result, state=review.snapshot(), browsing=[])
        if target_conn is None:
            with lock, connect() as conn:
                conn.execute("INSERT INTO reviews VALUES (?,?,?)", (identifier, 0, json.dumps(value)))
        else:
            target_conn.execute("INSERT INTO reviews VALUES (?,?,?)", (identifier, 0, json.dumps(value)))
        return response(identifier, 0, value)

    @app.post("/api/reviews")
    def start(payload: Start):
        return create_review(payload)

    @app.get("/api/reviews/{identifier}")
    def current(identifier: str):
        with connect() as conn:
            value = load(conn, "reviews", identifier)
            revision = conn.execute("SELECT revision FROM reviews WHERE id=?", (identifier,)).fetchone()[0]
        return response(identifier, revision, value)

    @app.post("/api/reviews/{identifier}/events")
    def event(identifier: str, payload: Event):
        with lock, connect() as conn:
            value = load(conn, "reviews", identifier)
            revision = conn.execute("SELECT revision FROM reviews WHERE id=?", (identifier,)).fetchone()[0]
            if revision != payload.revision:
                raise HTTPException(409, "Review changed; reload before submitting")
            review = OrderedReview(value["state"])
            now = time.time()
            try:
                if payload.operation == "browse":
                    if review.state["clock"] is None or review.state["status"] in ("resolved", "unresolved"):
                        raise ValueError("Browsing is recorded only during active review time")
                    review._tick(now)
                    value["browsing"].append(dict(at=now, checkpoint=review.state["checkpoint"],
                                                 scroll_pixels=payload.scroll_pixels, wheel_delta=payload.wheel_delta,
                                                 samples=[sample.model_dump() for sample in payload.samples]))
                else:
                    review.operate(payload.operation, now=now, answer=payload.answer, target=payload.target,
                                   reason=payload.reason, interface_version=payload.interface_version)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            value["state"] = review.snapshot()
            conn.execute("UPDATE reviews SET revision=?,payload=? WHERE id=?", (revision + 1, json.dumps(value), identifier))
        return response(identifier, revision + 1, value)

    @app.get("/api/reviews/{identifier}/export")
    def export(identifier: str):
        with connect() as conn:
            value = load(conn, "reviews", identifier)
        return value

    @app.post("/api/reviews/{identifier}/pause")
    def pause_on_exit(identifier: str):
        with lock, connect() as conn:
            value = load(conn, "reviews", identifier)
            review = OrderedReview(value["state"])
            if review.state["clock"] is not None and review.state["status"] not in ("resolved", "unresolved"):
                review.operate("pause", now=time.time(), reason="page_exit")
                value["state"] = review.snapshot()
                conn.execute("UPDATE reviews SET revision=revision+1,payload=? WHERE id=?",
                             (json.dumps(value), identifier))
        return {"paused": True}

    @app.get("/api/media")
    def image(path: str):
        try:
            return FileResponse(media_path(media, path))
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc

    install_platform(app, connect, lock, load,
                     lambda payload, conn: create_review(Start(**payload), conn), display_steps, BrowseSample)

    built = Path(web_dir) if web_dir else Path(__file__).resolve().parents[2] / "web" / "dist"

    @app.api_route("/api/{unsupported:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
    def unavailable(unsupported: str):
        raise HTTPException(501, "This endpoint is not part of the SOCRATES review service")

    if built.is_dir():
        @app.get("/monitor")
        def monitor():
            return FileResponse(built / "index.html")
        app.mount("/", StaticFiles(directory=built, html=True), name="ui")
    return app


def main():
    parser = argparse.ArgumentParser(description="Local SOCRATES review service. Build UI first: cd web && npm ci && npm run build. API schema: /docs")
    parser.add_argument("--runtime-dir", required=True, help="Local writable session directory")
    parser.add_argument("--media-dir", required=True, help="Local read-only screenshot directory")
    parser.add_argument("--model-path", help="Optional local unmodified base vision-language model directory")
    parser.add_argument("--code-registry", help="Optional local single-token action-code registry")
    parser.add_argument("--cost-path", help="Optional local .cbm cost model with its .json feature contract")
    parser.add_argument("--web-dir", help="Built frontend directory; defaults to this checkout's web/dist")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()
    import uvicorn
    uvicorn.run(create_app(args.runtime_dir, args.media_dir, model_path=args.model_path,
                           cost_path=args.cost_path, web_dir=args.web_dir, code_registry_path=args.code_registry),
                host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
