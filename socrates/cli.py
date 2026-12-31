"""Command-line entry points for prior inference, cost fitting, and evaluation.

Each subcommand runs one stage against caller-supplied local files: building the
action-code registry, running prior inference, sweeping the autonomous
investigation baseline, fitting the cost estimator, evaluating cold-start
prediction, and writing a local provenance manifest. Model weights and datasets
are read from the local paths the caller declares."""

import argparse
import json
from pathlib import Path

from .core.contracts import Trajectory
from .modules.agentic import AGENT_PROTOCOL, EVIDENCE_REGIMES, MATCHED_BUDGET, Investigation, grid, investigate
from .modules.cost import ReviewerCostModel
from .modules.cost.training import TrainingConfig
from .modules.probability import FrozenQwen, infer
from .modules.probability.registry import StepCodeRegistry


def fit():
    parser = argparse.ArgumentParser(description="Fit reviewer-aware CatBoost cost model on caller-selected training samples.")
    parser.add_argument("--samples", required=True, help="Local JSON timings: task_id, episode_id, zero-based step_index, reviewer_id, cost_seconds; features required without --trajectories")
    parser.add_argument("--trajectories", help="Local JSON object mapping episode IDs to normalized trajectories")
    parser.add_argument("--media-dir", help="Screenshot directory required with --trajectories")
    parser.add_argument("--training-task", action="append", required=True, help="Allowed training task ID; repeat for each task")
    parser.add_argument("--training-mode", choices=('fixed', 'grouped_cv'), default='fixed')
    parser.add_argument("--cv-folds", type=int, default=3, help="Task-grouped folds within the training partition")
    parser.add_argument("--selection-seed", type=int, default=17)
    parser.add_argument("--candidates", type=Path, help="Local JSON candidate list: name, settings, features (full or compact)")
    parser.add_argument("--settings", type=Path, help="Local JSON CatBoost settings, shared by both training modes")
    parser.add_argument("--output", required=True, help="Output .cbm path (plus .json contract)")
    args = parser.parse_args()
    if bool(args.trajectories) != bool(args.media_dir):
        parser.error('--trajectories and --media-dir must be supplied together')
    training = TrainingConfig(mode=args.training_mode, folds=args.cv_folds, seed=args.selection_seed,
                              candidates=json.loads(args.candidates.read_text(encoding='utf-8')) if args.candidates else None)
    settings = json.loads(args.settings.read_text(encoding='utf-8')) if args.settings else None
    samples = json.loads(Path(args.samples).read_text(encoding="utf-8"))
    if args.trajectories:
        episodes = json.loads(Path(args.trajectories).read_text(encoding="utf-8"))
        model = ReviewerCostModel.fit_trajectories(episodes, samples, media_dir=args.media_dir,
                                                  training_task_ids=args.training_task, settings=settings, training=training)
    else:
        model = ReviewerCostModel.fit(samples, training_task_ids=args.training_task, settings=settings, training=training)
    model.save(args.output)


def coldstart():
    parser = argparse.ArgumentParser(description="Leave-one-group-out cost prediction for unseen reviewers or applications.")
    parser.add_argument("--samples", required=True, help="Local JSON timings with features: task_id, episode_id, zero-based step_index, reviewer_id, cost_seconds")
    parser.add_argument("--training-task", action="append", required=True, help="Allowed task ID; repeat for each task")
    parser.add_argument("--group", choices=('reviewer', 'application'), default='reviewer')
    parser.add_argument("--settings", type=Path, help="Local JSON CatBoost settings")
    parser.add_argument("--output", required=True, help="Output JSON path")
    args = parser.parse_args()
    from .analysis.coldstart import cold_start_evaluation
    samples = json.loads(Path(args.samples).read_text(encoding="utf-8"))
    settings = json.loads(args.settings.read_text(encoding="utf-8")) if args.settings else None
    result = cold_start_evaluation(samples, training_task_ids=args.training_task, group=args.group, settings=settings)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


def backend_options(parser, path):
    if not path:
        return {}
    options = json.loads(path.read_text(encoding="utf-8"))
    if not options.get('model_name'):
        parser.error('--backend must declare model_name for the local model being run')
    return dict(model_name=options['model_name'],
                **{k: options[k] for k in ('processor_options', 'context_limit') if k in options})


def prior():
    parser = argparse.ArgumentParser(description="Run MTransition root-position probability inference.")
    parser.add_argument("--trajectory", help="Local normalized trajectory JSON for one episode")
    parser.add_argument("--episodes", help="Local JSON object mapping episode IDs to normalized trajectories")
    parser.add_argument("--media-dir", required=True)
    parser.add_argument("--model-path", required=True, help="Local unmodified base model directory")
    parser.add_argument("--code-registry", required=True, help="Local single-token action-code registry JSON")
    parser.add_argument("--backend", type=Path, help="Optional JSON specifying model_name, processor_options, and context_limit")
    parser.add_argument("--output", required=True, help="Output JSON path")
    args = parser.parse_args()
    if bool(args.trajectory) == bool(args.episodes):
        parser.error('Provide exactly one of --trajectory or --episodes')
    options = backend_options(parser, args.backend)
    backend = FrozenQwen(args.model_path, code_registry_path=args.code_registry, **options)
    if args.trajectory:
        trajectory = Trajectory.model_validate_json(Path(args.trajectory).read_text(encoding="utf-8"))
        result = infer(backend, trajectory, args.media_dir)
    else:
        from .core.host import host_environment
        episodes = {key: Trajectory.model_validate(value) for key, value in
                    json.loads(Path(args.episodes).read_text(encoding="utf-8")).items()}
        result = dict(episodes=len(episodes), host=host_environment(),
                      runs={key: infer(backend, trajectory, args.media_dir)
                            for key, trajectory in episodes.items()})
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


def agent():
    parser = argparse.ArgumentParser(description="Run the autonomous-investigation baseline over an evidence-by-budget grid.")
    parser.add_argument("--trajectory", help="Local normalized trajectory JSON for one episode")
    parser.add_argument("--episodes", help="Local JSON object mapping episode IDs to normalized trajectories")
    parser.add_argument("--media-dir", required=True)
    parser.add_argument("--model-path", required=True, help="Local unmodified base model directory")
    parser.add_argument("--code-registry", required=True, help="Local single-token action-code registry JSON")
    parser.add_argument("--backend", type=Path, help="Optional JSON specifying model_name, processor_options, and context_limit")
    parser.add_argument("--evidence", action="append", choices=EVIDENCE_REGIMES, help="Repeat to sweep; defaults to both regimes")
    parser.add_argument("--tool-budget", action="append", help="Positive integer or 'matched'; repeat to sweep, defaults to the full grid")
    parser.add_argument("--output", required=True, help="Output JSON path")
    args = parser.parse_args()
    if bool(args.trajectory) == bool(args.episodes):
        parser.error('Provide exactly one of --trajectory or --episodes')
    from .core.host import host_environment
    if args.trajectory:
        trajectory = Trajectory.model_validate_json(Path(args.trajectory).read_text(encoding="utf-8"))
        episodes = {trajectory.episode_id or trajectory.task_id: trajectory}
    else:
        episodes = {key: Trajectory.model_validate(value) for key, value in
                    json.loads(Path(args.episodes).read_text(encoding="utf-8")).items()}
    budgets = [int(value) if value != MATCHED_BUDGET else value for value in args.tool_budget] if args.tool_budget else None
    try:
        cells = ([Investigation(regime, budget) for regime in (args.evidence or EVIDENCE_REGIMES) for budget in budgets]
                 if budgets else grid(evidence=args.evidence or EVIDENCE_REGIMES))
    except ValueError as exc:
        parser.error(str(exc))
    backend = FrozenQwen(args.model_path, code_registry_path=args.code_registry,
                         **backend_options(parser, args.backend))
    runs = {cell.arm: {} for cell in cells}
    for key, trajectory in episodes.items():
        for cell in cells:
            runs[cell.arm][key] = investigate(backend, trajectory, args.media_dir, config=cell)
    value = dict(protocol=AGENT_PROTOCOL, arms=[cell.arm for cell in cells], episodes=len(episodes),
                 runs=runs, host=host_environment())
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def reproduce():
    parser = argparse.ArgumentParser(description="Write a local provenance manifest binding code, prompts, protocol constants, and caller-supplied inputs.")
    parser.add_argument("--output", required=True, type=Path, help="Output manifest JSON path")
    parser.add_argument("--code-registry", type=Path, help="Local single-token registry JSON")
    parser.add_argument("--cost-model", type=Path, help="Local fitted .cbm model; its .json contract is bound alongside")
    parser.add_argument("--study-manifest", type=Path, help="Local study allocation and runtime inputs JSON")
    parser.add_argument("--case-artifacts", type=Path, help="Local screenshot or trajectory directory")
    parser.add_argument("--offline-input", type=Path, help="Local offline evaluation input JSON")
    parser.add_argument("--cost-predictions", type=Path, help="Local cost predictions JSON")
    parser.add_argument("--interactive-export", type=Path, help="Local interactive study export JSON")
    parser.add_argument("--root-references", type=Path, help="Local verified root references JSON")
    parser.add_argument("--annotations", type=Path, help="Local dual-annotator reference labels JSON")
    parser.add_argument("--backgrounds", type=Path, help="Local participant background records JSON")
    parser.add_argument("--cost-samples", type=Path, help="Local timings JSON for cold-start evaluation")
    parser.add_argument("--cost-settings", type=Path, help="Local CatBoost settings JSON used for cold-start runs")
    parser.add_argument("--agentic-runs", type=Path, help="Local socrates-agent output covering the trajectory pool")
    parser.add_argument("--repository-root", type=Path, help="Repository whose commit and working-tree state are recorded")
    args = parser.parse_args()
    from .analysis.reproducibility import manifest
    artifacts = dict(code_registry=args.code_registry, cost_model=args.cost_model,
                     study_manifest=args.study_manifest, case_artifacts=args.case_artifacts)
    inputs = dict(offline_input=args.offline_input, cost_predictions=args.cost_predictions,
                  interactive_export=args.interactive_export, root_references=args.root_references,
                  annotations=args.annotations, backgrounds=args.backgrounds, cost_samples=args.cost_samples,
                  cost_settings=args.cost_settings, agentic_runs=args.agentic_runs)
    sources = [p for p in (*artifacts.values(), *inputs.values()) if p is not None]
    if args.output.resolve() in {p.resolve() for p in sources}:
        parser.error('--output must not overwrite a bound input')
    value = manifest(artifacts=artifacts, evaluation_inputs=inputs, repository_root=args.repository_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def registry():
    parser = argparse.ArgumentParser(description="Build a deterministic single-token action-code registry from a local model tokenizer.")
    parser.add_argument('--model-path', required=True, help='Local model directory')
    parser.add_argument('--output', required=True, help='Output code-registry JSON path')
    args = parser.parse_args()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    StepCodeRegistry.from_tokenizer(tokenizer).save(args.output)
