"""Checkpoint evidence features read from one recorded step.

The channels are the visual and structural change, the interface structure, the
checker conditions, the agent signals and the lexical content of the action. Each
channel declares its own availability, the features of an unavailable channel are
cleared before every input, and the measurement definitions travel with the
fitted model."""

import math
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from ...core.numbers import finite

from .repetition import FEATURES as REPETITION_FEATURES, DEFINITIONS as REPETITION_DEFINITIONS
from .regions import FEATURES as REGION_FEATURES

EVIDENCE_FEATURES = (
    "visual_delta", "structural_delta", "checker_complexity", "agent_context",
    "interface_density", "semantic_ambiguity", "context_depth", "context_span",
    "checker_condition_count", "checker_target_count", "agent_confidence",
    "agent_candidate_count", "agent_retry_count", "layout_edge_density",
    "layout_occupied_fraction", "layout_entropy", "tap_region_edge_density",
    "same_screen_action_count", "related_history_count", "related_history_span",
    "preceding_unchanged_run", "target_unspecified", "task_action_token_overlap",
    *REPETITION_FEATURES, *REGION_FEATURES,
)
CHANNELS = {
    "visual_available": ("visual_delta", *REPETITION_FEATURES,
                         *(n for n in REGION_FEATURES if not n.startswith('instruction_'))),
    "structural_available": ("structural_delta",),
    "checker_available": ("checker_complexity", "checker_condition_count", "checker_target_count"),
    "agent_context_available": ("agent_context",),
}
FEATURE_DEFINITIONS = {
    "visual_delta": "Mean absolute RGB difference at 64x64, divided by 255",
    "structural_delta": "Multiset Jaccard distance of UI identity, labels, bounds, hierarchy and state",
    "interface_density": "log1p(UI element count)/log1p(100), capped at one",
    "semantic_ambiguity": "Duplicate nonempty UI label fraction; lexical ambiguity proxy",
    "checker_complexity": "log1p(condition count + distinct target count + predicate token count)/log1p(100), capped at one",
    "agent_context": "Number of distinct previous steps explicitly supplied in agent context",
    "context_depth": "Longest explicitly recorded dependency chain; unknown ancestors remain missing",
    "context_span": "Distance to the earliest transitively recorded dependency",
    "related_history_span": "Lexical or same-screen target match span; not measured dependency depth",
    "layout_features": "128x128 grayscale, edge threshold 0.08, 8x8 tiles, 32 brightness bins",
    "history_features": "Prefix counts and complete recorded execution cycles; no human answers, timings or root labels",
    "target_unspecified": "No recorded action-object text or click coordinates; lexical proxy only",
    "task_action_token_overlap": "Task/action-object token intersection divided by action-object tokens; missing without task or object text",
    "region_features": "Canny 50/150, 3x7 morphological close and connected components; visual proxies, not OCR or UI widgets",
    "availability": "Explicit unavailable channels are cleared before every training and prediction input; observed zero remains available",
    **REPETITION_DEFINITIONS,
}
STOP = set("a an the is to of in on for and or at by with please this that it my me your".split())


class FeatureValues:
    def __init__(self, values):
        self.values = values

    def to_dict(self):
        return dict(self.values)


def apply_availability(features, flags=None):
    values = dict(features)
    flags = features if flags is None else flags
    for flag, names in CHANNELS.items():
        if flags.get(flag) is False:
            for name in names:
                values[name] = None
    return values




def tokens(text):
    return set(re.findall(r"\w+", str(text).casefold())) - STOP


def image_array(reference, cache, *, size=(128, 128), grayscale=False):
    if not reference or not Path(reference).is_file():
        return None
    key = (str(reference), size, grayscale)
    if key not in cache:
        with Image.open(reference) as image:
            cache[key] = (image.size, np.asarray(image.convert("L" if grayscale else "RGB").resize(size), dtype=float)/255.)
    return cache[key]


def ui_nodes(elements, path=()):
    if not isinstance(elements, list):
        return []
    result = []
    for element in elements:
        if not isinstance(element, dict):
            continue
        kind = str(element.get("class") or element.get("class_name") or element.get("role") or "")
        label = str(element.get("text") or element.get("content_description") or element.get("label") or "").strip().casefold()
        identity = str(element.get("resource_id") or element.get("id") or "")
        bounds = json.dumps(element.get("bounds", element.get("bbox", {
            key: element[key] for key in ("x", "y", "width", "height") if key in element})),
            sort_keys=True, separators=(",", ":"))
        state = tuple((key, str(element[key])) for key in ("clickable", "enabled", "checked", "selected") if key in element)
        result.append(((path, kind, identity, label, bounds, state), label))
        result.extend(ui_nodes(element.get("children"), (*path, (kind, identity))))
    return result


def action_information(action):
    kind, words = "", set()
    value = action
    while isinstance(value, dict):
        candidate = value.get("action_type") or value.get("type") or value.get("action")
        if isinstance(candidate, str):
            kind = candidate.casefold()
        args = value.get("arguments") or value.get("action_args") or value.get("params") or {}
        for source in (value, args if isinstance(args, dict) else {}):
            for key in ("text", "target", "label", "element_text", "app", "app_name", "package_name"):
                if isinstance(source.get(key), str):
                    words.update(tokens(source[key]))
        value = value.get("raw")
    return kind, words


def review_cost_features_from_step(step, *, ordinal=0, total_steps=1, compute_missing_visual=True,
                                  history=(), cache=None, point=None, instruction=None):
    cache = {} if cache is None else cache
    recorded = step.get("cost_features") or {}
    values = {key: finite(recorded.get(key, step.get(key))) for key in EVIDENCE_FEATURES}
    pre_ref = step.get("pre_screenshot") or step.get("screenshot_before")
    post_ref = step.get("post_screenshot") or step.get("screenshot_after")
    pre = image_array(pre_ref, cache) if compute_missing_visual else None
    post = image_array(post_ref, cache) if compute_missing_visual else None
    if values["visual_delta"] is None and pre is not None and post is not None and pre[0] == post[0]:
        a = image_array(pre_ref, cache, size=(64, 64), grayscale=False)[1]
        b = image_array(post_ref, cache, size=(64, 64), grayscale=False)[1]
        values["visual_delta"] = float(np.abs(a-b).mean())
    raw_pre, raw_post = step.get("ui_elements_pre"), step.get("ui_elements_post")
    nodes_pre, nodes_post = ui_nodes(raw_pre), ui_nodes(raw_post)
    if isinstance(raw_pre, list) and isinstance(raw_post, list) and values["structural_delta"] is None:
        a, b = Counter(node[0] for node in nodes_pre), Counter(node[0] for node in nodes_post)
        values["structural_delta"] = 1-sum((a & b).values())/max(sum((a | b).values()), 1) if a or b else 0.
    if isinstance(raw_pre, list) or isinstance(raw_post, list):
        if values["interface_density"] is None:
            values["interface_density"] = min(math.log1p(max(len(nodes_pre), len(nodes_post)))/math.log1p(100), 1.)
        labels = [label for _, label in nodes_pre if label]
        if isinstance(raw_pre, list) and values["semantic_ambiguity"] is None:
            values["semantic_ambiguity"] = (len(labels)-len(set(labels)))/len(labels) if labels else (0. if not nodes_pre else None)
    checker = step.get("checker_evidence")
    if isinstance(checker, dict):
        if checker.get("available") is False:
            for key in CHANNELS["checker_available"]:
                values[key] = None
        elif isinstance(checker.get("conditions"), list):
            conditions = checker["conditions"]
            targets = {c.get("target") for c in conditions if isinstance(c, dict) and c.get("target")}
            token_count = sum(len(tokens(c.get("predicate", ""))) for c in conditions if isinstance(c, dict))
            derived = dict(checker_condition_count=len(conditions), checker_target_count=len(targets),
                           checker_complexity=min(math.log1p(len(conditions)+len(targets)+token_count)/math.log1p(100), 1.))
            for key, value in derived.items():
                if values[key] is None:
                    values[key] = float(value)
    agent = step.get("agent_signals")
    if isinstance(agent, dict):
        if agent.get("available") is False:
            for key in ("agent_context", "agent_confidence", "agent_candidate_count", "agent_retry_count"):
                values[key] = None
        else:
            for name, key in (("agent_confidence", "action_confidence"), ("agent_candidate_count", "candidate_count"), ("agent_retry_count", "retry_count")):
                if values[name] is None:
                    values[name] = finite(agent.get(key))
            if isinstance(agent.get("context_steps"), list):
                if any(not isinstance(i, int) or isinstance(i, bool) or i < 0 or i >= ordinal for i in agent["context_steps"]):
                    raise ValueError("Agent context must reference previous zero-based steps")
                if values["agent_context"] is None:
                    values["agent_context"] = float(len(set(agent["context_steps"])))
    dependencies = step.get("dependency_steps")
    ancestors = None
    if dependencies is not None:
        if any(not isinstance(i, int) or isinstance(i, bool) or i < 0 or i >= ordinal for i in dependencies):
            raise ValueError("Dependencies must reference previous zero-based steps")
        known = all(history[i]["dependency_depth"] is not None for i in dependencies)
        depth = max((history[i]["dependency_depth"]+1 for i in dependencies), default=0) if known else None
        ancestors = set(dependencies)
        for i in dependencies:
            if history[i]["ancestors"] is None:
                ancestors = None
                break
            ancestors.update(history[i]["ancestors"])
        if values["context_depth"] is None:
            values["context_depth"] = depth
        if values["context_span"] is None and ancestors is not None:
            values["context_span"] = float(ordinal-min(ancestors)) if ancestors else 0.
    if pre is not None:
        gray = image_array(pre_ref, cache, grayscale=True)[1]
        edges = np.maximum(np.abs(np.diff(gray, axis=1, prepend=gray[:, :1])),
                           np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))) > .08
        hist = np.histogram(gray, bins=32, range=(0, 1))[0].astype(float)
        p = hist[hist > 0]/hist.sum()
        layout = dict(layout_edge_density=float(edges.mean()),
                      layout_occupied_fraction=float((edges.reshape(8, 16, 8, 16).mean(axis=(1, 3)) > .02).mean()),
                      layout_entropy=float(-(p*np.log2(p)).sum()/5))
        if point is not None:
            x, y = int(point[0]*127), int(point[1]*127)
            layout["tap_region_edge_density"] = float(edges[max(0,y-10):min(128,y+11), max(0,x-10):min(128,x+11)].mean())
        for key, value in layout.items():
            if values[key] is None:
                values[key] = value
    kind, entities = action_information(step.get("action") or step.get("action_json") or {})
    if values['target_unspecified'] is None and kind in ('tap', 'click', 'input_text', 'type', 'text'):
        values['target_unspecified'] = float(point is None and not entities)
    if values['task_action_token_overlap'] is None and instruction is not None and entities:
        values['task_action_token_overlap'] = len(tokens(instruction) & entities)/len(entities)
    related, same_screen = [], []
    for i, item in enumerate(history):
        same = pre is not None and item["pre"] is not None and pre[0] == item["pre"][0] and np.array_equal(pre[1], item["pre"][1])
        if same and kind == item["kind"]:
            same_screen.append(i)
        same_target = same and point is not None and item["point"] is not None and kind == item["kind"] and math.dist(point, item["point"]) <= .04
        if entities & item["entities"] or same_target:
            related.append(i)
    proxies = dict(same_screen_action_count=float(len(same_screen)) if pre is not None else None,
                   related_history_count=float(len(related)) if entities or point is not None and pre is not None else None,
                   related_history_span=float(ordinal-min(related)) if related else (0. if entities or point is not None and pre is not None else None))
    run = 0
    for item in reversed(history):
        if item["unchanged"] is not True:
            break
        run += 1
    proxies["preceding_unchanged_run"] = float(run) if not history or history[-1]["unchanged"] is not None else None
    for key, value in proxies.items():
        if values[key] is None:
            values[key] = value
    values = apply_availability(values, recorded)
    for flag, names in CHANNELS.items():
        values[flag] = values[names[0]] is not None
    unchanged = (bool(np.array_equal(pre[1], post[1])) if pre is not None and post is not None and pre[0] == post[0] else None)
    values["_history"] = dict(pre=pre, kind=kind, entities=entities, point=point, unchanged=unchanged,
                              dependency_depth=values["context_depth"], ancestors=ancestors)
    return FeatureValues(values)
