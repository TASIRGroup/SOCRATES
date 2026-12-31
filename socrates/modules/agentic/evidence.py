"""Evidence album construction for the investigating arm.

The album renders the recorded execution once, names each state once and keeps
both the full multimodal content and the text-only skeleton, so the two evidence
regimes address the same state names. Images are opened from the configured media
directory and held for the tool accesses."""

import json

from PIL import Image

from ...core.contracts import media_path
from ...core.trajectory import execution_action
from .prompts import AGENT_INDEXED_NOTICE


class EvidenceAlbum:
    """The recorded evidence, named once and reachable both whole and per action.

    State naming follows the frozen prior's rendering: a boundary recorded once is
    named once, so an action's AFTER state and the next action's BEFORE state name
    the same image. The indexed regime is the same rendering with the images
    withheld, which keeps the two regimes on one set of state names.
    """

    def __init__(self, trajectory, media_dir):
        self.trajectory = trajectory
        self.full = [{"type": "text", "text": "Failed GUI task: " + trajectory.instruction}]
        self.states, self.actions, self.pre, self.post = {}, [], [], []
        self.bindings = []
        previous_post, previous_name = None, None

        def append_state(ref):
            if not ref:
                return "UNKNOWN"
            name = f"S{len(self.states) + 1}"
            with Image.open(media_path(media_dir, ref)) as image:
                self.states[name] = image.convert("RGB").copy()
            self.full.extend([{"type": "text", "text": f"State {name}"},
                              {"type": "image", "image": self.states[name]}])
            return name

        for i, step in enumerate(trajectory.steps):
            action = execution_action(step.action)
            self.actions.append(action)
            pre = (previous_name if step.pre_screenshot and step.pre_screenshot == previous_post
                   else append_state(step.pre_screenshot))
            self.full.append({"type": "text", "text": f"Action {i + 1}; BEFORE={pre}; "
                              + json.dumps(action, ensure_ascii=False)})
            post = append_state(step.post_screenshot)
            self.full.append({"type": "text", "text": f"Action {i + 1}; AFTER={post}"})
            self.bindings.append(f"Candidate action {i + 1}: {json.dumps(action, ensure_ascii=False)}; "
                                 f"BEFORE={pre}; AFTER={post}")
            self.pre.append(pre)
            self.post.append(post)
            previous_post, previous_name = step.post_screenshot, post
        self.skeleton = [item for item in self.full if item["type"] != "image"] + [
            {"type": "text", "text": AGENT_INDEXED_NOTICE}]

    def content(self, regime):
        return self.full if regime == 'full' else self.skeleton

    def image(self, name):
        return self.states.get(name)

    def action_text(self, index):
        return json.dumps(self.actions[index], ensure_ascii=False)

    def states_of(self, index):
        return [(label, self.pre[index] if label == 'BEFORE' else self.post[index])
                for label in ('BEFORE', 'AFTER')]

    def render_states(self, names):
        content = []
        for label, name in names:
            image = self.image(name)
            content.append({"type": "text", "text": f"{label}={name}"})
            if image is not None:
                content.append({"type": "image", "image": image})
        return content