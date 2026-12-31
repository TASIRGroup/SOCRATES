"""Rendering of a recorded execution into the prior's multimodal prompt content.

A boundary recorded once is named once, so an action's after state and the next
action's before state share one image. The rendering carries the instruction,
the named states and the execution view of each action, and returns the candidate
bindings that the verification queries address."""

import json

from PIL import Image

from ...core.contracts import media_path
from ...core.trajectory import execution_action


def trajectory_content(trajectory, root):
    content = [{"type": "text", "text": "Failed GUI task: " + trajectory.instruction}]
    bindings = []
    previous_post, previous_id = None, None
    state_number = 0

    def append_state(ref):
        nonlocal state_number
        if not ref:
            return "UNKNOWN"
        state_number += 1
        name = f"S{state_number}"
        with Image.open(media_path(root, ref)) as image:
            content.extend([{"type": "text", "text": f"State {name}"},
                            {"type": "image", "image": image.convert("RGB").copy()}])
        return name

    for i, step in enumerate(trajectory.steps):
        action = execution_action(step.action)
        pre = previous_id if step.pre_screenshot and step.pre_screenshot == previous_post else append_state(step.pre_screenshot)
        content.append({"type": "text", "text": f"Action {i+1}; BEFORE={pre}; " + json.dumps(action, ensure_ascii=False)})
        post = append_state(step.post_screenshot)
        content.append({"type": "text", "text": f"Action {i+1}; AFTER={post}"})
        bindings.append(f"Candidate action {i+1}: {json.dumps(action, ensure_ascii=False)}; BEFORE={pre}; AFTER={post}")
        previous_post, previous_id = step.post_screenshot, post
    return content, bindings
