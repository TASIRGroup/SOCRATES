"""Before-to-after change of one action and its repetition across the trace.

Change is measured on the content region by mean difference, changed area,
structural similarity and the largest changed patch, so a small local edit is not
averaged away. Actions with the same execution signature and the same unchanged
before and after states form one transition group, whose counts and periodic runs
describe repeated interaction with the same effect."""

from ...core.actions import action_fields

from collections import Counter
import math

import numpy as np

from .context import describe, ssim

VERSION = 'review-transition-repetition'
FEATURES = ('transition_change_mean', 'transition_change_area', 'transition_change_ssim',
            'transition_patch_change', 'neighbor_change_mean', 'transition_unchanged',
            'transition_repeat_count', 'transition_previous_repeats',
            'transition_return_gap', 'transition_periodic_repeats')
CONFIG = dict(crop_rows=[8, 251], mean_threshold=.015, area_threshold=.05,
              ssim_threshold=.97, pixel_threshold=.08, target_radius=.04)


def change(a, b):
    if a is None or b is None or abs(a['aspect']-b['aspect']) > .01:
        return None
    lo, hi = CONFIG['crop_rows']
    delta = np.abs(a['rgb'][lo:hi]-b['rgb'][lo:hi]).mean(axis=2)
    block = delta[:240].reshape(30, 8, 16, 8).mean(axis=(1, 3))
    return dict(mean=float(delta.mean()), area=float((delta > CONFIG['pixel_threshold']).mean()),
                ssim=float(np.clip(1-ssim(a['gray'][lo:hi], b['gray'][lo:hi]), 0, 1)),
                patch=float(block.max()))


def unchanged(value):
    return value is not None and value['mean'] <= CONFIG['mean_threshold'] and \
        value['area'] <= CONFIG['area_threshold'] and value['ssim'] <= 1-CONFIG['ssim_threshold'] \
        and value['patch'] <= .08


def action_signature(step, image):
    raw = step.get('action') or {}
    fields = action_fields(raw, image_size=image['size'] if image else None)
    text = None
    layer = raw
    while isinstance(layer, dict):
        args = layer.get('arguments') or layer.get('action_args') or layer.get('params') or {}
        for obj in (layer, args):
            if isinstance(obj, dict) and isinstance(obj.get('text'), str):
                text = obj['text']
        layer = layer.get('raw')
    kind = fields.get('action_type')
    point = ((fields['action_x'], fields['action_y'])
             if fields.get('action_x') is not None and fields.get('action_y') is not None else None)
    known = bool(kind) and (kind not in ('tap', 'long_press') or point is not None) and \
        (kind != 'input_text' or text is not None) and \
        (kind not in ('swipe', 'scroll') or fields.get('action_direction') is not None)
    payload = (kind, text, fields.get('application_id'), fields.get('action_direction'),
               fields.get('action_duration'))
    return payload, point, known


def same_action(a, b):
    if not a[2] or not b[2] or a[0] != b[0]:
        return False
    return a[1] == b[1] if a[1] is None or b[1] is None else math.dist(a[1], b[1]) <= CONFIG['target_radius']


def transition_features(steps, instruction='', *, audit=None, describe_image=describe):
    describe = describe_image
    images = [(describe(s.get('pre_screenshot')), describe(s.get('post_screenshot'))) for s in steps]
    signatures = [action_signature(s, pair[0]) for s, pair in zip(steps, images)]
    representatives, group_ids, rows = [], [], []
    for i, ((pre, post), action) in enumerate(zip(images, signatures)):
        delta = change(pre, post)
        row = {name: None for name in FEATURES}
        if delta is not None:
            row.update(transition_change_mean=delta['mean'], transition_change_area=delta['area'],
                       transition_change_ssim=delta['ssim'], transition_patch_change=delta['patch'],
                       transition_unchanged=int(unchanged(delta)))
        neighbors = [change(pre, images[j][0]) for j in (i-1, i+1) if 0 <= j < len(steps)]
        known = [x['mean'] for x in neighbors if x is not None]
        row['neighbor_change_mean'] = float(np.mean(known)) if known else None
        group = None
        if delta is not None and action[2]:
            group = next((j for j, k in enumerate(representatives) if same_action(action, signatures[k])
                          and unchanged(change(pre, images[k][0]))
                          and unchanged(change(post, images[k][1]))), None)
            if group is None:
                group = len(representatives)
                representatives.append(i)
        rows.append(row)
        group_ids.append(group)
    counts = Counter(g for g in group_ids if g is not None)
    seen, last, runs = Counter(), {}, {1: [], 2: []}
    for i, (group, row) in enumerate(zip(group_ids, rows)):
        for period in (1, 2):
            runs[period].append(runs[period][i-period]+1
                if group is not None and i >= period and group_ids[i-period] == group
                and all(g is not None for g in group_ids[i-period:i]) else 1)
        if group is not None:
            row.update(transition_repeat_count=counts[group], transition_previous_repeats=seen[group],
                       transition_return_gap=i-last[group] if group in last else 0,
                       transition_periodic_repeats=max(runs[1][-1], runs[2][-1]))
            seen[group] += 1
            last[group] = i
        if audit is not None:
            audit.append(dict(step_index=i, transition_group=group, **row))
    return rows
