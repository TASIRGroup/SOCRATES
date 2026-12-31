"""Page and state equivalence over the recorded screenshot sequence.

Screens are downscaled to a fixed size and compared by structural similarity and
patch-level colour difference, which groups visually identical pages and states
from pixels alone. The resulting groups give the visit counts, return gaps,
target repeats and local change around the action that the estimator consumes."""

from ...core.actions import action_fields

import math

import cv2
import numpy as np
from PIL import Image
from pathlib import Path


VERSION = 'review-page-context'
PAGE_FEATURES = ('page_previous_visits', 'state_preceding_run', 'page_return_gap')
CONTEXT_FEATURES = ('page_target_repeats', 'target_unchanged_repeats',
                    'recent_page_returns', 'page_target_variety', 'action_local_delta')
FEATURES = PAGE_FEATURES + CONTEXT_FEATURES
CONFIG = dict(image_size=[128, 256], layout_size=[32, 64], layout_ssim=.82,
              state_ssim=.97, state_mean_rgb=.015, state_max_patch=.08,
              target_radius=.04, action_radius=.08, return_window=8,
              aspect_tolerance=.01, mask_status_bar=False, fixed_representatives=True)


def ssim(a, b):
    blur = lambda x: cv2.GaussianBlur(x, (7, 7), 1.5)
    ma, mb = blur(a), blur(b)
    va, vb = np.maximum(blur(a*a)-ma*ma, 0), np.maximum(blur(b*b)-mb*mb, 0)
    cov = blur(a*b)-ma*mb
    return float(np.mean(((2*ma*mb+.01**2)*(2*cov+.03**2)) /
                         ((ma*ma+mb*mb+.01**2)*(va+vb+.03**2))))


def describe(path):
    if not path or not Path(path).is_file():
        return None
    with Image.open(path) as image:
        size = image.size
        rgb = np.asarray(image.convert('RGB').resize(tuple(CONFIG['image_size']),
                         Image.Resampling.BILINEAR), dtype=np.float32)/255
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    layout = cv2.resize(cv2.GaussianBlur(gray, (7, 7), 2), tuple(CONFIG['layout_size']))
    return dict(rgb=rgb, gray=gray, layout=layout, aspect=size[0]/size[1], size=size)


def same_state(a, b):
    if a is None or b is None or abs(a['aspect']-b['aspect']) > CONFIG['aspect_tolerance']:
        return False
    delta = abs(a['rgb']-b['rgb']).mean(axis=2)
    patches = delta.reshape(32, 8, 16, 8).mean(axis=(1, 3))
    return bool(ssim(a['gray'], b['gray']) >= CONFIG['state_ssim'] and
                delta.mean() <= CONFIG['state_mean_rgb'] and
                patches.max() <= CONFIG['state_max_patch'])


def local_delta(a, b, point):
    if a is None or b is None or point is None or abs(a['aspect']-b['aspect']) > CONFIG['aspect_tolerance']:
        return None
    x, y = point
    w, h = CONFIG['image_size']
    r = CONFIG['action_radius']
    left, right = max(0, int((x-r)*w)), min(w, int((x+r)*w)+1)
    top, bottom = max(0, int((y-r)*h)), min(h, int((y+r)*h)+1)
    return float(abs(a['rgb'][top:bottom,left:right]-b['rgb'][top:bottom,left:right]).mean())


def trajectory_context(steps, instruction='', *, audit=None, describe_image=describe):
    describe = describe_image
    pages, states, history, targets, rows = [], [], [], {}, []
    app = None
    for index, step in enumerate(steps):
        pre, post = describe(step.get('pre_screenshot')), describe(step.get('post_screenshot'))
        action = action_fields(step.get('action') or {}, image_size=pre['size'] if pre else None)
        explicit = step.get('application_id') or action.get('application_id')
        if explicit and action.get('action_type') != 'open_app':
            app = explicit
        page = state = target = None
        similarity = None
        point = (action['action_x'], action['action_y']) if action.get('action_x') is not None else None
        if pre is not None:
            matches = [(ssim(pre['layout'], p['image']['layout']), j) for j, p in enumerate(pages)
                if abs(pre['aspect']-p['image']['aspect']) <= CONFIG['aspect_tolerance']
                and not (app and p['app'] and app != p['app'])]
            similarity, page = max(matches, default=(-1, -1), key=lambda pair:(pair[0], -pair[1]))
            if similarity < CONFIG['layout_ssim']:
                page = len(pages)
                pages.append(dict(image=pre, app=app, representative=index))
                similarity = 1.
            state = next((j for j,s in enumerate(states) if s['page']==page and same_state(pre,s['image'])), None)
            if state is None:
                state = len(states)
                states.append(dict(page=page, image=pre, representative=index))
            if point is not None:
                known = targets.setdefault(page, [])
                target = next((j for j,p in enumerate(known) if math.dist(point,p)<=CONFIG['target_radius']), None)
                if target is None:
                    target = len(known)
                    known.append(point)
        previous = [h for h in history if page is not None and h['page']==page]
        matching = [h for h in previous if target is not None and h['target']==target
                    and h['kind']==action.get('action_type')]
        run = 0
        if state is not None:
            for item in reversed(history):
                if item['state'] != state:
                    break
                run += 1
        compressed = []
        for p in [h['page'] for h in history[-(CONFIG['return_window']-1):]]+[page]:
            if not compressed or compressed[-1] != p or p is None:
                compressed.append(p)
        returns = sum(a is not None and b is not None and a == c and a != b
                      for a,b,c in zip(compressed,compressed[1:],compressed[2:]))
        row = dict(page_previous_visits=len(previous) if page is not None else None,
            state_preceding_run=run if state is not None else None,
            page_return_gap=index-previous[-1]['index'] if previous else (0 if page is not None else None),
            page_target_repeats=len(matching) if target is not None else None,
            target_unchanged_repeats=(sum(h['unchanged'] is True for h in matching)
                if target is not None and all(h['unchanged'] is not None for h in matching) else None),
            recent_page_returns=returns if page is not None else None,
            page_target_variety=len({h['target'] for h in previous if h['target'] is not None}) if page is not None else None,
            action_local_delta=local_delta(pre,post,point))
        rows.append(row)
        history.append(dict(index=index,page=page,state=state,target=target,
            kind=action.get('action_type'), unchanged=same_state(pre,post) if pre is not None and post is not None else None))
        if audit is not None:
            audit.append(dict(step_index=index, page_group=page, state_group=state,
                page_representative=pages[page]['representative'] if page is not None else None,
                state_representative=states[state]['representative'] if state is not None else None,
                layout_similarity=similarity, pre_image=step.get('pre_screenshot'),
                post_image=step.get('post_screenshot'), **row))
        if action.get('action_type') == 'open_app':
            app = explicit
        elif action.get('action_type') == 'navigate_home':
            app = None
    return rows
