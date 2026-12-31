"""Screen-region proxies for interface density and local competition.

Edge detection and morphological closing segment the screen into regions; their
count, text-like subset and area fraction describe how much there is to read.
Distances from the tap to neighbouring regions and the changed area around it
describe how localized the action's effect was. Instruction length enters as a
task-side proxy."""

import re
from pathlib import Path

import cv2
import numpy as np

from ...core.actions import action_fields
from ...core.coordinates import image_dimensions

VERSION = 'review-region-proxies'
FEATURES = ('screen_region_count', 'textlike_region_count', 'region_area_fraction',
    'tap_neighbor_regions', 'tap_nearest_region_distance', 'tap_region_competition',
    'change_area_fraction', 'change_region_count', 'tap_change_fraction',
    'history_visual_novelty', 'recent_visual_changes', 'instruction_word_count', 'instruction_number_count')


def components(mask):
    n, _, stats, centers = cv2.connectedComponentsWithStats(mask.astype('uint8'), 8)
    height, width = mask.shape
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 5
            and stats[i, cv2.CC_STAT_WIDTH] >= 2 and stats[i, cv2.CC_STAT_HEIGHT] >= 2
            and stats[i, cv2.CC_STAT_AREA] < .3*height*width]
    return stats[keep], centers[keep] / np.array([width, height])


def region_summary(path):
    from PIL import Image
    with Image.open(path) as image:
        native_size = image.size
        scale = min(256/native_size[0], 512/native_size[1], 1.)
        gray = np.asarray(image.convert('L').resize((max(1, round(native_size[0]*scale)),
                                                    max(1, round(native_size[1]*scale)))))
    smooth = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(smooth, 50, 150)
    joined = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 7), dtype='uint8'))
    stats, centers = components(joined > 0)
    height, width = gray.shape
    textlike = sum(3 <= s[cv2.CC_STAT_HEIGHT] <= .06*height
                   and 1.5 <= s[cv2.CC_STAT_WIDTH]/s[cv2.CC_STAT_HEIGHT] <= 25 for s in stats)
    values = dict(screen_region_count=len(stats), textlike_region_count=int(textlike),
                  region_area_fraction=float(sum(s[cv2.CC_STAT_AREA] for s in stats)/(height*width)))
    descriptor = cv2.resize(smooth, (16, 32)).astype(float)/255.
    return smooth, native_size, centers, descriptor, values


def regional_trajectory_features(steps, instruction=None, *, compute_visual=True):
    history, changes, output, cache = [], [], [], {}

    def summary(reference):
        if reference not in cache:
            cache[reference] = region_summary(reference)
        return cache[reference]
    for step in steps:
        row = {k: None for k in FEATURES}
        if instruction is not None:
            row.update(instruction_word_count=len(re.findall(r'\w+', instruction)),
                       instruction_number_count=len(re.findall(r'\d+(?:[.:]\d+)*', instruction)))
        pre, post = step.get('pre_screenshot'), step.get('post_screenshot')
        available = compute_visual and (step.get('cost_features') or {}).get('visual_available') is not False
        pre = pre if available and pre and Path(pre).is_file() else None
        post = post if available and post and Path(post).is_file() else None
        fields = action_fields(step.get('action') or {}, image_size=image_dimensions(pre))
        kind = fields.get('action_type', '')
        point = dict(x=fields['action_x'], y=fields['action_y']) if fields.get('action_x') is not None else None
        clickable = point and kind in ('tap', 'click', 'long_press', 'long_click')
        change = None
        if pre:
            gray, native, centers, desc, stats = summary(str(pre))
            row.update(stats)
            row['history_visual_novelty'] = min(float(np.abs(desc-old).mean()) for old in history) if history else None
            if clickable and len(centers):
                distances = np.sort(np.linalg.norm(centers-np.array([point['x'], point['y']]), axis=1))
                row.update(tap_neighbor_regions=int((distances <= .12).sum()),
                    tap_nearest_region_distance=float(distances[0]),
                    tap_region_competition=float(distances[0]/max(distances[1], 1e-6)) if len(distances)>1 else None)
            if post:
                after, after_native, _, _, _ = summary(str(post))
                if native == after_native:
                    mask = np.abs(gray.astype(float)-after.astype(float)) > 20
                    change = float(mask.mean())
                    regions, _ = components(mask)
                    row.update(change_area_fraction=change, change_region_count=len(regions))
                    if clickable:
                        h, w = mask.shape
                        x, y = int(point['x']*(w-1)), int(point['y']*(h-1))
                        rx, ry = max(1, round(.08*w)), max(1, round(.08*h))
                        row['tap_change_fraction'] = float(mask[max(0,y-ry):min(h,y+ry+1),
                                                                max(0,x-rx):min(w,x+rx+1)].mean())
            history.append(desc)
        previous = [x for x in changes[-5:] if x is not None]
        row['recent_visual_changes'] = sum(x > .02 for x in previous) if pre and previous else None
        if pre is None:
            history.clear()
            changes.clear()
        changes.append(change)
        output.append(row)
    return output
