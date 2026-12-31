"""Contiguous page runs in the recorded execution.

A run is a maximal segment of actions taken on one page. Its length, the position
of the current action inside it, the concentration of taps on a single target and
the fraction of actions that left the state unchanged describe sustained
interaction with one screen."""

from collections import Counter
import math

from .context import CONFIG, describe, same_state

VERSION = 'review-repeat-runs'
RUN_FEATURES = ('page_run_length', 'page_run_position', 'previous_page_runs',
                'run_target_concentration', 'run_target_coverage',
                'run_unchanged_fraction', 'current_state_changed')


def repeat_run_features(audit, features, *, describe_image=describe):
    describe = describe_image
    assert len(audit) == len(features)
    rows = [{k:None for k in RUN_FEATURES} for _ in audit]
    previous_runs = Counter()
    start = 0
    while start < len(audit):
        page = audit[start]['page_group']
        end = start+1
        while page is not None and end < len(audit) and audit[end]['page_group'] == page:
            end += 1
        if page is None:
            start = end
            continue
        targets, counts = [], Counter()
        unchanged = []
        for i in range(start, end):
            f, a = features[i], audit[i]
            if f.get('action_x') is not None and f.get('action_y') is not None:
                point = (f['action_x'], f['action_y'])
                kind = f.get('action_type')
                target = next((j for j,(k,p) in enumerate(targets)
                    if k == kind and math.dist(point,p) <= CONFIG['target_radius']), None)
                if target is None:
                    target = len(targets)
                    targets.append((kind,point))
                counts[target] += 1
            pre, post = describe(a.get('pre_image')), describe(a.get('post_image'))
            unchanged.append(same_state(pre,post) if pre is not None and post is not None else None)
        known_targets = sum(counts.values())
        length = end-start
        for i in range(start,end):
            rows[i] = dict(page_run_length=length,
                page_run_position=(i-start)/(length-1) if length > 1 else 0.,
                previous_page_runs=previous_runs[page],
                run_target_concentration=max(counts.values())/known_targets if known_targets else None,
                run_target_coverage=known_targets/length,
                run_unchanged_fraction=sum(unchanged)/length if all(v is not None for v in unchanged) else None,
                current_state_changed=int(not unchanged[i-start]) if unchanged[i-start] is not None else None)
        previous_runs[page] += 1
        start = end
    return rows
