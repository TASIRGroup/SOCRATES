"""State-pair recurrence over the recorded execution.

Screens are grouped by exact-state equivalence and each action becomes a pair of
groups. The features count how often a state and a state pair recur, measure the
novelty of the after state against the states already seen, and locate the action
inside the longest repeating cycle, independently of which target was clicked."""

from collections import Counter
from functools import lru_cache

from .context import describe
from .transitions import change, unchanged, CONFIG

VERSION = 'visual-loops'
FEATURES = ('visual_state_visits', 'visual_pair_repeats', 'visual_pair_previous',
            'visual_cycle_span', 'visual_cycle_period', 'visual_cycle_position',
            'visual_post_seen', 'visual_post_novelty', 'visual_lag2_delta',
            'visual_recurrent_change')


def visual_loop_features(steps, instruction='', *, audit=None, describe_image=describe):
    describe = describe_image
    images = [(s.get('pre_screenshot'), s.get('post_screenshot')) for s in steps]

    @lru_cache(maxsize=None)
    def compare(a, b):
        return change(describe(a), describe(b))

    groups, representatives = {}, []
    for pair in images:
        for path in pair:
            if path in groups:
                continue
            if describe(path) is None:
                groups[path] = None
                continue
            group = next((j for j, ref in enumerate(representatives)
                          if unchanged(compare(path, ref))), None)
            if group is None:
                group = len(representatives)
                representatives.append(path)
            groups[path] = group
    pre = [groups[a] for a, _ in images]
    post = [groups[b] for _, b in images]
    pairs = [(a, b) if a is not None and b is not None else None for a, b in zip(pre, post)]
    counts, pair_counts = Counter(pre), Counter(pairs)
    spans = [(1, i, 0) for i in range(len(steps))]
    for left, group in enumerate(pre):
        if group is None:
            continue
        for period in (1, 2):
            if period == 2 and (left+1 >= len(pre) or pre[left+1] is None or pre[left+1] == group):
                continue
            right = left+period
            while right < len(pre) and pre[right] is not None and pre[right] == pre[right-period]:
                right += 1
            if right-left < (3 if period == 1 else 4):
                continue
            for i in range(left, right):
                if right-left > spans[i][0]:
                    spans[i] = (right-left, left, period)
    history, seen_pairs, rows = {}, Counter(), []
    for i, ((a, b), g, h, pair) in enumerate(zip(images, pre, post, pairs)):
        row = dict.fromkeys(FEATURES)
        if g is not None:
            span, left, period = spans[i]
            row.update(visual_state_visits=counts[g], visual_cycle_span=span,
                       visual_cycle_period=period, visual_cycle_position=(i-left)/max(span-1, 1))
            history.setdefault(g, a)
        if pair is not None:
            deltas = [v['mean'] for ref in history.values() if (v := compare(b, ref)) is not None]
            novelty = min(deltas) if deltas else None
            delta = compare(a, b)
            row.update(visual_pair_repeats=pair_counts[pair], visual_pair_previous=seen_pairs[pair],
                       visual_post_seen=int(h in history), visual_post_novelty=novelty,
                       visual_recurrent_change=delta['mean'] if h in history else 0.)
            seen_pairs[pair] += 1
        if i >= 2 and (value := compare(a, images[i-2][0])) is not None:
            row['visual_lag2_delta'] = value['mean']
        if h is not None:
            history.setdefault(h, b)
        rows.append(row)
        if audit is not None:
            audit.append(dict(step_index=i, pre_group=g, post_group=h, **row))
    return rows
