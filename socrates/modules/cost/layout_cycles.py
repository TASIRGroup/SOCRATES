"""Layout-level recurrence and cycles in the recorded screen sequence.

Two screens share a layout when their tiled differences and structural
similarity agree, either over the whole content region or over stable header and
footer anchors, which admits changing content inside a fixed frame. Visit counts,
period-one and period-two runs and the span of the enclosing cycle describe a
return to a screen already inspected."""

from collections import Counter
from functools import lru_cache
import numpy as np

from .context import describe, ssim
from .transitions import action_signature, same_action

VERSION = 'review-layout-cycles'
CONFIG = dict(crop_rows=[8,248], tile_size=16, stable_tile_delta=.04,
              stable_fraction=.70, mean_delta=.08, layout_ssim=.70,
              anchor_stable_fraction=.95, anchor_mean_delta=.02, anchor_layout_ssim=.60)
FEATURES = ('layout_visit_count', 'layout_previous_visits', 'layout_return_gap',
            'layout_period1_run', 'layout_period2_run', 'layout_cycle_span',
            'layout_cycle_position', 'layout_transition_repeat_count',
            'layout_transition_previous_repeats', 'layout_post_seen',
            'layout_same_phase_delta', 'layout_same_phase_stability')


def similarity(a, b):
    if a is None or b is None or abs(a['aspect']-b['aspect']) > .01:
        return None
    lo,hi = CONFIG['crop_rows']
    delta = np.abs(a['rgb'][lo:hi]-b['rgb'][lo:hi]).mean(axis=2)
    tiles = delta.reshape(15,16,8,16).mean(axis=(1,3))
    anchors=np.r_[tiles[:4].ravel(),tiles[-5:].ravel()]
    return dict(mean=float(delta.mean()), stable=float((tiles<=CONFIG['stable_tile_delta']).mean()),
                anchor_mean=float(anchors.mean()),anchor_stable=float((anchors<=CONFIG['stable_tile_delta']).mean()),
                structural=ssim(a['layout'][2:62],b['layout'][2:62]))


def same_layout(value):
    return value is not None and value['mean'] <= CONFIG['mean_delta'] and (
        value['stable'] >= CONFIG['stable_fraction'] and value['structural'] >= CONFIG['layout_ssim'] or
        value['anchor_stable'] >= CONFIG['anchor_stable_fraction'] and
        value['anchor_mean'] <= CONFIG['anchor_mean_delta'] and
        value['structural'] >= CONFIG['anchor_layout_ssim'])


def layout_cycle_features(steps, instruction='', *, audit=None, describe_image=describe):
    describe = describe_image
    images = [(s.get('pre_screenshot'),s.get('post_screenshot')) for s in steps]
    @lru_cache(maxsize=None)
    def compare(left,right):
        return similarity(describe(left),describe(right))
    representatives, groups = [], {}
    for pair in images:
        for path in pair:
            if path and path not in groups:
                matches=[(value['stable'], -value['mean'],j) for j,ref in enumerate(representatives)
                         if same_layout(value:=compare(path,ref))]
                if matches:
                    groups[path]=max(matches)[2]
                else:
                    groups[path]=len(representatives)
                    representatives.append(path)
    pre=[groups.get(pair[0]) for pair in images]
    post=[groups.get(pair[1]) for pair in images]
    signatures=[action_signature(s,describe(pair[0])) for s,pair in zip(steps,images)]
    transition_reps, transitions = [], []
    for i in range(len(steps)):
        group=None
        if pre[i] is not None and post[i] is not None and signatures[i][2]:
            group=next((j for j,k in enumerate(transition_reps)
                        if (pre[i],post[i])==(pre[k],post[k]) and same_action(signatures[i],signatures[k])),None)
            if group is None:
                group=len(transition_reps)
                transition_reps.append(i)
        transitions.append(group)
    total=Counter(x for x in pre if x is not None)
    transition_total=Counter(x for x in transitions if x is not None)
    seen, seen_transition, last = Counter(), Counter(), {}
    runs={1:[],2:[]}
    rows=[]
    for i,g in enumerate(pre):
        row={name:None for name in FEATURES}
        for period in (1,2):
            continuation=g is not None and i>=period and pre[i-period]==g and \
                (period==1 or pre[i-1] is not None and pre[i-1]!=g)
            prior_run=runs[period][i-period] if continuation else 0
            if continuation and period==2 and i>=3 and pre[i-1]!=pre[i-3]:
                prior_run=1
            runs[period].append(prior_run+1)
        if g is not None:
            row.update(layout_visit_count=total[g],layout_previous_visits=seen[g],
                       layout_return_gap=i-last[g] if g in last else 0,
                       layout_period1_run=runs[1][-1],layout_period2_run=runs[2][-1],
                       layout_post_seen=int(post[i] in seen) if post[i] is not None else None)
            if g in last:
                value=compare(images[i][0],images[last[g]][0])
                row.update(layout_same_phase_delta=value['mean'],layout_same_phase_stability=value['stable'])
            seen[g]+=1
            last[g]=i
        t=transitions[i]
        if t is not None:
            row.update(layout_transition_repeat_count=transition_total[t],
                       layout_transition_previous_repeats=seen_transition[t])
            seen_transition[t]+=1
        rows.append(row)
    spans=[(1,i) for i in range(len(pre))]
    for left,g in enumerate(pre):
        if g is None:
            continue
        for period in (1,2):
            if period==2 and (left+1>=len(pre) or pre[left+1] is None or pre[left+1]==g):
                continue
            right=left+period
            while right<len(pre) and pre[right] is not None and pre[right]==pre[right-period]:
                right+=1
            if right-left<=period:
                continue
            for i in range(left,right):
                if right-left>spans[i][0]:
                    spans[i]=(right-left,left)
    for i,g in enumerate(pre):
        if g is None:
            continue
        span,left=spans[i]
        rows[i].update(layout_cycle_span=span,layout_cycle_position=(i-left)/max(span-1,1))
        if audit is not None:
            audit.append(dict(step_index=i,layout_group=g,post_layout_group=post[i],
                              transition_group=transitions[i],**rows[i]))
    return rows
