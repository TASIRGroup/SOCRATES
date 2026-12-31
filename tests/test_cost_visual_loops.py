"""State-pair recurrence independent of click identity, constant and novel states, missing images, and the absence of label or action-text inputs."""

import numpy as np
from PIL import Image
from socrates.modules.cost.visual_loops import visual_loop_features


def pictures(tmp_path):
    result = []
    for i, value in enumerate((30, 120, 220)):
        path = tmp_path / f'{i}.png'
        Image.fromarray(np.full((256, 128, 3), value, dtype=np.uint8)).save(path)
        result.append(str(path))
    return result


def steps(paths):
    return [dict(pre_screenshot=a, post_screenshot=b,
                 action=dict(type='tap', x=.1*i, y=.8))
            for i, (a, b) in enumerate(zip(paths, paths[1:]))]


def test_visual_loop_does_not_require_same_click(tmp_path):
    a, b, _ = pictures(tmp_path)
    rows = visual_loop_features(steps([a, b, a, b, a, b, a]))
    assert [r['visual_cycle_span'] for r in rows] == [6]*6
    assert [r['visual_cycle_period'] for r in rows] == [2]*6
    assert [r['visual_pair_repeats'] for r in rows] == [3]*6
    assert rows[0]['visual_post_seen'] == 0
    assert rows[0]['visual_post_novelty'] > .3
    assert rows[1]['visual_post_seen'] == 1
    assert rows[1]['visual_post_novelty'] == 0


def test_constant_and_novel_state_and_missing(tmp_path):
    a, b, c = pictures(tmp_path)
    rows = visual_loop_features(steps([a, a, a, a, b, c, None, a]))
    assert [r['visual_cycle_period'] for r in rows[:4]] == [1]*4
    assert rows[4]['visual_post_seen'] == 0
    assert rows[5]['visual_pair_repeats'] is None
    assert rows[6]['visual_state_visits'] is None
    assert rows[4]['visual_cycle_period'] == 0


def test_no_label_or_action_leakage(tmp_path):
    a, b, _ = pictures(tmp_path)
    sample = steps([a, b, a, b, a])
    expected = visual_loop_features(sample)
    for row in sample:
        row.update(action={}, cost_seconds=900, answer='at', root_step=99)
    assert expected == visual_loop_features(sample)
