"""Transition change and repetition: tolerance to incidental pixels, target identity, periodic runs, missing after states, and sensitivity to a small local change."""

import numpy as np
from PIL import Image

from socrates.modules.cost.transitions import transition_features


def fixture_images(tmp_path):
    a = np.random.default_rng(17).integers(30, 200, (256, 128, 3), dtype=np.uint8)
    b = np.full_like(a, 230)
    clock = a.copy()
    clock[:7] = 255
    result = []
    for i, pixels in enumerate((a, b, clock)):
        path = tmp_path / f'{i}.png'
        Image.fromarray(pixels).save(path)
        result.append(str(path))
    return result


def step(pre, post, x=.5):
    return dict(pre_screenshot=pre, post_screenshot=post,
                action=dict(type='tap', tap_position_normalized=dict(x=x, y=.5)))


def test_repeat_tolerates_clock_but_not_different_target(tmp_path):
    a, b, clock = fixture_images(tmp_path)
    rows = transition_features([step(a,a),step(clock,clock),step(a,a),step(a,a,.9),step(a,b)])
    assert rows[0]['transition_repeat_count'] == 3
    assert rows[2]['transition_periodic_repeats'] == 3
    assert rows[3]['transition_repeat_count'] == 1
    assert rows[4]['transition_unchanged'] == 0
    assert rows[4]['transition_change_area'] > rows[0]['transition_change_area']


def test_periodic_transitions_and_missing_post(tmp_path):
    a,b,_ = fixture_images(tmp_path)
    rows = transition_features([step(a,b),step(b,a),step(a,b),step(b,a),step(a,b),step(b,None)])
    assert rows[4]['transition_periodic_repeats'] == 3
    assert rows[4]['transition_return_gap'] == 2
    assert rows[5]['transition_repeat_count'] is None
    assert rows[5]['transition_change_mean'] is None


def test_input_contents_and_unknown_targets_do_not_merge(tmp_path):
    a,_,_ = fixture_images(tmp_path)
    rows = [dict(pre_screenshot=a,post_screenshot=a, action=dict(type='input_text',text=t)) for t in ('abc','xyz','abc')]
    values = transition_features(rows)
    assert [v['transition_repeat_count'] for v in values] == [2,1,2]
    for r in rows:
        r['action'] = dict(type='tap')
    assert all(v['transition_repeat_count'] is None for v in transition_features(rows))


def test_labels_and_instruction_do_not_change_features(tmp_path):
    a,b,_ = fixture_images(tmp_path)
    rows = [step(a,a),step(a,b)]
    expected = transition_features(rows,'original instruction')
    for r in rows:
        r.update(answer='at',cost_seconds=999,root_step=True)
    assert transition_features(rows,'changed instruction') == expected


def test_small_local_change_is_not_hidden_by_global_average(tmp_path):
    a,_,_ = fixture_images(tmp_path)
    pixels = np.array(Image.open(a))
    pixels[112:120,64:72] = 255
    local = tmp_path / 'local.png'
    Image.fromarray(pixels).save(local)
    values = transition_features([step(a,str(local))])[0]
    assert values['transition_change_mean'] < .015
    assert values['transition_patch_change'] > .08
    assert values['transition_unchanged'] == 0
