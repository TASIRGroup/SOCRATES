"""Region proxies: instruction-derived task features, static repeated context, channel masking, history breaking at an unknown step, and cache scope within one extraction."""

import copy
import math

import numpy as np
import pytest
from PIL import Image

from socrates.modules.cost import FEATURE_NAMES, feature_row, trajectory_features
from socrates.modules.cost.regions import FEATURES, regional_trajectory_features


def screenshots(tmp_path):
    pixels = np.zeros((256, 128), dtype=np.uint8)
    pixels[40:47, 20:55] = 255
    pixels[90:97, 50:95] = 255
    changed = pixels.copy()
    changed[150:190, 30:80] = 255
    pre, post = tmp_path/'pre.png', tmp_path/'post.png'
    Image.fromarray(pixels).save(pre)
    Image.fromarray(changed).save(post)
    return str(pre), str(post)


def test_task_action_features_use_instruction_not_feedback():
    steps = [{'action': {'type': 'input_text', 'text': 'alarm tonight'}},
             {'action': {'type': 'tap'}}, {'action': {'type': 'tap', 'x_norm': .5, 'y_norm': .5}}]
    rows = trajectory_features(steps, instruction='Set an alarm at 9:00 tonight.', compute_visual=False)
    assert rows[0]['task_action_token_overlap'] == 1
    assert [r['target_unspecified'] for r in rows] == [0, 1, 0]
    assert rows[0]['instruction_number_count'] == 1
    assert rows[0]['instruction_word_count'] == 7
    changed = copy.deepcopy(steps)
    for step in changed:
        step.update(answer='at', root_step=5, cost_seconds=92, browsing={'elapsed': 999})
        step['action'].update(thought='a hidden explanation', teacher='root is here')
    assert trajectory_features(changed, instruction='Set an alarm at 9:00 tonight.', compute_visual=False) == rows
    assert trajectory_features(steps, compute_visual=False)[0]['task_action_token_overlap'] is None


def test_region_features_are_available_and_repeated_context_is_static(tmp_path):
    pre, post = screenshots(tmp_path)
    action = {'type': 'tap', 'tap_position_normalized': {'x': .4, 'y': .7}}
    steps = [dict(action=action, pre_screenshot=pre, post_screenshot=post)]*3
    rows = trajectory_features(steps, instruction='Save the note.')
    assert rows[0]['screen_region_count'] > 0
    assert rows[0]['change_area_fraction'] > 0
    assert rows[0]['tap_change_fraction'] > 0
    assert rows[0]['history_visual_novelty'] is None
    assert rows[1]['history_visual_novelty'] == 0
    assert rows[2]['recent_visual_changes'] == 2
    assert rows == trajectory_features(steps, instruction='Save the note.')
    vector = dict(zip(FEATURE_NAMES, feature_row(rows[0], 'p1')))
    for name in (*FEATURES, 'target_unspecified', 'task_action_token_overlap'):
        assert name in vector and name+'_missing' in vector


def test_missing_channels_are_masked_without_erasing_instruction(tmp_path):
    pre, post = screenshots(tmp_path)
    step = dict(action={'type': 'tap'}, pre_screenshot=pre, post_screenshot=post,
        cost_features={'visual_available': False, 'change_area_fraction': .5, 'instruction_number_count': 2})
    rows = trajectory_features([step], instruction='Inspect at 9:00.')
    vector = dict(zip(FEATURE_NAMES, feature_row(rows[0], 'r')))
    for name in FEATURES:
        if not name.startswith('instruction_'):
            assert math.isnan(vector[name]) and vector[name+'_missing'] == 1
    assert vector['instruction_number_count'] == 2
    missing = regional_trajectory_features([{'action': {}}])[0]
    assert all(value is None for value in missing.values())


def test_unknown_middle_step_breaks_region_history(tmp_path):
    pre, post = screenshots(tmp_path)
    row = dict(action={'type': 'wait'}, pre_screenshot=pre, post_screenshot=post)
    output = regional_trajectory_features([row, {'action': {}}, row])
    assert output[2]['history_visual_novelty'] is None
    assert output[2]['recent_visual_changes'] is None


def test_region_cache_does_not_survive_extraction(tmp_path):
    pre, post = screenshots(tmp_path)
    step = dict(action={'type': 'wait'}, pre_screenshot=pre, post_screenshot=post)
    first = regional_trajectory_features([step])[0]
    Image.new('L', (128, 256), 0).save(pre)
    second = regional_trajectory_features([step])[0]
    assert first['screen_region_count'] > 0 and second['screen_region_count'] == 0
