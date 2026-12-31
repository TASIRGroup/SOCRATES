"""Layout equivalence: dynamic content inside a fixed frame, the separation of layout from exact state and action identity, and cycle breaking at a missing image."""

import numpy as np
from PIL import Image
from socrates.modules.cost.layout_cycles import layout_cycle_features
from socrates.modules.cost.transitions import transition_features


def images(tmp_path):
    rng=np.random.default_rng(17)
    a=rng.integers(20,80,(256,128,3),dtype=np.uint8)
    b=rng.integers(180,240,(256,128,3),dtype=np.uint8)
    result=[]
    for i,pixels in enumerate((a,b,a.copy(),b.copy())):
        if i>=2:
            pixels[96:128,32:80]=255-pixels[96:128,32:80]
        path=tmp_path/f'{i}.png'
        Image.fromarray(pixels).save(path)
        result.append(str(path))
    return result


def step(pre,post,text='same'):
    return dict(pre_screenshot=pre,post_screenshot=post,action=dict(type='input_text',text=text))


def test_dynamic_content_does_not_break_two_page_cycle(tmp_path):
    a,b,c,d=images(tmp_path)
    steps=[step(a,b),step(b,a),step(c,d),step(d,c),step(a,b),step(b,a)]
    rows=layout_cycle_features(steps)
    assert [r['layout_visit_count'] for r in rows]==[3]*6
    assert [r['layout_cycle_span'] for r in rows]==[6]*6
    assert rows[-1]['layout_period2_run']==3
    assert rows[0]['layout_transition_repeat_count']==3
    assert transition_features(steps)[0]['transition_repeat_count']==2


def test_similar_layout_is_not_same_action_or_exact_state(tmp_path):
    a,_,c,_=images(tmp_path)
    rows=layout_cycle_features([step(a,a,'first'),step(c,c,'different'),step(a,a,'first')])
    assert [r['layout_visit_count'] for r in rows]==[3]*3
    assert [r['layout_transition_repeat_count'] for r in rows]==[2,1,2]
    assert [r['layout_period2_run'] for r in rows]==[1]*3
    assert rows[-1]['layout_period1_run']==3


def test_missing_images_break_cycle_and_labels_are_not_features(tmp_path):
    a,b,_,_=images(tmp_path)
    steps=[step(a,b),step(b,a),step(None,None),step(b,a),step(a,None)]
    expected=layout_cycle_features(steps)
    assert expected[2]['layout_visit_count'] is None
    assert expected[-1]['layout_transition_repeat_count'] is None
    assert expected[-1]['layout_period2_run']==1
    assert expected[-1]['layout_cycle_span']==1
    for s in steps:
        s.update(cost_seconds=900,answer='at',root_step=True)
    assert expected==layout_cycle_features(steps,'changed task')
