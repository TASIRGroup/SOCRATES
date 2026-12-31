"""The selection rule and the prior algebra: the interval recurrence against exhaustive ordered trees, tie handling, mixture and entropy smoothing, the shared interval machine across arms, revisit semantics and budget accounting."""

import math
from fractions import Fraction
from itertools import product
from unittest.mock import patch

import pytest

from socrates.analysis.metrics import Policy, ideal_answer
from socrates.modules.probability import combine, confidence_mixture, smooth, softmax
from socrates.runtime.review import POLICIES, OrderedReview
from socrates.modules.scheduler import _interval_dp


def exhaustive(q, c, l, r):
    if l > r:
        return 0.
    mass = sum(q[l:r+1])
    return min(c[i] + sum(q[l:i])/mass*exhaustive(q,c,l,i-1)
               + sum(q[i+1:r+1])/mass*exhaustive(q,c,i+1,r) for i in range(l,r+1))


def test_dp_matches_all_small_ordered_trees():
    for n in range(1, 5):
        for p in product((1., 3.), repeat=n):
            c = [float(1 + i % 3) for i in range(n)]
            opt, splits = _interval_dp([0., *p], [0., *c], n)
            for l in range(n):
                for r in range(l, n):
                    assert opt[l+1][r+1] == pytest.approx(exhaustive(p, c, l, r))
                    assert l+1 <= splits[l+1][r+1] <= r+1


def test_uniform_dp_ties_match_exact_lower_index_in_every_interval():
    n = 12
    exact = [Fraction(0)]
    offsets = [0]
    for width in range(1, n+1):
        candidates = [Fraction(1) + Fraction(i, width)*exact[i]
                      + Fraction(width-i-1, width)*exact[width-i-1] for i in range(width)]
        exact.append(min(candidates))
        offsets.append(candidates.index(exact[-1]))
    opt, splits = _interval_dp([0., *([1/n]*n)], [0., *([1.]*n)], n)
    assert splits[1][12] == 5
    assert OrderedReview.create([1/n]*n, [1.]*n).state['checkpoint'] == 4
    for left in range(1, n+1):
        for right in range(left, n+1):
            width = right-left+1
            assert splits[left][right] == left+offsets[width]
            assert opt[left][right] == pytest.approx(float(exact[width]), abs=1e-12)


@pytest.mark.parametrize('delta, expected', [(8e-13, 1), (5e-10, 2)])
def test_dp_tolerance_distinguishes_roundoff_from_real_cost_differences(delta, expected):
    costs = [1.+delta, 1.]
    opt, splits = _interval_dp([0., .5, .5], [0., *costs], 2)
    assert splits[1][2] == expected
    assert opt[1][2] == costs[expected-1]+.5*costs[2-expected]


def test_dp_does_not_round_expected_costs_to_two_decimals():
    opt, splits = _interval_dp([0., .5, .5], [0., 5.004, 5.001], 2)
    assert round(5.004+.5*5.001, 2) == round(5.001+.5*5.004, 2)
    assert splits[1][2] == 2
    assert opt[1][2] == 5.001+.5*5.004


def test_mixture_and_entropy_smoothing():
    assert combine([.2,.8], [], []) == [.2,.8]
    assert combine([.2,.8], [[1,0],[0,1]], [0,0]) == pytest.approx([.35,.65])
    assert smooth([1,0]) == pytest.approx([.9,.1])
    assert smooth([.5,.5]) == [.5,.5]
    assert smooth([1]) == [1]
    assert softmax([1000,1000]) == [.5,.5]
    with pytest.raises(ValueError):
        softmax([math.nan])


def test_confidence_mixture_matches_closed_form():
    base, components, support = [.2, .8], [[1, 0], [0, 1]], [2., -1.]
    weights = softmax(support)
    masses = [.5*w/(1+math.exp(-q)) for w, q in zip(weights, support)]
    result = confidence_mixture(base, components, support)
    expected = [(1-sum(masses))*p + sum(a*c[i] for a, c in zip(masses, components))
                for i, p in enumerate(base)]
    assert result['pmf'] == pytest.approx(expected)
    assert result['event_masses'] == pytest.approx(masses)
    assert result['base_weight'] == pytest.approx(1-sum(masses))
    assert result['optimizer_updates'] == 0
    assert confidence_mixture(base, [], [])['pmf'] == base
    assert confidence_mixture(base, components, [0., 0.])['pmf'] == pytest.approx([.275, .725])
    assert confidence_mixture(base, components, [1000., -1000.])['pmf'] == pytest.approx([.6, .4])
    assert confidence_mixture(base, [[1, 0]], [-1000.])['pmf'] == pytest.approx(base)
    with pytest.raises(ValueError):
        confidence_mixture(base, components, [0.])
    with pytest.raises(ValueError):
        confidence_mixture(base, [[1]], [0.])


def test_comparison_arms_share_the_interval_machine_and_differ_only_in_selection():
    pmf, costs = [.1, .5, .1, .3], [1., 9., 1., 1.]
    arms = {policy: OrderedReview.create(pmf, costs, policy=policy) for policy in POLICIES}
    assert arms['probability'].state['checkpoint'] == 1
    assert arms['midpoint'].state['checkpoint'] == 1
    assert arms['scan'].state['checkpoint'] == 0
    assert arms['probability'].state['split'] is None and arms['dp'].state['split'] is not None
    for policy, review in arms.items():
        assert review.state['policy'] == policy
        review.operate('ready', now=0)
        review.operate('answer', now=1, answer='after')
        assert review.state['interval'] == [review.state['inspections'][0]['checkpoint']+1, 3]
        assert review.state['query_budget'] == 8 and review.state['seconds_budget'] is None
    assert arms['scan'].state['checkpoint'] == 1
    assert arms['probability'].state['checkpoint'] == 3
    with pytest.raises(ValueError, match='dp, probability, midpoint or scan'):
        OrderedReview.create(pmf, costs, policy='static')


def test_arm_selection_matches_the_offline_replay_policy():
    pmf, costs = [.2, .05, .4, .1, .25], [3., 1., 8., 2., 5.]
    for policy in POLICIES:
        review = OrderedReview.create(pmf, costs, policy=policy)
        search = Policy(pmf, costs, policy)
        for _ in range(4):
            index = search.next()
            assert review.state['checkpoint'] == index
            answer = ideal_answer(2, index)
            review.operate('ready', now=0)
            review.operate('answer', now=1, answer=answer)
            search.receive(index, answer)
            if search.done:
                break
        assert review.state['submitted'] == search.submitted == 2


def test_revisit_restores_interval_not_budget():
    review = OrderedReview.create([1]*5, [1]*5)
    initial = review.snapshot()
    review.operate("ready", now=10)
    review.operate("answer", now=12, answer="before")
    target = review.state["active_answers"][0]
    review.operate("ready", now=20)
    review.operate("answer", now=23, answer="uncertain")
    with patch("socrates.runtime.review._interval_dp", side_effect=AssertionError("No recomputation")):
        review.operate("revisit", now=25, target=target)
    assert review.state["interval"] == [0,4]
    assert review.state["checkpoint"] == initial["checkpoint"]
    assert review.state["seconds"] == 7
    assert review.state["queries"] == 2
    assert review.state["split"] == initial["split"]
    review.operate("ready", now=30)
    assert review.state["queries"] == 3


def test_singleton_pause_and_last_query():
    review = OrderedReview.create([1], [1], query_budget=1, seconds_budget=2)
    assert review.state["submitted"] is None
    review.operate("ready", now=10)
    review.operate("pause", now=11)
    review.operate("ready", now=50)
    review.operate("answer", now=60, answer="at")
    assert review.state["status"] == "resolved"
    assert review.state["queries"] == 1
    assert review.state["seconds"] == 11
    assert review.state["inspections"][0]["timing_valid"] is True


def test_answer_across_an_open_pause_keeps_judgment_and_flags_timing():
    review = OrderedReview.create([1], [1], query_budget=1)
    review.operate("ready", now=10)
    review.operate("pause", now=12)
    review.operate("answer", now=40, answer="at")
    assert review.state["status"] == "resolved" and review.state["submitted"] == 0
    inspection = review.state["inspections"][0]
    assert inspection["answer"] == "at" and inspection["timing_valid"] is False
    assert inspection["seconds"] == 2 and review.state["seconds"] == 2
    excluded = [e for e in review.state["events"] if e["kind"] == "excluded_interval"]
    assert len(excluded) == 1 and excluded[0]["seconds"] == 28


def test_eighth_check_and_zero_probability_interval():
    review = OrderedReview.create([2**-i for i in range(12)], [1]*12, seconds_budget=10)
    for i in range(8):
        review.operate("ready", now=i)
        review.operate("answer", now=20 if i==7 else i+.5, answer="at" if i==7 else "after")
    assert review.state["status"] == "resolved"
    assert review.state["queries"] == 8
    review = OrderedReview.create([1,0,0], [1,1,1])
    review.operate("ready", now=0)
    review.operate("answer", now=1, answer="after")
    assert review.state["checkpoint"] in (1,2)
    assert review.state["status"] == "active"


def test_uncertain_no_budget_and_invalid_costs():
    review = OrderedReview.create([1], [1], query_budget=1)
    review.operate("ready", now=0)
    review.operate("answer", now=1, answer="uncertain")
    assert review.state["status"] == "unresolved"
    with pytest.raises(ValueError):
        OrderedReview.create([1], [0])
    with pytest.raises(ValueError):
        OrderedReview.create([1], [math.inf])
