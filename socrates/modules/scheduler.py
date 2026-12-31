"""Expected-cost table for ordered interval search.

For every interval of candidate actions the recurrence weighs the cost of
inspecting one checkpoint against the probability-weighted cost of the two
subintervals a directional answer leaves behind. Filling the table by increasing
interval width yields the expected cost and the minimizing checkpoint for each
interval, which the review runtime reads as its selection rule."""

import math


def _interval_dp(q, costs, n):
    prefix = [0.] * (n + 1)
    for i in range(1, n + 1):
        prefix[i] = prefix[i - 1] + q[i]
    opt = [[0.] * (n + 2) for _ in range(n + 2)]
    split = [[0] * (n + 2) for _ in range(n + 2)]
    for width in range(1, n + 1):
        for left in range(1, n - width + 2):
            right = left + width - 1
            mass = prefix[right] - prefix[left - 1]
            best = math.inf
            for i in range(left, right + 1):
                pl = (prefix[i - 1] - prefix[left - 1]) / mass if mass > 0 else (i-left)/width
                pr = (prefix[right] - prefix[i]) / mass if mass > 0 else (right-i)/width
                value = costs[i] + pl * opt[left][i-1] + pr * opt[i+1][right]
                if value < best and not math.isclose(value, best, rel_tol=1e-12, abs_tol=1e-12):
                    best, split[left][right] = value, i
            opt[left][right] = best
    return opt, split
