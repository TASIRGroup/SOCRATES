"""Distribution algebra of the prior readout.

The direct read, the alternative proposals and the per-action verifications are
combined into one probability mass function over the recorded actions, then
smoothed toward uniform in proportion to the readout's normalized entropy. The
mixture weights are functions of the confidence logits themselves, and the
readout performs no optimizer updates."""

import math


def normalize(values):
    values = list(map(float, values))
    if not values or any(not math.isfinite(v) or v < 0 for v in values) or sum(values) <= 0:
        raise ValueError("Invalid probability vector")
    return [v/sum(values) for v in values]


def softmax(scores):
    scores = list(map(float, scores))
    if not scores or not all(math.isfinite(v) for v in scores):
        raise ValueError("Scores must be finite and nonempty")
    peak = max(scores)
    return normalize([math.exp(v-peak) for v in scores])


def combine(base, components, support):
    base = normalize(base)
    if len(components) != len(support) or any(len(c) != len(base) for c in components):
        raise ValueError("Event and action dimensions differ")
    if not components:
        return base
    components = [normalize(c) for c in components]
    weights = softmax(support)
    return normalize([.5*p + .5*sum(w*c[i] for w, c in zip(weights, components))
                      for i, p in enumerate(base)])


def confidence_mixture(base, components, support):
    base = normalize(base)
    if len(components) != len(support) or any(len(c) != len(base) for c in components):
        raise ValueError("Event and action dimensions differ")
    components = [normalize(c) for c in components]
    weights = softmax(support) if components else []
    masses = [.5*w*(math.exp(min(q, 0))/(1+math.exp(-abs(q))))
              for w, q in zip(weights, support)]
    used = sum(masses)
    pmf = normalize([(1-used)*p + sum(a*c[i] for a, c in zip(masses, components))
                     for i, p in enumerate(base)])
    return dict(pmf=pmf, event_weights=weights, event_masses=masses, base_weight=1-used,
                mixture="confidence_discount_return_unused_mass_to_Direct", optimizer_updates=0)


def smooth(pmf):
    p = normalize(pmf)
    if len(p) == 1:
        return [1.]
    entropy = -sum(v*math.log(v) for v in p if v)/math.log(len(p))
    alpha = .2 * max(0., min(1., 1.-entropy))
    return [(1-alpha)*v + alpha/len(p) for v in p]
