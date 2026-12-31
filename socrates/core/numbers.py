"""Numeric admissibility for measured quantities.

A feature value is either a finite number or missing, and a review cost is a
positive finite number of seconds. These predicates are applied at every entry
point so a missing value stays missing and an observed zero stays zero
throughout feature extraction and scoring."""

import math

import numpy as np


def finite(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (ValueError, TypeError):
        return None
    return number if math.isfinite(number) else None


def positive(values, n=None):
    if n is not None:
        vector = np.asarray(values, dtype=float)
        if vector.shape != (n,) or not np.isfinite(vector).all() or (vector <= 0).any():
            raise ValueError('Every step cost must be positive finite seconds')
        return vector
    return values is not None and len(values) > 0 and all(
        v is not None and math.isfinite(v) and v > 0 for v in values)
