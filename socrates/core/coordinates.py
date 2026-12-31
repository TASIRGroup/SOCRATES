"""Screen coordinates expressed on the unit square.

Device resolutions differ across recorded episodes, so a tap location is carried
as a fraction of the screenshot it was made on. A normalized point is accepted
only inside the unit interval, and absolute pixels are converted with the
dimensions of the image they refer to, which keeps a location comparable across
episodes and usable as a model input."""

import json
import math
from pathlib import Path


def image_dimensions(reference):
    if not reference:
        return None
    if reference and Path(reference).is_file():
        from PIL import Image
        with Image.open(reference) as image:
            return image.size
    return None


def normalized_point(x, y):
    return (float(x), float(y)) if all(
        isinstance(v, (int, float)) and not isinstance(v, bool)
        and math.isfinite(v) and 0 <= v <= 1 for v in (x, y)) else None


def tap_position(raw, image_size=None, episode_id=''):
    direct = normalized_point(raw.get('x_norm'), raw.get('y_norm'))
    if direct:
        return direct
    value = raw
    while isinstance(value, dict):
        answer = value.get('answer')
        if isinstance(answer, str):
            try:
                position = json.loads(answer).get('position')
                if isinstance(position, list) and len(position) == 2:
                    point = normalized_point(*position)
                    if point:
                        return point
            except (ValueError, AttributeError, TypeError):
                pass
        value = value.get('raw')
    if image_size:
        x, y = raw.get('x_abs'), raw.get('y_abs')
        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
            width, height = image_size
            scale = 1
            return normalized_point(x / (width * scale), y / (height * scale))
    return None
