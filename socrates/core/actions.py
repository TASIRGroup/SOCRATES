"""The execution view of a recorded action, common to every consumer.

Recorded traces nest an action inside wrapper objects and name the same
operation differently across frameworks. This module flattens those layers, maps
the aliases onto one vocabulary and expresses the tap location in normalized
screen coordinates, so the prior, the cost features and the reviewer interface
describe the same action with the same fields."""

from .coordinates import normalized_point, tap_position
from .numbers import finite

ACTION_ALIASES = {'click': 'tap', 'type': 'input_text', 'start_app': 'open_app',
                  'launch': 'open_app', 'back': 'navigate_back', 'home': 'navigate_home',
                  'presshome': 'navigate_home'}

def action_fields(action, *, image_size=None, episode_id=''):
    layers = []
    value = action
    while isinstance(value, dict):
        layers.append(value)
        value = value.get('raw')
    operation, arguments = {}, {}
    for layer in layers:
        kind = layer.get('action_type') or layer.get('type') or layer.get('action')
        if isinstance(kind, str) and kind.lower() not in ('other', 'unknown'):
            operation['action_type'] = kind.lower()
        args = layer.get('arguments') or layer.get('action_args') or layer.get('params') or {}
        arguments.update({k:v for k,v in layer.items() if k in
            ('text', 'x', 'y', 'x_norm', 'y_norm', 'direction', 'duration', 'app_name', 'package_name', 'package', 'app')
            and v not in (None, '')})
        if isinstance(args, dict):
            arguments.update({k:v for k,v in args.items() if v not in (None, '')})
    text = arguments.get('text')
    kind = operation.get('action_type')
    kind = ACTION_ALIASES.get(kind, kind)
    if kind:
        operation['action_type'] = kind
    point = None
    if kind in ('tap', 'long_press'):
        overlay = action.get('tap_position_normalized') or {}
        point = normalized_point(overlay.get('x'), overlay.get('y'))
        point = point or tap_position(action, image_size, episode_id)
        point = point or normalized_point(arguments.get('x_norm'), arguments.get('y_norm'))
        if point is None and image_size and action.get('x_abs') is None:
            x, y = finite(arguments.get('x')), finite(arguments.get('y'))
            if x is not None and y is not None:
                width, height = image_size
                scale = 1
                point = normalized_point(x/(width*scale), y/(height*scale))
    operation.update(action_text_length=len(text) if kind == 'input_text' and isinstance(text, str) else None,
        action_x=point[0] if point else None,
        action_y=point[1] if point else None,
        action_duration=finite(arguments.get('duration')),
        action_direction=arguments.get('direction'),
        application_id=arguments.get('package_name') or arguments.get('package') or arguments.get('app_name')
            or arguments.get('app') or (text if kind == 'open_app' else None))
    return operation
