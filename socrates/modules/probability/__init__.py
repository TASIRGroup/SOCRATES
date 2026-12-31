"""MTransition: the vision-language prior over which action is the root.

The public surface is the local model backend, the single-token action-code
registry, the evidence rendering, the query schedule and the distribution
algebra that combines the readouts into one probability per recorded action."""

from .backend import FrozenQwen
from .config import MODEL_NAME
from .distribution import combine, confidence_mixture, normalize, smooth, softmax
from .evidence import trajectory_content
from .inference import infer
from .registry import StepCodeRegistry
