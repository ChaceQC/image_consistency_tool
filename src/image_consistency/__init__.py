from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

from .compare import compare_images
from .queue_index import PhotoQueueIndex, QueueCheckResult, QueueEntry
from .session import ComparisonSession
from .sscd import DescriptorEncoder, SSCDEncoder
from .types import CanonicalizationConfig, ComparisonResult, FeatureConfig

if TYPE_CHECKING:
    from .probability import (
        ProbabilityModel,
        load_probability_model,
        train_probability_model,
    )

__all__ = [
    "CanonicalizationConfig",
    "ComparisonSession",
    "ComparisonResult",
    "DescriptorEncoder",
    "FeatureConfig",
    "PhotoQueueIndex",
    "ProbabilityModel",
    "QueueCheckResult",
    "QueueEntry",
    "SSCDEncoder",
    "compare_images",
    "load_probability_model",
    "train_probability_model",
]

__version__ = "1.4.0.dev0"

_LAZY_PROBABILITY_EXPORTS = {
    "ProbabilityModel",
    "load_probability_model",
    "train_probability_model",
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_PROBABILITY_EXPORTS:
        probability = import_module(".probability", __name__)
        value = getattr(probability, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _LAZY_PROBABILITY_EXPORTS)
