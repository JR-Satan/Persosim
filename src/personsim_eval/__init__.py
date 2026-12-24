"""PersonSim evaluation runtime."""

from .aggregate_runner import AggregateLifelineRunner, AggregateRunConfig
from .aggregate_runtime import AggregateRuntimeBundle, load_aggregate_runtime

__all__ = [
    "AggregateLifelineRunner",
    "AggregateRunConfig",
    "AggregateRuntimeBundle",
    "load_aggregate_runtime",
    "__version__",
]

__version__ = "1.0.0"
