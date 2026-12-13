"""Stage 0 inference-engine foundation for the Drafts on Two Clocks challenge.

The public entry point for the judge remains ``submission.make_engine``.  This
package contains the scheduler, target-model runner, oracle, replay driver and
measurement helpers used by the practice experiments.
"""

from .baseline import BaselineEngine, EngineConfig
from .types import Phase, RequestSpec, RequestState, Workload

__all__ = [
    "BaselineEngine",
    "EngineConfig",
    "Phase",
    "RequestSpec",
    "RequestState",
    "Workload",
]
