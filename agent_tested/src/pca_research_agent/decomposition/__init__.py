"""Scientific decomposition for prostate-cancer research questions."""

from typing import TYPE_CHECKING, Any

from pca_research_agent.decomposition.models import (
    GraphStatus,
    ResearchIntent,
    ResearchQuestionGraph,
)

if TYPE_CHECKING:
    from pca_research_agent.decomposition.service import ScientificDecomposer
    from pca_research_agent.decomposition.store import (
        DecompositionBundleSourceType,
        TaskDecompositionBundle,
        TaskDecompositionBundleStore,
        TaskDecompositionBundleStoreError,
    )

__all__ = [
    "DecompositionBundleSourceType",
    "GraphStatus",
    "ResearchIntent",
    "ResearchQuestionGraph",
    "ScientificDecomposer",
    "TaskDecompositionBundle",
    "TaskDecompositionBundleStore",
    "TaskDecompositionBundleStoreError",
]


def __getattr__(name: str) -> Any:
    """Load store/service exports without coupling prompt-only provider imports."""

    if name == "ScientificDecomposer":
        from pca_research_agent.decomposition.service import ScientificDecomposer

        value: Any = ScientificDecomposer
    elif name in {
        "DecompositionBundleSourceType",
        "TaskDecompositionBundle",
        "TaskDecompositionBundleStore",
        "TaskDecompositionBundleStoreError",
    }:
        from pca_research_agent.decomposition import store

        value = getattr(store, name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value
