"""Prostate Cancer Research Agent core package."""

from pca_research_agent.dispatcher.models import (
    ConversationContext,
    DispatchDecision,
    DispatchRequest,
    DispatchRoute,
    DispatchStatus,
    InputMode,
)
from pca_research_agent.dispatcher.service import Dispatcher
from pca_research_agent.schema_validation import require_format_support

require_format_support()

__all__ = [
    "ConversationContext",
    "DispatchDecision",
    "DispatchRequest",
    "DispatchRoute",
    "DispatchStatus",
    "Dispatcher",
    "InputMode",
]

__version__ = "0.1.0.dev0"
