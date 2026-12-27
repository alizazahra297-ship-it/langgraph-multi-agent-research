"""LangGraph multi-agent research and report generation system.

A Supervisor Agent coordinates a Research Agent and a Summarization
Agent through a LangGraph workflow with a custom state schema, SQLite
checkpointing, and human-in-the-loop approval.
"""

from .config import Settings
from .service import ResearchService
from .state import ResearchState, initial_state

__all__ = ["ResearchService", "ResearchState", "Settings", "initial_state"]
__version__ = "1.0.0"
