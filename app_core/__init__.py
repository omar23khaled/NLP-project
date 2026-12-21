"""Small shared core for retrieval, grounded RAG, and the bounded agent."""

from .agent import run_agent
from .retrieval import KnowledgeBase

__all__ = ["KnowledgeBase", "run_agent"]
