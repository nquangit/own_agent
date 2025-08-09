"""
A modular, extensible multi-agent system using LangChain and LangGraph.

This package provides a framework for building multi-agent systems with:
- Summarization agents for processing user input
- Planning agents for breaking down tasks
- Navigation agents for executing tasks
- Orchestration capabilities using LangGraph
"""

__version__ = "0.1.0"
__author__ = "Huỳnh Ngọc Quang"
__email__ = "nquang.it.04@gmail.com"

from .agents import SummarizerAgent, PlannerAgent, NavigatorAgent
from .core import Orchestrator

__all__ = [
    "SummarizerAgent",
    "PlannerAgent", 
    "NavigatorAgent",
    "Orchestrator",
]
