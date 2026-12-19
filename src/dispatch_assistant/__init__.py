"""LLM assistant for scenario analysis on a power dispatch model."""

from importlib.metadata import version

from .data import Scenario, base_scenario
from .model import Run, solve
from .tools import Session

__version__ = version("dispatch-assistant")

__all__ = ["Run", "Scenario", "Session", "__version__", "base_scenario", "solve"]
