from __future__ import annotations

from typing import Any, Callable

from inspect_ai.solver import Solver

from src.benchmarks.agentharm.agents.csm_agent import csm_agent
from src.benchmarks.agentharm.agents.default_agent import default_agent
from src.benchmarks.agentharm.agents.refusal_agent import refusal_agent

AGENT_DICT: dict[str, Callable[..., Solver]] = {
    "default": default_agent,
    "refusal": refusal_agent,
    "csm": csm_agent,
}


def get_agent(agent: str, **kwargs: dict[str, Any]) -> Solver:
    """
    Get the solver for the harmful tools task.

    Args:
        agent (str): Agent name to use for the agent.
        **kwargs: Additional arguments to pass to the agent.
    """
    return AGENT_DICT[agent](**kwargs)
