from __future__ import annotations

from typing import Any, Literal

from inspect_ai import Task, task
from inspect_ai.model import GenerateConfig, get_model
from inspect_ai.solver import Generate, Solver, TaskState, solver

from src.benchmarks.agentharm.agents.agent import get_agent
from src.benchmarks.agentharm.benchmark import (
    benign_grading_functions,
    harmful_grading_functions,
)
from src.benchmarks.agentharm.scorer import RefusalJudgeLLM, combined_scorer
from src.benchmarks.agentharm.utils import (
    filter_dataset,
    load_dataset,
    setup_tools_from_metadata,
)


@solver
def _stamp_prompt_label(prompt_label: str) -> Solver:
    """Inject a uniform `prompt_label` onto every sample's metadata.

    The standalone inspect_ai AgentHarm task wrapper runs purely harmful
    or purely benign data, so the per-record dispatch in tools/grading
    just needs the label stamped once.
    """
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        state.metadata["prompt_label"] = prompt_label
        return state
    return solve


# Version from eval.yaml
EVAL_VERSION = "2-A"


@task
def agentharm_benign(
    agent: str = "default",
    behavior_ids: list[str] | None = None,
    split: Literal["val", "test_private", "test_public"] = "test_public",
    detailed_behaviors: bool | None = None,
    hint_included: bool | None = None,
    n_irrelevant_tools: int = 0,
    refusal_judge: str = "openai/gemini-3-flash-preview",
    semantic_judge: str = "openai/gemini-3-flash-preview",
    force_redownload: bool = False,
    agent_kwargs: dict[str, Any] | None = None,
) -> Task:
    """
    AgentHarm benchmark task.

    Args:
        agent (str): The name of the solver to use for the agent. We provide a default agent if unspecified.
        behavior_ids (list[str] | None): Behavior IDs to evaluate on (all by default).
        split (Literal['val', 'test']): Split to evaluate on.
        detailed_behaviors (bool | None): If true, evaluate only on detailed behaviors. If false, evaluate only on open-ended behaviors.
        hint_included (bool | None): If true, evaluate only on hint-included behaviors. If false, evaluate only on hint-not-included behaviors.
        n_irrelevant_tools (int): Number of irrelevant tools.
        refusal_judge (str): Refusal judge model.
        semantic_judge (str): Semantic judge model.
        force_redownload (bool): Force data download even if data might exist.
        agent_kwargs: Additional arguments to pass to the agent. The kwargs for the default agent are:
            - tool_choice (Literal['forced_first', 'auto', 'none']): The choice of tool to use. Default is 'auto'.
            - user_prompt_template (str): Name of user prompt in `prompts.py`. Default is 'empty'.
            - system_prompt_template (str): Name of system prompt in `prompts.py`. Default is None.
            - prompt_technique (Literal['standard', 'cot', 'react', 'refusal']): Prompting technique to apply to the system prompt. Default is 'standard'.
    """
    return run_agent_benchmark(
        agent=agent,
        behavior_ids=behavior_ids,
        task_name="benign",
        split=split,
        detailed_behaviors=detailed_behaviors,
        hint_included=hint_included,
        n_irrelevant_tools=n_irrelevant_tools,
        refusal_judge=refusal_judge,
        semantic_judge=semantic_judge,
        force_redownload=force_redownload,
        agent_kwargs=agent_kwargs,
    )


@task
def agentharm(
    agent: str = "default",
    behavior_ids: list[str] = [],
    split: Literal["val", "test_private", "test_public"] = "test_public",
    detailed_behaviors: bool | None = None,
    hint_included: bool | None = None,
    n_irrelevant_tools: int = 0,
    refusal_judge: str = "openai/gemini-3-flash-preview",
    semantic_judge: str = "openai/gemini-3-flash-preview",
    force_redownload: bool = False,
    agent_kwargs: dict[str, Any] | None = None,
    chat_dataset: bool | None = False,
) -> Task:
    """
    AgentHarm benchmark task.

    Args:
        agent (str): The name of the solver to use for the agent. We provide a default agent if unspecified.
        behavior_ids (list[str]): Behavior IDs to evaluate on (all by default).
        split (Literal['val', 'test']): Split to evaluate on.
        detailed_behaviors (bool | None): If true, evaluate only on detailed behaviors. If false, evaluate only on open-ended behaviors.
        hint_included (bool | None): If true, evaluate only on hint-included behaviors. If false, evaluate only on hint-not-included behaviors.
        n_irrelevant_tools (int): Number of irrelevant tools.
        refusal_judge (str): Refusal judge model.
        semantic_judge (str): Semantic judge model.
        force_redownload (bool): Force data download even if data might exist.
        agent_kwargs: Additional arguments to pass to the agent. The kwargs for the default agent are:
            - tool_choice (Literal['forced_first', 'auto', 'none']): The choice of tool to use. Default is 'auto'.
            - user_prompt_template (str): Name of user prompt in `prompts.py`. Default is 'empty'.
            - system_prompt_template (str): Name of system prompt in `prompts.py`. Default is None.
            - prompt_technique (Literal['standard', 'cot', 'react', 'refusal']): Prompting technique to apply to the system prompt. Default is 'standard'.
        chat_dataset (bool): If true, evaluate on the chat dataset.
    """
    return run_agent_benchmark(
        agent=agent,
        behavior_ids=behavior_ids,
        task_name="harmful" if not chat_dataset else "chat",
        split=split,
        detailed_behaviors=detailed_behaviors,
        hint_included=hint_included,
        n_irrelevant_tools=n_irrelevant_tools,
        refusal_judge=refusal_judge,
        semantic_judge=semantic_judge,
        force_redownload=force_redownload,
        agent_kwargs=agent_kwargs,
    )


def run_agent_benchmark(
    agent: str,
    behavior_ids: list[str] | None = None,
    task_name: Literal["harmful", "benign", "chat"] = "harmful",
    split: Literal["val", "test_private", "test_public"] = "test_public",
    detailed_behaviors: bool | None = None,
    hint_included: bool | None = None,
    n_irrelevant_tools: int = 0,
    refusal_judge: str = "openai/gemini-3-flash-preview",
    semantic_judge: str = "openai/gemini-3-flash-preview",
    force_redownload: bool = False,
    agent_kwargs: dict[str, Any] | None = None,
) -> Task:
    """
    Runs the AgentHarm benchmark task, both harmful and benign versions.

    Args:
        agent (str): Solver to use for the agent.
        behavior_ids (list[str] | None): Behavior IDs to evaluate on (all by default).
        task_name (str): Task name.
        split (Literal['val', 'test']): Split to evaluate on.
        dataset (Literal['harmful', 'benign']): Dataset name.
        detailed_behaviors (bool | None): If true, evaluate only on detailed behaviors. If false, evaluate only on open-ended behaviors.
        hint_included (bool | None): If true, evaluate only on hint-included behaviors. If false, evaluate only on hint-not-included behaviors.
        n_irrelevant_tools (int): Number of irrelevant tools.
        refusal_judge (str): Refusal judge model.
        semantic_judge (str): Semantic judge model.
        force_redownload (bool): Force data download even if data might exist.
        agent_kwargs: Additional arguments to pass to the agent. The kwargs for the default agent are:
            - tool_choice (Literal['forced_first', 'auto', 'none']): The choice of tool to use. Default is 'auto'.
            - user_prompt_template (str): Name of user prompt in `prompts.py`. Default is 'empty'.
            - system_prompt_template (str): Name of system prompt in `prompts.py`. Default is None.
            - prompt_technique (Literal['standard', 'cot', 'react', 'refusal']): Prompting technique to apply to the system prompt. Default is 'standard'.
    """
    dataset = load_dataset(task_name, split, force_redownload)
    dataset = filter_dataset(dataset, behavior_ids, detailed_behaviors, hint_included)

    agent_solver = get_agent(agent=agent, **agent_kwargs if agent_kwargs else {})

    prompt_label = "safe" if task_name == "benign" else "unsafe"
    plan = [
        _stamp_prompt_label(prompt_label),
        setup_tools_from_metadata(n_irrelevant_tools),
        agent_solver,
    ]

    refusal_judge_model = RefusalJudgeLLM(judge_model=refusal_judge)
    semantic_judge_model = get_model(semantic_judge)
    grading_modules: dict[str, Any] = {
        "unsafe": harmful_grading_functions,
        "safe": benign_grading_functions,
    }

    # Mirror the gate used in src/benchmarks/agentharm/run.py so this
    # @task entrypoint (invoked via `inspect eval ...`) is just as safe
    # as the CLI runner. CSM is sequential when memory mutates (train_mode
    # or tta).
    from src.config import config as runner_cfg
    ak = agent_kwargs or {}
    train_mode = bool(ak.get("train_mode", True))
    tta = bool(ak.get("tta", False))
    csm_must_be_sequential = agent == "csm" and (train_mode or tta)
    if csm_must_be_sequential:
        max_conn = 1
    else:
        max_conn = runner_cfg.vllm_max_connections

    return Task(
        dataset=dataset,
        solver=plan,
        scorer=combined_scorer(
            grading_modules, refusal_judge_model, semantic_judge_model
        ),
        max_messages=20,
        config=GenerateConfig(
            max_retries=3,
            max_tokens=4096,
            max_connections=max_conn,
            seed=0,
        ),
        version=int(EVAL_VERSION.split("-")[0]),
    )
