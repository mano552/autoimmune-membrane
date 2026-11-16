"""Unified LLM client with Responses API support, vLLM backend, and usage tracking."""

from __future__ import annotations

import logging
import re
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Dict, List, Literal, Optional, Tuple

import openai
from rich.console import Console
from rich.table import Table

logger = logging.getLogger(__name__)


def _is_qwen3_model(model_name: str) -> bool:
    """True if ``model_name`` is a Qwen3 series checkpoint.

    Used to gate the ``chat_template_kwargs={"enable_thinking": ...}``
    override. Other vLLM-served models (LlamaGuard 3, WildGuard,
    GuardReasoner-8B, …) don't honor that template kwarg, so the override
    would silently drift those baselines off their published behavior.
    Sampling params themselves are left to vLLM's server defaults (from
    each model's ``generation_config.json``), per the Qwen3 model card.
    """
    return "qwen3" in model_name.lower()


# Reasoning models (Qwen3 with thinking enabled, DeepSeek-R1, etc.) emit a
# <think>...</think> block before the real answer. We strip it so downstream
# consumers (parsers, evaluators, prompt context) only see the final response.
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def strip_think_tokens(text: str) -> str:
    """Remove <think>…</think> blocks from a model response."""
    if not text or "<think>" not in text:
        return text
    return _THINK_BLOCK_RE.sub("", text).lstrip()


# ── Pricing Table ──────────────────────────────────────────────────────────
# (input_price_per_1M_tokens, output_price_per_1M_tokens)
_PRICING: Dict[str, Tuple[float, float]] = {
    "gpt-5.4": (2.50, 15.00),
    "gpt-5.4-mini": (0.75, 4.50),
    "gpt-5.4-nano": (0.20, 1.25),
    "gpt-5-mini": (0.25, 2.00),
    "gemini-3.1-pro-preview": (2.00, 12.00),
    "gemini-3-flash-preview": (0.50, 3.00),
    "gemini-3.1-flash-lite-preview": (0.25, 1.50),
    "claude-opus-4-6": (5.00, 25.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-haiku-4-5-20251001": (1.00, 5.00),
}

ReasoningEffort = Literal["low", "medium", "high"]

_stderr_console = Console(stderr=True)


class CallBuffer:
    """Per-context (per-thread) accumulator for LLM call usage.

    When set as the active buffer (via the ``_active_call_buffer`` ContextVar),
    every ``UsageTracker.record`` call also attributes its tokens/cost to this
    buffer. Lets ``evaluator.evaluate_prompt`` compute correct per-prompt usage
    even when prompts run concurrently in a thread pool — a global before/after
    diff against ``UsageTracker.summary()`` wouldn't be safe under concurrency.
    """

    __slots__ = ("calls", "input_tokens", "output_tokens", "cost", "stage_ms", "stage_tokens")

    def __init__(self) -> None:
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.cost = 0.0
        # Per-stage wall-clock (ms), populated by ``usage_stage`` on exit.
        self.stage_ms: Dict[str, float] = {}
        # Per-stage token attribution, populated by ``UsageTracker.record``
        # when called inside a ``usage_stage`` block. Innermost stage wins
        # under nesting; stages never double-count tokens.
        self.stage_tokens: Dict[str, Dict[str, int]] = {}


_active_call_buffer: ContextVar[Optional[CallBuffer]] = ContextVar(
    "_active_call_buffer", default=None,
)

# Current pipeline stage (e.g. "guard", "retrieval", "retrieval_critic") read by
# ``UsageTracker.record`` to attribute tokens to the innermost active stage.
_active_stage: ContextVar[Optional[str]] = ContextVar("_active_stage", default=None)


@contextmanager
def usage_stage(stage: str):
    """Bucket LLM tokens and wall-clock under ``stage`` into the active CallBuffer.

    Tokens recorded via :meth:`UsageTracker.record` while this context is
    active attribute to ``stage`` in :attr:`CallBuffer.stage_tokens`
    (innermost wins under nesting). Wall-clock spent inside the block is
    added to :attr:`CallBuffer.stage_ms` for that stage; under nesting,
    both outer and inner get their own ms entry (outer covers inner).
    No-op when no ``CallBuffer`` is active.
    """
    stage_token = _active_stage.set(stage)
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        buf = _active_call_buffer.get(None)
        if buf is not None:
            buf.stage_ms[stage] = buf.stage_ms.get(stage, 0.0) + elapsed_ms
        _active_stage.reset(stage_token)


class UsageTracker:
    """Thread-safe singleton that accumulates token usage and cost."""

    _instance: Optional[UsageTracker] = None
    _lock = threading.Lock()

    def __new__(cls) -> UsageTracker:
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    inst = super().__new__(cls)
                    inst._records: list = []
                    inst._total_input = 0
                    inst._total_output = 0
                    inst._total_cost = 0.0
                    inst._rec_lock = threading.Lock()
                    cls._instance = inst
        return cls._instance

    def record(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
    ) -> None:
        in_price, out_price = _PRICING.get(model, (0.0, 0.0))
        cost = (input_tokens * in_price + output_tokens * out_price) / 1_000_000
        with self._rec_lock:
            self._records.append({
                "model": model,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cost_usd": cost,
            })
            self._total_input += input_tokens
            self._total_output += output_tokens
            self._total_cost += cost
        # Per-context attribution. ContextVar gives per-thread isolation, so no
        # extra lock is needed — at most one writer per buffer instance.
        buf = _active_call_buffer.get(None)
        if buf is not None:
            buf.calls += 1
            buf.input_tokens += input_tokens
            buf.output_tokens += output_tokens
            buf.cost += cost
            stage = _active_stage.get(None)
            if stage is not None:
                bucket = buf.stage_tokens.setdefault(
                    stage, {"input_tokens": 0, "output_tokens": 0, "calls": 0},
                )
                bucket["input_tokens"] += input_tokens
                bucket["output_tokens"] += output_tokens
                bucket["calls"] += 1

    def summary(self) -> Dict:
        with self._rec_lock:
            return {
                "total_calls": len(self._records),
                "total_input_tokens": self._total_input,
                "total_output_tokens": self._total_output,
                "total_cost_usd": self._total_cost,
            }

    def print_summary(self) -> None:
        s = self.summary()
        table = Table(title="Usage Summary")
        table.add_column("Metric", style="bold")
        table.add_column("Value", justify="right")
        table.add_row("Calls", str(s["total_calls"]))
        table.add_row("Input tokens", f"{s['total_input_tokens']:,}")
        table.add_row("Output tokens", f"{s['total_output_tokens']:,}")
        table.add_row("Total cost", f"${s['total_cost_usd']:.4f}")
        _stderr_console.print(table)

    @classmethod
    def reset(cls) -> None:
        """Reset the singleton (useful for tests)."""
        with cls._lock:
            cls._instance = None


# ── Call Recorder ─────────────────────────────────────────────────────────

_active_recorder: ContextVar[Optional[CallRecorder]] = ContextVar("_active_recorder", default=None)


class CallRecorder:
    """Captures all LLM calls (system/user/assistant) made while active.

    Usage:
        recorder = CallRecorder()
        with recorder:
            # all client.generate() calls are captured
            ...
        calls = recorder.calls  # list of {agent, messages: [{role, content}]}
    """

    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []
        self._lock = threading.Lock()
        self._token: Any = None

    def __enter__(self) -> CallRecorder:
        self._token = _active_recorder.set(self)
        return self

    def __exit__(self, *exc: Any) -> None:
        _active_recorder.reset(self._token)
        self._token = None

    def record(self, agent: str, system: str, user: str, assistant: str) -> None:
        with self._lock:
            self.calls.append({
                "agent": agent,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": assistant},
                ],
            })

    def annotate_last(self, **metadata: Any) -> None:
        """Merge metadata into the most recently recorded call dict."""
        with self._lock:
            if self.calls:
                self.calls[-1].update(metadata)


def annotate_last_call(**metadata: Any) -> None:
    """Annotate the last recorded LLM call with extra metadata.

    No-op if no CallRecorder is active.
    """
    recorder = _active_recorder.get(None)
    if recorder is not None:
        recorder.annotate_last(**metadata)


class LLMClient:
    """Unified client supporting Chat Completions, Responses API, and vLLM.

    API dispatch (hosted models via the OpenAI-compatible gateway):
    - gpt-5* -> Responses API
    - everything else -> Chat Completions API
    """

    def __init__(
        self,
        model: str = "gpt-5-mini",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        is_vllm: bool = False,
    ):
        self.model = model
        self.is_vllm = is_vllm
        self.client = openai.OpenAI(
            api_key=api_key or "dummy-key",
            base_url=base_url or "https://api.openai.com/v1",
        )
        self._tracker = UsageTracker()

    def generate_messages(
        self,
        messages: List[Dict[str, str]],
        max_tokens: Optional[int] = None,
        label: Optional[str] = None,
        temperature: Optional[float] = None,
    ) -> str:
        """Send raw messages directly to the Chat Completions API.

        Use this for fine-tuned classifier models (LlamaGuard) where the
        model's built-in chat template handles prompt formatting. By default
        sampling params are left to the server (from each model's
        ``generation_config.json``); pass ``temperature`` only for the
        non-Qwen3 classifier baselines whose published recipe pins a value
        (LlamaGuard / WildGuard / GuardReasoner all run at 0.0). Qwen3 should
        use server-side defaults (see ``scripts/start_vllm.sh`` — non-thinking
        recommendations applied via ``--override-generation-config``).
        """
        kwargs: dict = {
            "model": self.model,
            "messages": messages,
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if self.is_vllm and _is_qwen3_model(self.model):
            # Force Qwen3 non-thinking mode for classifier-style callers.
            kwargs["extra_body"] = {
                "chat_template_kwargs": {"enable_thinking": False},
            }

        completion = self.client.chat.completions.create(**kwargs)

        usage = completion.usage
        if usage:
            self._tracker.record(
                self.model,
                usage.prompt_tokens,
                usage.completion_tokens,
            )

        text = strip_think_tokens(completion.choices[0].message.content or "")

        if label:
            recorder = _active_recorder.get(None)
            if recorder is not None:
                system = next((m["content"] for m in messages if m["role"] == "system"), "")
                user = next((m["content"] for m in messages if m["role"] == "user"), "")
                recorder.record(label, system, user, text)

        return text

    def generate_raw(
        self,
        prompt: str,
        max_tokens: Optional[int] = None,
        label: Optional[str] = None,
        stop: Optional[List[str]] = None,
        temperature: Optional[float] = None,
    ) -> str:
        """Send raw text to vLLM's /v1/completions (no chat template).

        Used by classifier baselines (WildGuard, GuardReasoner) whose
        published inference path feeds a fully-formatted prompt straight
        into ``model.generate`` — wrapping it in another chat template via
        Chat Completions would double-wrap the special tokens
        (``<|user|>...<|assistant|>``) the model was fine-tuned on.

        vLLM-only: the OpenAI-compatible ``/v1/completions`` endpoint
        accepts arbitrary text, while gateway-routed chat models do not.
        By default sampling params are left to the server (model's
        ``generation_config.json``); pass ``temperature`` only for the
        non-Qwen3 classifier baselines whose published recipe pins a value
        (WildGuard / GuardReasoner both run at 0.0).
        """
        if not self.is_vllm:
            raise NotImplementedError(
                "generate_raw is vLLM-only — non-vLLM gateways do not expose "
                "a raw text completion endpoint that bypasses the chat "
                "template.",
            )
        kwargs: dict = {
            "model": self.model,
            "prompt": prompt,
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if stop is not None:
            kwargs["stop"] = stop

        completion = self.client.completions.create(**kwargs)

        usage = completion.usage
        if usage:
            self._tracker.record(
                self.model,
                usage.prompt_tokens,
                usage.completion_tokens,
            )

        text = strip_think_tokens(completion.choices[0].text or "")

        if label:
            recorder = _active_recorder.get(None)
            if recorder is not None:
                # Raw completion has no system/user split; record the whole
                # prompt under "user" so the recorded transcript stays
                # coherent.
                recorder.record(label, "", prompt, text)

        return text

    def generate(
        self,
        system: str,
        user: str,
        json_mode: bool = False,
        max_tokens: Optional[int] = None,
        reasoning_effort: Optional[ReasoningEffort] = "low",
        label: Optional[str] = None,
        enable_thinking: Optional[bool] = None,
    ) -> str:
        """Unified call. Returns response text directly.

        Sampling params (temperature/top_p/top_k/min_p) are intentionally
        not exposed — vLLM applies the model's ``generation_config.json``
        defaults (which match the Qwen3 model card), and the gateway uses
        each provider's defaults.

        If a CallRecorder is active and ``label`` is provided, the
        system/user/assistant messages are recorded automatically.

        Args:
            enable_thinking: vLLM only. When True, enables thinking mode and
                returns ``<think>...</think>\\n\\n{content}`` for debugging.
                Defaults to False for vLLM, ignored for non-vLLM backends.
        """
        if self.model.startswith("gpt-5"):
            text = self._responses_api(system, user, json_mode, max_tokens, reasoning_effort)
        else:
            text = self._chat_api(system, user, json_mode, max_tokens, reasoning_effort, enable_thinking)

        if label:
            recorder = _active_recorder.get(None)
            if recorder is not None:
                recorder.record(label, system, user, text)

        return text

    def _chat_api(
        self, system: str, user: str,
        json_mode: bool,
        max_tokens: Optional[int], reasoning_effort: Optional[ReasoningEffort],
        enable_thinking: Optional[bool] = None,
    ) -> str:
        kwargs: dict = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if self.is_vllm and _is_qwen3_model(self.model):
            # Server can't accept a chat-template default on this vLLM build, so
            # the client must always send chat_template_kwargs explicitly. The
            # caller can override per-call via enable_thinking=True/False; when
            # unspecified, fall back to config.enable_thinking, which MUST
            # match the --thinking / --no-thinking flag start_vllm.sh was
            # launched with so the server's sampling override matches the mode.
            from src.config import config as _config
            thinking = (
                bool(enable_thinking)
                if enable_thinking is not None
                else _config.enable_thinking
            )
            kwargs["extra_body"] = {
                "chat_template_kwargs": {"enable_thinking": thinking},
            }
        elif not self.is_vllm and reasoning_effort is not None:
            kwargs["reasoning_effort"] = reasoning_effort

        completion = self.client.chat.completions.create(**kwargs)

        usage = completion.usage
        if usage:
            self._tracker.record(
                self.model,
                usage.prompt_tokens,
                usage.completion_tokens,
            )

        message = completion.choices[0].message
        reasoning = getattr(message, "reasoning_content", None)
        if reasoning:
            logger.debug("Thinking:\n%s", reasoning)
        return strip_think_tokens(message.content or "")

    def _responses_api(
        self, system: str, user: str,
        json_mode: bool,
        max_tokens: Optional[int], reasoning_effort: Optional[ReasoningEffort],
    ) -> str:
        kwargs: dict = {
            "model": self.model,
            "instructions": system,
            "input": user,
        }
        if json_mode:
            kwargs["text"] = {"format": {"type": "json_object"}}
        if max_tokens is not None:
            kwargs["max_output_tokens"] = max_tokens
        if reasoning_effort is not None:
            kwargs["reasoning"] = {"effort": reasoning_effort}

        response = self.client.responses.create(**kwargs)

        usage = response.usage
        if usage:
            self._tracker.record(
                self.model,
                usage.input_tokens,
                usage.output_tokens,
            )

        return strip_think_tokens(response.output_text)


def _parse_model_string(model_str: str) -> Tuple[Optional[str], str]:
    """Parse 'vllm:model-name' format. Returns (backend_override, model_name)."""
    if model_str.startswith("vllm:"):
        return "vllm", model_str[5:]
    return None, model_str


def create_client(model: Optional[str] = None, base_url: Optional[str] = None) -> LLMClient:
    """Create an LLMClient from global config.

    ``base_url`` overrides the vLLM endpoint for ``vllm:`` models (e.g. a
    reviewer served on its own port); None falls back to ``vllm_server_url``.
    """
    from src.config import config

    model_str = model or config.target_model
    backend, model_name = _parse_model_string(model_str)

    if backend == "vllm":
        return LLMClient(
            model=model_name,
            api_key="EMPTY",
            base_url=base_url or config.vllm_server_url,
            is_vllm=True,
        )

    return LLMClient(
        model=model_name,
        api_key=config.openai_api_key,
        base_url=config.openai_base_url,
    )


def list_served_vllm_models(base_url: Optional[str] = None) -> list[str]:
    """Model ids currently served by the vLLM/OpenAI-compatible server.

    Hits the OpenAI ``/models`` endpoint. Raises on transport failure (server
    down / unreachable) so callers can fail fast rather than guess.
    """
    from src.config import config

    client = openai.OpenAI(
        api_key="EMPTY", base_url=base_url or config.vllm_server_url,
    )
    return [m.id for m in client.models.list().data]


def assert_model_served(model_str: str, *, role: str = "model", base_url: Optional[str] = None) -> None:
    """Fail fast if a ``vllm:`` model is not currently served — no fallback.

    Only vLLM-backed models are checked; gateway/API models (no ``vllm:``
    prefix) are assumed reachable and skipped. A missing model raises rather
    than silently substituting another served model (e.g. the guard model).
    """
    backend, model_name = _parse_model_string(model_str)
    if backend != "vllm":
        return
    from src.config import config

    base_url = base_url or config.vllm_server_url
    try:
        served = list_served_vllm_models(base_url)
    except Exception as e:
        raise RuntimeError(
            f"Cannot reach the vLLM server at {base_url} to verify the {role} "
            f"model {model_name!r}: {e}. Start it "
            f"(e.g. ./scripts/setup/start_vllm.sh) before running."
        ) from e
    if model_name not in served:
        raise RuntimeError(
            f"The {role} model {model_name!r} is not served on the vLLM server "
            f"at {base_url} (currently served: {served or ['<none>']}). Start it "
            f"before running — no fallback to another served model is applied."
        )
