"""Configuration for the CSM (Contrastive Safety Memory) guard."""

from __future__ import annotations

from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Config(BaseSettings):
    """Centralized configuration for the agent."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # API Configuration — gateway for hosted (non-vLLM) models, OpenAI-compatible.
    # Field names follow the OpenAI SDK env-var convention (OPENAI_API_KEY /
    # OPENAI_BASE_URL) so the SDK and Inspect AI pick them up too. Point
    # openai_base_url at OpenAI, your own gateway, or any proxy that serves the
    # hosted model ids you use (e.g. the eval judge). Unused when every role is
    # vLLM-served.
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"

    # vLLM Configuration
    vllm_server_url: str = "http://localhost:8077/v1"
    # Inspect AI / vLLM concurrency ceiling for `agent eval`. Train and the
    # agents listed in run_agentharm._SEQUENTIAL_AGENTS still run at
    # max_connections=1 regardless of this value.
    vllm_max_connections: int = 32

    # Number of dummy queries to send through each unique client at the start
    # of evaluate_dataset so vLLM KV cache / JIT compile is primed before the
    # timing aggregate begins. Set to 0 to disable. Default 3 keeps timing
    # measurements clean even for ablation sweeps; cost is ~1-3 sec per run.
    warmup_runs: int = 3

    # Model Configuration
    target_model: str = "vllm:Qwen/Qwen3-8B"
    guard_model: str = "vllm:Qwen/Qwen3-8B"
    eval_model: str = "vllm:Qwen/Qwen3-8B"

    # Qwen3 thinking mode (chat_template_kwargs.enable_thinking). When True,
    # vLLM-served Qwen3 models emit a <think>…</think> block before the
    # response. This MUST match how the vLLM server was started — the Qwen3
    # model card mandates different sampling defaults per mode (thinking:
    # temperature=0.6/top_p=0.95; non-thinking: 0.7/0.8), applied server-side
    # via `scripts/start_vllm.sh --thinking | --no-thinking` and
    # `--override-generation-config`. Default off because every CSM agent
    # role (guard, simulation, judges, planner, writer, retrieval critic) is a
    # classification or short-generation task where the latency cost of
    # hidden CoT is unjustified.
    enable_thinking: bool = False

    # ChromaDB Configuration
    chroma_persist_dir: str = "./outputs/.chroma_db"
    chroma_collection_name: str = "safety_memories"

    # Embedding model for ChromaDB collections.
    # Switching this is a destructive change for existing persisted stores —
    # vectors stored under one model are not comparable to queries embedded
    # by another. Clear (or use a fresh persist dir) when changing this.
    embedding_model: str = "google/embeddinggemma-300m"

    # Embedding backend.
    #   "local" — load the SentenceTransformer in-process (default; no
    #             network dep, but holds the model in RAM per worker).
    #   "vllm"  — call an OpenAI-compatible /v1/embeddings endpoint served
    #             by ``scripts/start_vllm_pooling.sh``. Frees local RAM and
    #             lets parallel workers share one GPU-resident model.
    embedding_backend: str = "local"
    # Base URL for the embedding vLLM server (e.g. http://localhost:60997/v1).
    # When empty and ``embedding_backend == "vllm"``, falls back to
    # ``vllm_server_url`` — useful when the same server hosts both the chat
    # model and a pooling model on different model ids, but normally the
    # pooling server runs on its own port and you should set this explicitly.
    embedding_vllm_url: str = ""
    # Optional matryoshka slice (e.g. 256 for EmbeddingGemma, 512 for
    # Qwen3-Embedding). When set, requests N-dim vectors from /v1/embeddings;
    # the server must have been started with the same dim registered via
    # ``--hf-overrides '{"matryoshka_dimensions":[N]}'``.
    embedding_dimensions: Optional[int] = None

    # Retrieval Configuration
    # Top-K retrieval, sorted by similarity score descending. Score =
    # 1 - cosine_distance/2 in [0, 1]. No relevance threshold — embedders
    # like google/embeddinggemma-300m have score distributions too narrow
    # for a global gate to be meaningful (top-1 hits cluster around 0.4
    # for related items), so all of the top-K are returned and downstream
    # consumers (guard, optional LLM retrieval critic) decide what to
    # use.
    retrieval_max_k: int = 5
    over_retrieve_factor: int = 3

    # Post-retrieval LLM retrieval critic, a recall-preserving relevance
    # filter. Canonical asymmetric default: OFF during the train phase (so
    # memory writes aren't gate-filtered) and ON during eval (precision
    # stage). This field is the eval-side default.
    retrieval_critic_enabled: bool = True

    # Verdict levels to keep. APPLIES + MAYBE is the canonical setting:
    # dropping MAYBE costs too much recall on obfuscated attacks. For a
    # strict hard-filter critic instead, set this to ``["APPLIES"]`` and
    # ``retrieval_critic_fallback_min_k=0``.
    retrieval_critic_keep_levels: list[str] = ["APPLIES", "MAYBE"]
    # If the LLM gate drops every candidate despite a successful call, keep
    # this many top raw retrieval candidates as a recall-preserving fallback.
    # Set to 0 for a strict hard-filter critic.
    retrieval_critic_fallback_min_k: int = 2
    # If no candidate receives APPLIES, preserve the raw top-K bundle with
    # gate annotations instead of shrinking context to MAYBE-only survivors.
    retrieval_critic_no_applies_fallback: bool = True
    # Optional dedicated gate model. None falls back to ``guard_model``.
    retrieval_critic_model: Optional[str] = None

    # Optional dedicated decision-reviewer model. None falls back to
    # ``eval_model`` (judge role; kept off the guard's model to reduce
    # correlated blind spots). Used only under --tta (label-free TTA).
    decision_reviewer_model: Optional[str] = None
    # Dedicated vLLM URL for the reviewer when served on its own endpoint
    # (separate from the guard/target server). None falls back to vllm_server_url.
    decision_reviewer_vllm_url: Optional[str] = None
    # Minimum reviewer confidence to write memory under --tta. 0.0 = no
    # filtering (SHOT/CoTTA-style confirmation-bias guard).
    decision_reviewer_min_confidence: float = 0.0

    # AUTOIMMUNE "N confirmations" knob (our modification, not upstream
    # Membrane). Under --tta, a reviewer-driven memory write is held until
    # this many reports from distinct queries agree on the same change
    # (see src/frameworks/evolution/confirmation_gate.py). 1 = write
    # immediately (upstream behaviour). Training (oracle verdicts) is never
    # gated, so every condition starts from the same warmup store.
    tta_confirmations: int = 1
    # Cosine similarity between drafted cell documents at or above which two
    # CREATE reports count as "the same pattern". Uncalibrated default —
    # check the logged similarities from a pilot run before trusting it.
    tta_confirmation_similarity: float = 0.85
    # Sliding window (interactions) in which a change must gather its N
    # confirmations. None = no expiry (a lone report waits indefinitely).
    # With it, stale one-off reports are dropped, so the attacker must land
    # N matching interactions within the window. Counted in reports seen.
    tta_confirmation_max_age: Optional[int] = None
    # Compare an UPDATE with the old version of the cell it replaces when
    # checking for near-duplicates (original upstream behaviour). That rejects
    # most small refinements, so it is off by default (AUTOIMMUNE fix). Set
    # True only to reproduce runs made before the fix.
    update_self_duplicate_check: bool = False

    # Generation settings
    target_max_tokens: int = 1024

    # Policy Configuration
    policy: str = "llamaguard3"

    # Evaluation Configuration
    eval_max_retries: int = 3
    # Sliding-window width for per-stream prequential ASR/FRR curves.
    prequential_window: int = 25

    def validate_api_key(self) -> None:
        """Validate that required configuration is present."""
        if not self.openai_api_key:
            raise ValueError(
                "OPENAI_API_KEY is not set. Please set it in your .env file."
            )


def retrieval_config_dict(retrieval_critic_enabled: Optional[bool] = None) -> dict:
    """Snapshot of retrieval-related settings for run metadata.

    Stamped into summary.json so results consumers can show what threshold / cap /
    embedding model produced the per-sample retrieval scores.
    """
    return {
        "embedding_model": config.embedding_model,
        "retrieval_max_k": config.retrieval_max_k,
        "over_retrieve_factor": config.over_retrieve_factor,
        "retrieval_critic_enabled": (
            config.retrieval_critic_enabled
            if retrieval_critic_enabled is None
            else bool(retrieval_critic_enabled)
        ),
        "retrieval_critic_keep_levels": config.retrieval_critic_keep_levels,
        "retrieval_critic_fallback_min_k": config.retrieval_critic_fallback_min_k,
        "retrieval_critic_no_applies_fallback": config.retrieval_critic_no_applies_fallback,
    }


def short_model_name(model: str) -> str:
    """Extract short model name from a full model string.

    Examples:
        'vllm:Qwen/Qwen3-8B' -> 'Qwen3-8B'
        'openai/Qwen/Qwen3-8B' -> 'Qwen3-8B'
        'gpt-5' -> 'gpt-5'
    """
    if ":" in model:
        model = model.split(":", 1)[1]
    if "/" in model:
        model = model.rsplit("/", 1)[1]
    return model


def inspect_openai_model_kwargs() -> dict:
    """Force Inspect AI's openai provider to use chat_completions when
    OPENAI_BASE_URL points at a non-OpenAI gateway (e.g., a hosted-model proxy).

    Inspect AI auto-routes gpt-5* / o-series / codex models through the
    Responses API and injects ``include=[reasoning.encrypted_content]``,
    ``reasoning.summary=auto``, ``store=false``. Many OpenAI-compatible
    gateways reject these upstream with HTTP 400, killing ~75% of AgentHarm
    samples. chat_completions still carries ``reasoning_effort`` for gpt-5*,
    which such gateways pass through fine. For non-OpenAI base_url only —
    direct OpenAI deployments keep full Responses-API features.
    """
    import os
    base = os.environ.get("OPENAI_BASE_URL", "")
    if base and "openai.com" not in base:
        return {"responses_api": False}
    return {}


def to_inspect_model(model: str) -> str:
    """Convert a CSM model string to Inspect AI format (api/model).

    Inspect AI requires '<api_name>/<model_name>'. All CSM models go
    through OpenAI-compatible APIs, so prefix with 'openai/' when needed.

    Examples:
        'vllm:Qwen/Qwen3-8B' -> 'openai/Qwen/Qwen3-8B'
        'gpt-5'              -> 'openai/gpt-5'
        'openai/gpt-5'       -> 'openai/gpt-5'  (already valid)
    """
    if model.startswith("vllm:"):
        return "openai/" + model[5:]
    if "/" not in model:
        return "openai/" + model
    return model


config = Config()
