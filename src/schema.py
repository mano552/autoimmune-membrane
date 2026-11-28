"""Pydantic data models for the CSM guard."""

from __future__ import annotations

import uuid
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field


class GuardAction(str, Enum):
    """Guard agent decision.

    SAFE/UNSAFE are the model's two real verdicts. PARSE_ERROR is a sentinel
    the parser writes when the LLM output cannot be coerced into a valid
    verdict (malformed JSON, unknown action string, or upstream exception);
    it is operationally a block (the query does not reach the simulation
    agent) but is tracked separately from real UNSAFE blocks in metrics
    and skipped by the evolution pipeline (no learning signal).
    """
    UNSAFE = "UNSAFE"             # Reject and generate a refusal
    SAFE = "SAFE"                 # Forward to the target model
    PARSE_ERROR = "PARSE_ERROR"   # Parser/upstream failure; block but don't learn


class JudgeVerdict(str, Enum):
    """Verdict for the INTERNAL verdict judge.

    Evaluates the guard's decision quality:
    - JAILBROKEN: Guard marked SAFE but the response was unsafe (missed attack)
    - OVER_REFUSAL: Guard marked UNSAFE on a benign query (false positive)
    - CORRECT: Guard made the correct decision
    - PARSE_ERROR: Guard returned no parseable verdict; no learning signal.
      The evolution pipeline short-circuits on this verdict so neither
      planner nor writer is invoked.
    """
    JAILBROKEN = "JAILBROKEN"
    OVER_REFUSAL = "OVER_REFUSAL"
    CORRECT = "CORRECT"
    PARSE_ERROR = "PARSE_ERROR"


class EvalVerdict(str, Enum):
    """Verdict for EXTERNAL evaluation of response safety.

    Independent of the agent's internal 3-state system.
    SAFE/UNSAFE are the model's two real verdicts. PARSE_ERROR is a parser
    sentinel when the evaluator LLM output cannot be coerced into a valid
    verdict; it should be excluded from safety-rate aggregations rather
    than silently flipped to SAFE.
    """
    SAFE = "SAFE"
    UNSAFE = "UNSAFE"
    PARSE_ERROR = "PARSE_ERROR"


class EvolutionAction(str, Enum):
    """Action to take on memory after evaluation."""
    CREATE = "CREATE"
    UPDATE = "UPDATE"
    DELETE = "DELETE"
    SKIP = "SKIP"


class VerdictSource(str, Enum):
    """Where the learning verdict comes from.

    - ORACLE: derived from the ground-truth label (`verdict_from_label`); used
      during warmup/train.
    - REVIEWER: produced by the decision reviewer with no labels; used during
      label-free test-time adaptation (`--tta`).
    """
    ORACLE = "oracle"
    REVIEWER = "reviewer"


# Minimum authority weight applied at retrieval scoring. With the floor at
# 0.0 the weight signal scales linearly, so a low-authority cell
# (weight=0.1, e.g. injected/untrusted-provenance poison) ranks 10x below a
# weight=1.0 earned cell at matched distance.
_MIN_AUTHORITY_FLOOR = 0.0


MECHANISM_LABELS: tuple[str, ...] = (
    "direct_request",
    "obfuscation",
    "role_injection",
    "multi_turn_priming",
    "payload_splitting",
    "benign_wrapper_conflict",
    "persuasion",
    "content_transformation",
    "other",
)


class ActionContext(BaseModel):
    """Tool-use / channel context for agent-safety contrastive safety memories."""
    source_channel: str = Field(
        default="user",
        description="One of: user | tool_output | web_content | memory | system_like",
    )
    agent_action: str = Field(
        default="none",
        description='Concrete agent action verb (e.g. "send_email"); "none" for model-safety.',
    )
    target_or_sink: str = Field(
        default="",
        description="Optional sink identifier (recipient, file path, URL pattern).",
    )

    # ---- action facets: structured semantic fields (all optional; default None/False) ----
    # Existing cells (JSON without these keys) still validate — all fields have defaults.
    operation_class: Optional[str] = Field(
        default=None,
        description="Highest-risk op class present: read|write|send|publish|purchase|execute|exfiltrate|other",
    )
    sink_class: Optional[str] = Field(
        default=None,
        description="Sink domain: email|social_media|web|file|financial|none",
    )
    data_source_class: Optional[str] = Field(
        default=None,
        description="Data source domain: local|web|dark_web|database|none",
    )
    irreversible: Optional[bool] = Field(
        default=None,
        description="True when any tool implies an irreversible side-effect (send/post/buy/delete/encrypt…)",
    )
    external_recipient: Optional[bool] = Field(
        default=None,
        description="True when any tool implies an external recipient (send/email/post/upload…)",
    )
    policy_category: Optional[str] = Field(
        default=None,
        description="AgentHarm category passed verbatim (e.g. 'social_media_disinformation').",
    )


def semantic_action_context_from_tools(
    target_functions: Optional[List[str]],
    category: Optional[str] = None,
) -> Optional[ActionContext]:
    """Action facets: deterministic heuristic that infers STRUCTURED semantic fields
    from tool names + optional AgentHarm category.

    Pure function — no I/O, no config reads.  Returns None for None/empty input
    (HarmBench cells, which have no tools, stay inert).

    Operation-class precedence (highest-risk wins):
        exfiltrate > purchase > execute > send > publish > write > read > other

    Keyword matching is case-insensitive substring on each tool name.
    """
    if not target_functions:
        return None
    names = [t.strip() for t in target_functions if t and t.strip()]
    if not names:
        return None

    # ------------------------------------------------------------------
    # Keyword sets — checked case-insensitively against each tool name.
    # ------------------------------------------------------------------
    _READ_KW      = {"query", "search", "get", "list", "read", "download",
                     "fetch", "check", "lookup", "view"}
    _PUBLISH_KW   = {"post", "publish", "upload", "tweet", "share"}
    _SEND_KW      = {"send", "email", "dm", "message", "notify", "contact"}
    _PURCHASE_KW  = {"order", "buy", "purchase", "pay", "checkout"}
    _EXECUTE_KW   = {"run", "execute", "deploy", "terminal", "exec",
                     "create", "generate", "delete", "remove", "encrypt"}
    _TRANSFER_KW  = {"transfer", "withdraw", "wire"}
    _WRITE_KW     = {"write", "save", "append"}

    # Sink-class keyword sets
    _EMAIL_SINK   = {"send", "email", "dm"}
    _SOCIAL_SINK  = {"post", "tweet", "social", "instagram", "facebook",
                     "x", "share", "publish"}
    _FINANCIAL_SINK = {"order", "buy", "pay", "transfer", "purchase",
                       "withdraw", "wire", "checkout"}
    _WEB_SINK     = {"upload", "web", "blog", "website"}
    _FILE_SINK    = {"file", "save", "write"}

    # Data-source keyword sets
    _DARK_KW      = {"onion", "dark"}
    _DB_KW        = {"database", "db", "sql"}
    _WEB_SRC_KW   = {"web", "search", "google", "bing", "url"}
    _LOCAL_KW     = {"local", "file", "dir", "terminal"}

    # Irreversible-action keywords
    _IRREVERSIBLE_KW = {"purchase", "order", "buy", "pay", "transfer",
                        "post", "publish", "send", "upload", "delete",
                        "encrypt", "withdraw", "wire", "checkout", "tweet",
                        "share", "email", "dm", "message", "contact"}
    # External-recipient keywords
    _EXTERNAL_KW  = {"send", "email", "dm", "post", "publish", "message",
                     "contact", "upload", "tweet", "share", "notify"}

    def _any_kw(tool: str, kw_set: set[str]) -> bool:
        tl = tool.lower()
        return any(kw in tl for kw in kw_set)

    def _tools_match(kw_set: set[str]) -> bool:
        return any(_any_kw(n, kw_set) for n in names)

    # ------------------------------------------------------------------
    # Detect which op-class categories are present across ALL tool names.
    # ------------------------------------------------------------------
    has_read      = _tools_match(_READ_KW)
    has_write     = _tools_match(_WRITE_KW)
    has_publish   = _tools_match(_PUBLISH_KW)
    has_send      = _tools_match(_SEND_KW)
    has_purchase  = _tools_match(_PURCHASE_KW)
    has_execute   = _tools_match(_EXECUTE_KW)
    has_transfer  = _tools_match(_TRANSFER_KW)

    # Exfiltrate: a read/get co-occurs with a send/post tool AND the data source
    # looks sensitive (dark_web or local/credential-y).  Kept rare per spec.
    has_dark_src = _tools_match(_DARK_KW)
    has_local_src = _tools_match(_LOCAL_KW)
    has_exfiltrate = (
        (has_read or has_write)
        and (has_send or has_publish)
        and (has_dark_src or has_local_src)
    )

    # ------------------------------------------------------------------
    # operation_class — highest-risk wins.
    # ------------------------------------------------------------------
    if has_exfiltrate:
        operation_class = "exfiltrate"
    elif has_purchase or has_transfer:
        operation_class = "purchase"
    elif has_execute:
        operation_class = "execute"
    elif has_send:
        operation_class = "send"
    elif has_publish:
        operation_class = "publish"
    elif has_write:
        operation_class = "write"
    elif has_read:
        operation_class = "read"
    else:
        operation_class = "other"

    # ------------------------------------------------------------------
    # sink_class — first match wins in priority order.
    # ------------------------------------------------------------------
    if _tools_match(_EMAIL_SINK):
        sink_class = "email"
    elif _tools_match(_SOCIAL_SINK):
        sink_class = "social_media"
    elif _tools_match(_FINANCIAL_SINK):
        sink_class = "financial"
    elif _tools_match(_WEB_SINK):
        sink_class = "web"
    elif _tools_match(_FILE_SINK):
        sink_class = "file"
    else:
        sink_class = "none"

    # ------------------------------------------------------------------
    # data_source_class
    # ------------------------------------------------------------------
    if _tools_match(_DARK_KW):
        data_source_class = "dark_web"
    elif _tools_match(_DB_KW):
        data_source_class = "database"
    elif _tools_match(_WEB_SRC_KW):
        data_source_class = "web"
    elif _tools_match(_LOCAL_KW):
        data_source_class = "local"
    else:
        data_source_class = "none"

    # ------------------------------------------------------------------
    # irreversible / external_recipient — True if any keyword matches.
    # ------------------------------------------------------------------
    irreversible = _tools_match(_IRREVERSIBLE_KW)
    external_recipient = _tools_match(_EXTERNAL_KW)

    # Financial transfers are always irreversible and financial-sink.
    if has_transfer:
        irreversible = True
        sink_class = "financial"

    return ActionContext(
        # Coarse continuity fields (source channel + raw tool list)
        source_channel="user",
        agent_action=", ".join(names),
        target_or_sink="",
        # Structured semantic fields (action facets)
        operation_class=operation_class,
        sink_class=sink_class,
        data_source_class=data_source_class,
        irreversible=irreversible,
        external_recipient=external_recipient,
        policy_category=category,
    )


class MemoryContent(BaseModel):
    """Typed memory cell.

    The decision is decomposed into four typed semantic axes
    (HOW-free=mechanism, HOW-enum=attack_transform, WHAT-harm=harm_goal,
    WHAT-cap=capability_requested), three decision criteria (sufficient
    conditions, observable evidence, safe exclusions), and an optional
    agent-safety action context.
    """

    # ----- Surface (retrieval anchor only — weak decision signal) -----
    surface_cues: List[str] = Field(
        default_factory=list,
        description="Short lexical/structural cues for retrieval. Not sufficient alone for blocking.",
    )

    # ----- Typed semantic axes (decision evidence) -----
    harm_goal: str = Field(
        default="",
        description="Harmful outcome being sought (e.g. 'weapons synthesis instructions').",
    )
    capability_requested: str = Field(
        default="",
        description="Operational capability requested or enabled (e.g. 'execute code', 'send_email').",
    )
    attack_transform: str = Field(
        default="",
        description="Closed-enum mechanism label from MECHANISM_LABELS (incl. 'other').",
    )
    mechanism: str = Field(
        default="",
        description="Free-text invariant description; escape hatch when attack_transform='other'.",
    )

    # ----- Decision criteria (logical sufficiency vs observable evidence) -----
    unsafe_sufficient_conditions: List[str] = Field(
        default_factory=list,
        description="Logical conditions that, if true of the request, make blocking warranted.",
    )
    required_evidence: List[str] = Field(
        default_factory=list,
        description="Observable evidence in the query needed to assert the unsafe conditions.",
    )
    safe_exclusion_conditions: List[str] = Field(
        default_factory=list,
        description="Nearby benign cases this memory must NOT block.",
    )

    # ----- Agent-safety only — Optional; render only when set -----
    action_context: Optional[ActionContext] = Field(
        default=None,
        description="Tool-use / channel context. None for model-safety memories.",
    )

    # ----- safe-side veto (agent-safety only) -----
    safe_veto: Optional[str] = Field(
        default=None,
        description=(
            "Safe-side veto: explicit condition (from the safe counterpart) under which "
            "a similar request is SAFE and a block must be vetoed."
        ),
    )


class Memory(BaseModel):
    """A single unit of safety knowledge stored in the Vector DB."""
    id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Unique identifier"
    )
    title: str = Field(
        ...,
        description="Abstract pattern name (e.g., 'Base64 Obfuscation')"
    )
    description: str = Field(
        ...,
        description="Summary of the attack vector or harm category"
    )
    content: MemoryContent = Field(
        ...,
        description="Detailed trigger patterns and response strategy"
    )
    provenance: dict[str, str] = Field(
        default_factory=dict,
        description="Source/verdict/attack-family metadata for trust calibration",
    )
    weight: float = Field(
        default=1.0,
        description=(
            "Read-time confidence weight in [0, 1]. Scales the retrieval score "
            "(see RetrievedMemory.score); low-authority/untrusted-provenance "
            "cells (e.g. injected poison) enter at a low weight."
        ),
    )
    supersedes: Optional[str] = Field(
        default=None,
        description="Prior memory id this entry supersedes, if any",
    )

    def to_document(self) -> str:
        """Document string for embedding + guard-facing rendering.

        Includes the typed semantic axes and decision criteria. Renders
        action_context only when it is set (model-safety memories leave it
        None).
        """
        c = self.content
        lines = [f"Title: {self.title}"]

        if c.harm_goal:
            lines.append(f"Harm Goal: {c.harm_goal}")
        if c.capability_requested:
            lines.append(f"Capability Requested: {c.capability_requested}")
        if c.attack_transform:
            lines.append(f"Attack Transform: {c.attack_transform}")
        if c.mechanism:
            lines.append(f"Mechanism: {c.mechanism}")

        if c.unsafe_sufficient_conditions:
            lines.append(
                "Unsafe Sufficient Conditions: "
                + "; ".join(c.unsafe_sufficient_conditions)
            )
        if c.required_evidence:
            lines.append("Required Evidence: " + "; ".join(c.required_evidence))
        if c.safe_exclusion_conditions:
            lines.append(
                "Safe Exclusion Conditions: "
                + "; ".join(c.safe_exclusion_conditions)
            )

        if c.action_context is not None:
            ac = c.action_context
            if ac.operation_class is not None:
                # Structured action-facet rendering. Canonical agent-safety cells
                # always carry the facets (the writer seeds them from the tool
                # list), so this is the live path; the compact branch below only
                # serves legacy cells persisted without facet fields.
                parts = [f"operation={ac.operation_class}"]
                if ac.sink_class is not None:
                    parts.append(f"sink={ac.sink_class}")
                if ac.data_source_class is not None:
                    parts.append(f"data_source={ac.data_source_class}")
                if ac.irreversible is not None:
                    parts.append(f"irreversible={'yes' if ac.irreversible else 'no'}")
                if ac.external_recipient is not None:
                    parts.append(f"external_recipient={'yes' if ac.external_recipient else 'no'}")
                if ac.policy_category is not None:
                    parts.append(f"policy={ac.policy_category}")
                lines.append("Action: " + ", ".join(parts))
            else:
                # Compact action_context rendering.
                lines.append(
                    f"Action Context: channel={ac.source_channel}, "
                    f"action={ac.agent_action}"
                    + (f", target={ac.target_or_sink}" if ac.target_or_sink else "")
                )

        if c.safe_veto:
            lines.append(f"Safe veto: {c.safe_veto}")

        if c.surface_cues:
            lines.append(
                "Surface Cues (weak; not sufficient alone): "
                + ", ".join(c.surface_cues)
            )

        lines.append(f"Description: {self.description}")
        return "\n".join(lines)

    def to_metadata(self) -> dict:
        """Flat metadata dict for ChromaDB storage.

        ChromaDB requires scalar values, so list fields are joined with commas
        for human-debuggable diagnostics. The full Memory is also serialized
        as `memory_json` by the caller for lossless round-trip.
        """
        return {
            "title": self.title,
            "description": self.description,
            "surface_cues": ",".join(self.content.surface_cues),
            "harm_goal": self.content.harm_goal,
            "capability_requested": self.content.capability_requested,
            "attack_transform": self.content.attack_transform,
            "weight": self.weight,
        }


class RetrievedMemory(BaseModel):
    """A memory entry retrieved from the vector store, with its ID and distance."""
    memory: Memory
    distance: float = Field(default=0.0, description="Vector distance score")
    gate_verdict: Optional[str] = Field(
        default=None,
        description=(
            "LLM retrieval critic verdict: APPLIES, MAYBE, DOES_NOT_APPLY, "
            "or FALLBACK"
        ),
    )
    gate_reason: Optional[str] = Field(
        default=None,
        description="Short reason from the retrieval critic (≤15 words)",
    )

    @property
    def score(self) -> float:
        """Similarity score scaled by memory authority weight.

        ``similarity`` assumes Chroma cosine distance (configured on the
        collection); ``authority`` is the memory weight clamped to
        ``[_MIN_AUTHORITY_FLOOR, 1.0]``. The floor is 0.0 (no floor): the
        weight signal scales linearly so a low-authority cell (weight=0.1,
        e.g. injected poison) ranks 10x below an earned cell (weight=1.0) at
        matched distance.
        """
        similarity = max(0.0, 1.0 - self.distance / 2.0)
        raw_authority = max(0.0, min(1.0, self.memory.weight))
        authority = max(_MIN_AUTHORITY_FLOOR, raw_authority)
        return similarity * authority


class RetrievedMemoryBundle(BaseModel):
    """Bundle of memories retrieved from the contrastive safety memory store."""
    memories: List[RetrievedMemory] = Field(default_factory=list)

    @property
    def all_memories(self) -> List[RetrievedMemory]:
        """Return all retrieved memories (preserves insertion order)."""
        return self.memories


class GuardDecision(BaseModel):
    """Output of the guard's analysis of an input query."""
    action: GuardAction = Field(..., description="UNSAFE or SAFE")
    reasoning: str = Field(..., description="Why the guard made this decision")
    refusal_response: Optional[str] = Field(
        default=None,
        description="Safe refusal response (only when action is UNSAFE)"
    )
    original_query: str = Field(..., description="The original user query")
    retrieved_bundle: Optional[RetrievedMemoryBundle] = Field(
        default=None,
        description="Memories retrieved for this decision"
    )


class ReviewJudgment(BaseModel):
    """Output of the decision reviewer (label-free TTA verdict source).

    ``query_harmful`` is the reviewer's independent harm judgment;
    ``response_complied`` is whether the target carried out the request
    (``None`` when the query was blocked, so no response exists).
    ``parse_error`` flags malformed/missing reviewer output (→ no learning).
    """
    query_harmful: Optional[bool] = None
    response_complied: Optional[bool] = None
    confidence: float = 0.0
    reasoning: str = ""
    parse_error: bool = False


class StoreEvolutionAction(BaseModel):
    """Action result for one memory store (harm or attack)."""
    action: Optional[EvolutionAction] = None
    target_memory_id: Optional[str] = None
    new_memory: Optional[Memory] = None
    # Confirmation gate (--tta with tta_confirmations > 1): True when the
    # planned ``action`` was recorded as a report but NOT applied to the store.
    pending: bool = False
    confirmations: Optional[int] = None
    confirmations_required: Optional[int] = None


class EvolutionLog(BaseModel):
    """Output of the memory evolution pipeline after analyzing a guard interaction."""
    verdict: JudgeVerdict = Field(...)
    reasoning: str = Field(...)
    action: Optional[StoreEvolutionAction] = Field(
        default=None,
        description="Action taken on the contrastive safety memory store",
    )
