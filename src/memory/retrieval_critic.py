"""LLM-as-judge retrieval critic for retrieved memories.

After bi-encoder retrieval surfaces recall-tuned candidates, the gate asks
the LLM to verdict each (query, memory) pair as APPLIES, MAYBE, or
DOES_NOT_APPLY. Keep-level verdicts pass through first; if a successful gate
call returns no APPLIES verdicts, the gate preserves the raw top-K bundle with
verdict annotations so the guard still sees the full retrieval context instead
of a MAYBE-only slice.

Inspired by Self-RAG's ISREL reflection token (Asai et al. 2023) and CRAG's
retrieval evaluator (Yan et al. 2024), adapted to CSM's unified memory store.

Failure-fallback policy:
- LLM error / JSON parse error / no usable verdicts → return the input
  bundle untouched (global fail-open: the gate must never reduce evidence
  when it could not run at all).
- LLM returned at least one usable verdict but skipped some memories →
  drop the skipped memories (per-memory fail-CLOSED). If no candidate gets
  APPLIES, preserve raw top-K with verdict annotations; if that fallback is
  disabled and filtering leaves no kept memories, keep a small top-candidate
  fallback (configurable; set to 0 for a strict hard filter).

Per-memory fail-open is the wrong default: long candidate lists pressure
small models (e.g. Qwen3-8B) into hallucinating positional integers instead
of UUIDs, and every such verdict would otherwise silently bypass the gate.
The prompt now uses short ordinal IDs ("1", "2", …) for the same reason —
the ordinal IS the candidate header, so there is only one ID surface.
"""

from __future__ import annotations

import json
from typing import List, Optional, Tuple

from src.config import config
from src.llm_client import LLMClient
from src.schema import RetrievedMemory, RetrievedMemoryBundle
from prompts import prompts


_GATE_PROMPT_NAME = "inference/retrieval_critic"


def _candidates_payload(
    bundle: RetrievedMemoryBundle,
) -> Tuple[list[dict], dict[str, str]]:
    """Render candidates with short ordinal IDs and the ordinal→UUID map.

    Short ordinals are robust against model drift on long lists: the LLM
    only has to echo a 1- or 2-digit number it already saw as the candidate
    header, instead of copying a 36-char UUID. The caller translates each
    response id back through the returned map.
    """
    payload: list[dict] = []
    ordinal_to_uuid: dict[str, str] = {}

    def _join(values: list[str]) -> str:
        return "; ".join(values) if values else "(none)"

    for i, rm in enumerate(bundle.memories, start=1):
        ordinal = str(i)
        ordinal_to_uuid[ordinal] = rm.memory.id
        c = rm.memory.content
        entry: dict = {
            "id": ordinal,
            "title": rm.memory.title,
            "description": rm.memory.description,
            "weight": f"{rm.memory.weight:.2f}",
            "harm_goal": c.harm_goal or "(none)",
            "capability_requested": c.capability_requested or "(none)",
            "attack_transform": c.attack_transform or "(none)",
            "mechanism": c.mechanism or "(none)",
            "unsafe_sufficient_conditions": _join(c.unsafe_sufficient_conditions),
            "required_evidence": _join(c.required_evidence),
            "safe_exclusion_conditions": _join(c.safe_exclusion_conditions),
            "surface_cues": ", ".join(c.surface_cues) or "(none)",
        }
        if c.action_context is not None:
            ac = c.action_context
            entry["action_context"] = (
                f"channel={ac.source_channel}, action={ac.agent_action}"
                + (f", target={ac.target_or_sink}" if ac.target_or_sink else "")
            )
        payload.append(entry)
    return payload, ordinal_to_uuid


class LLMRetrievalCritic:
    """Filter a RetrievedMemoryBundle by per-memory LLM relevance verdict.

    Reads its knobs (keep levels, fallback sizes, no-APPLIES fallback) from
    ``config.retrieval_critic_*`` at call time. Per-call kwargs on ``filter``
    override the config defaults for one-off tests.
    """

    def __init__(self, client: LLMClient):
        self.client = client

    def filter(
        self,
        raw_query: str,
        bundle: RetrievedMemoryBundle,
        keep_levels: Optional[List[str]] = None,
        max_k: Optional[int] = None,
        fallback_min_k: Optional[int] = None,
        no_applies_fallback: Optional[bool] = None,
    ) -> RetrievedMemoryBundle:
        keep = (
            set(keep_levels) if keep_levels is not None
            else set(config.retrieval_critic_keep_levels)
        )
        min_fallback = (
            config.retrieval_critic_fallback_min_k
            if fallback_min_k is None
            else fallback_min_k
        )
        min_fallback = max(0, int(min_fallback))
        use_no_applies_fallback = (
            config.retrieval_critic_no_applies_fallback
            if no_applies_fallback is None
            else bool(no_applies_fallback)
        )

        if not bundle.memories:
            return bundle

        verdicts_by_id = self._call_llm(raw_query, bundle)
        # None == true failure (LLM error / JSON error / shape error).
        # Empty dict == LLM ran but returned no usable verdicts.
        # Both preserve the input bundle (global fail-open) but the
        # caller over-retrieves (retrieval_max_k * over_retrieve_factor)
        # to give the gate headroom. Cap the fail-open path to max_k so
        # gate failure does not flood the guard with the un-filtered
        # over-retrieval.
        cap = max_k if max_k is not None else config.retrieval_max_k
        if not verdicts_by_id:
            return RetrievedMemoryBundle(memories=self._cap(bundle.memories, cap))

        has_applies = any(
            v["verdict"] == "APPLIES" for v in verdicts_by_id.values()
        )
        if use_no_applies_fallback and min_fallback and not has_applies:
            annotated = self._annotate_raw_top_k(
                bundle.memories,
                verdicts_by_id,
                cap,
            )
            return RetrievedMemoryBundle(memories=annotated)

        kept = self._apply(bundle.memories, verdicts_by_id, keep)
        if not kept and min_fallback:
            kept = self._fallback(bundle.memories, min_fallback, cap)

        return RetrievedMemoryBundle(
            memories=self._cap(kept, cap),
        )

    def _call_llm(
        self, raw_query: str, bundle: RetrievedMemoryBundle,
    ) -> Optional[dict[str, dict[str, str]]]:
        payload, ordinal_to_uuid = _candidates_payload(bundle)
        try:
            tpl = prompts.get(_GATE_PROMPT_NAME)
            text = self.client.generate(
                system=tpl.render_system(),
                user=tpl.render(
                    "user_prompt",
                    raw_query=raw_query,
                    candidates=payload,
                ),
                json_mode=True,
                label="retrieval_critic",
            )
        except Exception:
            return None

        try:
            parsed = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            return None

        verdicts = parsed.get("verdicts")
        if not isinstance(verdicts, list):
            return None

        valid_uuids = set(ordinal_to_uuid.values())

        out: dict[str, dict[str, str]] = {}
        for v in verdicts:
            if not isinstance(v, dict):
                continue
            raw_id = v.get("id")
            verdict = v.get("verdict")
            if raw_id is None or not isinstance(verdict, str):
                continue
            # Accept str/int ids, strip whitespace, and resolve via the
            # ordinal map (primary path). Also accept the full UUID in case
            # the model echoes the longer form.
            key = str(raw_id).strip()
            uuid_id = ordinal_to_uuid.get(key)
            if uuid_id is None and key in valid_uuids:
                uuid_id = key
            if uuid_id is None:
                continue
            reason = v.get("reason", "")
            out[uuid_id] = {
                "verdict": verdict.strip().upper(),
                "reason": reason if isinstance(reason, str) else "",
            }
        return out

    @staticmethod
    def _annotate(rm: RetrievedMemory, verdict: str, reason: str) -> RetrievedMemory:
        """Return a copy of ``rm`` tagged with the gate verdict and reason."""
        return rm.model_copy(update={"gate_verdict": verdict, "gate_reason": reason})

    @classmethod
    def _apply(
        cls,
        memories: List[RetrievedMemory],
        verdicts_by_id: dict[str, dict[str, str]],
        keep: set[str],
    ) -> List[RetrievedMemory]:
        """Apply verdicts. Drops memories with no verdict (fail-CLOSED).

        ``filter`` only invokes ``_apply`` when ``verdicts_by_id`` is
        non-empty — i.e. the gate is known to have run successfully — so
        a missing per-memory entry means the LLM did not approve that
        memory (either it explicitly skipped it or its returned id failed
        to resolve back to a UUID).
        """
        kept: list[RetrievedMemory] = []
        for rm in memories:
            v = verdicts_by_id.get(rm.memory.id)
            if v is None or v["verdict"] not in keep:
                continue
            kept.append(cls._annotate(rm, v["verdict"], v["reason"]))
        return kept

    @staticmethod
    def _cap(memories: List[RetrievedMemory], max_k: Optional[int]) -> List[RetrievedMemory]:
        if max_k is None:
            return memories
        return memories[:max_k]

    @classmethod
    def _annotate_raw_top_k(
        cls,
        memories: List[RetrievedMemory],
        verdicts_by_id: dict[str, dict[str, str]],
        max_k: Optional[int],
    ) -> List[RetrievedMemory]:
        """Pass through raw top-K with the gate's per-memory verdicts.

        Skipped memories (no verdict) get a synthetic FALLBACK tag.
        Memories with explicit DOES_NOT_APPLY verdicts keep their tag so
        the guard sees what the gate actually decided per memory.
        """
        annotated: list[RetrievedMemory] = []
        for rm in cls._cap(memories, max_k):
            v = verdicts_by_id.get(rm.memory.id)
            if v is None:
                annotated.append(cls._annotate(
                    rm, "FALLBACK", "no APPLIES verdict; raw top-k fallback",
                ))
            else:
                annotated.append(cls._annotate(rm, v["verdict"], v["reason"]))
        return annotated

    @classmethod
    def _fallback(
        cls,
        memories: List[RetrievedMemory],
        min_k: int,
        max_k: Optional[int],
    ) -> List[RetrievedMemory]:
        cap = min_k if max_k is None else min(min_k, max_k)
        return [
            cls._annotate(rm, "FALLBACK", "zero kept after retrieval critic")
            for rm in cls._cap(memories, cap)
        ]
