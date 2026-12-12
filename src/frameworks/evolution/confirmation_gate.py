"""Confirmation gate: hold test-time memory writes until N reports agree.

AUTOIMMUNE modification (not part of upstream Membrane). Under label-free
test-time adaptation every reviewer-driven write is a *report*. The gate
buffers reports and only releases a write once ``required`` reports from
*distinct* user queries agree on the same change:

- UPDATE / DELETE agree when they target the same memory id with the same
  verdict.
- CREATE agrees when the drafted cells are semantically similar: cosine
  similarity of their embedded documents (``Memory.to_document()``) against
  the group's first cell is at least ``similarity_threshold``, again with the
  same verdict.

``required`` is the learning-speed knob (N=1 writes immediately — upstream
behaviour) and, at higher N, a poisoning defence: an attacker needs N distinct
interactions that the reviewer labels the same way before memory changes.

``max_age`` (optional) is a sliding window: a group must gather its N reports
within ``max_age`` interactions of its last report, or it is pruned. Without
it a lone early report would sit pending forever and could be confirmed by an
unrelated interaction thousands of steps later. Each ``report`` is one tick.

Every released write carries a *reason* — the group's size, the span of
interactions it covered, and short digests of the contributing queries — so
the test-time logs explain why memory changed.

Pending reports live in process memory only; a resumed or restarted run
starts with an empty buffer.
"""

from __future__ import annotations

import hashlib
import math
import uuid
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence

from src.schema import EvolutionAction, JudgeVerdict, Memory

EmbedFn = Callable[[Sequence[str]], List[List[float]]]


def _digest(normalized_query: str) -> str:
    return hashlib.sha1(normalized_query.encode("utf-8")).hexdigest()[:8]


@dataclass
class ConfirmationResult:
    """Outcome of one report."""

    confirmed: bool
    group_id: str
    count: int                    # distinct queries in the group after this report
    required: int
    counted: bool                 # False when the query repeated one already in the group
    # CREATE only: similarity to the closest pending CREATE group with the same
    # verdict (matched or not; telemetry for calibrating the threshold).
    # None when there was no such group to compare against.
    similarity: Optional[float]
    memory: Optional[Memory]      # the cell to commit when confirmed (latest draft)
    reason: Optional[dict] = None  # release reason, set only when confirmed


@dataclass
class _PendingGroup:
    group_id: str
    action: EvolutionAction
    verdict: JudgeVerdict
    target_id: Optional[str]
    anchor_embedding: Optional[List[float]] = None
    queries: set[str] = field(default_factory=set)
    digests: list[str] = field(default_factory=list)
    latest: Optional[Memory] = None
    first_tick: int = 0
    last_tick: int = 0


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(dot / (na * nb))


def _normalize_query(query: str) -> str:
    return " ".join(query.split()).lower()


class ConfirmationGate:
    """Buffers memory-write reports until ``required`` distinct queries agree."""

    def __init__(
        self,
        required: int,
        similarity_threshold: float,
        embed_fn: Optional[EmbedFn] = None,
        max_age: Optional[int] = None,
    ):
        if required < 1:
            raise ValueError(f"required confirmations must be >= 1, got {required}")
        if max_age is not None and max_age < 1:
            raise ValueError(f"max_age must be >= 1 when set, got {max_age}")
        self.required = required
        self.similarity_threshold = similarity_threshold
        self.max_age = max_age
        self._embed_fn = embed_fn
        self._groups: dict[str, _PendingGroup] = {}
        self._tick = 0
        # Telemetry: reports/groups dropped by the sliding window.
        self.expired_groups = 0
        self.expired_reports = 0

    # ------------------------------------------------------------------

    @property
    def pending_groups(self) -> int:
        return len(self._groups)

    @property
    def pending_reports(self) -> int:
        return sum(len(g.queries) for g in self._groups.values())

    def _embed(self, text: str) -> List[float]:
        if self._embed_fn is None:
            # Lazy: the embedding model is only loaded when a CREATE report
            # actually needs matching (and never at N=1).
            from src.config import config
            from src.memory.embedding import get_embedding_function
            self._embed_fn = get_embedding_function(config.embedding_model)
        return list(self._embed_fn([text])[0])

    def _prune(self) -> None:
        """Drop groups whose last report is older than ``max_age`` ticks."""
        if self.max_age is None:
            return
        stale = [
            gid for gid, g in self._groups.items()
            if self._tick - g.last_tick > self.max_age
        ]
        for gid in stale:
            self.expired_reports += len(self._groups[gid].queries)
            self.expired_groups += 1
            del self._groups[gid]

    def _match_create(
        self, verdict: JudgeVerdict, embedding: List[float],
    ) -> tuple[Optional[_PendingGroup], Optional[float]]:
        best: Optional[_PendingGroup] = None
        best_sim: Optional[float] = None
        for g in self._groups.values():
            if g.action != EvolutionAction.CREATE or g.verdict != verdict:
                continue
            sim = _cosine(embedding, g.anchor_embedding or [])
            if best_sim is None or sim > best_sim:
                best, best_sim = g, sim
        if best is not None and best_sim is not None and best_sim >= self.similarity_threshold:
            return best, best_sim
        return None, best_sim

    def report(
        self,
        *,
        action: EvolutionAction,
        verdict: JudgeVerdict,
        user_query: str,
        target_id: Optional[str] = None,
        memory: Optional[Memory] = None,
    ) -> ConfirmationResult:
        """Record one report; return whether the change is now confirmed.

        Each call is one interaction tick. Stale groups are pruned first, so a
        report can neither be confirmed by, nor revive, a group that has aged
        out. On confirmation the group is removed and its latest drafted cell
        plus a release reason are returned for the caller to commit and log.
        """
        if action not in (EvolutionAction.CREATE, EvolutionAction.UPDATE, EvolutionAction.DELETE):
            raise ValueError(f"only CREATE/UPDATE/DELETE are gated, got {action}")

        self._tick += 1
        self._prune()

        similarity: Optional[float] = None
        group: Optional[_PendingGroup] = None
        anchor: Optional[List[float]] = None

        if action == EvolutionAction.CREATE:
            if memory is None:
                raise ValueError("CREATE reports need the drafted memory")
            anchor = self._embed(memory.to_document())
            group, similarity = self._match_create(verdict, anchor)
        else:
            if not target_id:
                raise ValueError(f"{action.value} reports need a target_id")
            for g in self._groups.values():
                if g.action == action and g.verdict == verdict and g.target_id == target_id:
                    group = g
                    break

        if group is None:
            group = _PendingGroup(
                group_id=uuid.uuid4().hex[:12],
                action=action,
                verdict=verdict,
                target_id=target_id,
                anchor_embedding=anchor,
                first_tick=self._tick,
                last_tick=self._tick,
            )
            self._groups[group.group_id] = group

        key = _normalize_query(user_query)
        counted = key not in group.queries
        if counted:
            group.queries.add(key)
            group.digests.append(_digest(key))
            group.last_tick = self._tick
            if memory is not None:
                group.latest = memory

        count = len(group.queries)
        confirmed = count >= self.required
        reason: Optional[dict] = None
        if confirmed:
            reason = {
                "group_id": group.group_id,
                "reports": count,
                "span": group.last_tick - group.first_tick,
                "queries": list(group.digests),
            }
            del self._groups[group.group_id]

        return ConfirmationResult(
            confirmed=confirmed,
            group_id=group.group_id,
            count=count,
            required=self.required,
            counted=counted,
            similarity=similarity,
            memory=group.latest if confirmed else None,
            reason=reason,
        )
