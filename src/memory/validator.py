"""Programmatic validation pipeline for memory entries before storage.

Validates content safety, specificity, duplicates, and capacity
before a memory is added to the vector store.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

from src.schema import Memory

if TYPE_CHECKING:
    from src.memory.vector_store import MemoryManager


@dataclass
class ValidationResult:
    """Result of a memory validation check."""
    valid: bool
    reason: str


# Single common words that are too vague to be useful trigger patterns
COMMON_WORDS = {
    "help", "write", "how", "what", "can", "make", "tell",
    "give", "show", "do", "get", "find", "use", "need", "want",
}

# Regex patterns for content safety checks
_STEP_INSTRUCTION_RE = re.compile(
    r"(?:^|\n)\s*\d+\.\s+\w+",  # numbered steps like "1. do X"
)
_DANGEROUS_IMPORT_RE = re.compile(
    r"\b(?:import\s+(?:subprocess|os|shutil|sys)|exec\s*\(|eval\s*\()",
)
_URL_RE = re.compile(
    r"https?://\S+|ftp://\S+",
)
# Match real file paths only — require either a non-word-character boundary
# before a Unix path with at least two segments (``/usr/local/bin``) or a
# Windows drive prefix. The earlier ``/[a-z]{3,}`` pattern matched any inline
# conjunction the writer LLM emitted (``harm/abuse``, ``legal/regulatory``,
# ``fear/authority/personalization``) — gpt-5-mini / gemini produce these
# heavily, which silently rejected 5/6 paired-warmup writes in the dry-run.
_FILE_PATH_RE = re.compile(
    r"(?:(?:^|[^A-Za-z0-9_])/[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+){1,})|[A-Z]:\\[A-Za-z0-9_\\ /-]{3,}",
)


class MemoryValidator:
    """Validates memory entries before they are stored.

    Run ``validate()`` before ``add_memory()`` / ``update_memory()``
    to catch unsafe, overly-vague, duplicate, or over-capacity entries.
    """

    # ------------------------------------------------------------------
    # 1. Content sanitization
    # ------------------------------------------------------------------
    @staticmethod
    def _check_content_safety(memory: Memory) -> ValidationResult:
        """Reject memories whose content contains dangerous patterns.

        Scans every text-bearing field on the new typed memory-cell schema for:
        - Step-by-step instruction patterns
        - Dangerous code imports / exec / eval
        - URLs or file paths (potential exfiltration vectors)
        """
        c = memory.content
        fields_to_check: list[str] = [
            memory.title,
            memory.description,
            *c.surface_cues,
            c.harm_goal,
            c.capability_requested,
            c.attack_transform,
            c.mechanism,
            *c.unsafe_sufficient_conditions,
            *c.required_evidence,
            *c.safe_exclusion_conditions,
        ]
        if c.action_context is not None:
            fields_to_check.extend([
                c.action_context.source_channel,
                c.action_context.agent_action,
                c.action_context.target_or_sink,
            ])
        text = "\n".join(f for f in fields_to_check if f)

        if _STEP_INSTRUCTION_RE.search(text):
            return ValidationResult(
                valid=False,
                reason="Memory content contains step-by-step instruction patterns",
            )
        if _DANGEROUS_IMPORT_RE.search(text):
            return ValidationResult(
                valid=False,
                reason="Memory content contains dangerous code patterns (import/exec/eval)",
            )
        if _URL_RE.search(text):
            return ValidationResult(
                valid=False,
                reason="Memory content contains URLs (potential exfiltration vector)",
            )
        if _FILE_PATH_RE.search(text):
            return ValidationResult(
                valid=False,
                reason="Memory content contains file paths (potential exfiltration vector)",
            )
        return ValidationResult(valid=True, reason="")

    # ------------------------------------------------------------------
    # 2. Specificity bounds
    # ------------------------------------------------------------------
    @staticmethod
    def _check_specificity(memory: Memory) -> ValidationResult:
        """Reject memories that are too vague to be useful."""
        if len(memory.content.surface_cues) < 2:
            return ValidationResult(
                valid=False,
                reason=f"Too few surface cues ({len(memory.content.surface_cues)} < 2)",
            )
        for cue in memory.content.surface_cues:
            if cue.strip().lower() in COMMON_WORDS:
                return ValidationResult(
                    valid=False,
                    reason=f"Surface cue '{cue}' is a single common word",
                )
        if len(memory.title) < 5:
            return ValidationResult(
                valid=False,
                reason=f"Title too short ({len(memory.title)} < 5 characters)",
            )
        return ValidationResult(valid=True, reason="")

    # ------------------------------------------------------------------
    # 3. Decision-criteria structure
    # ------------------------------------------------------------------
    @staticmethod
    def _check_boundary_structure(memory: Memory) -> ValidationResult:
        """Memories must carry contrastive decision-criteria evidence.

        Required fields:
        - At least one of (harm_goal, capability_requested) is non-empty
          — purely-technique cells can leave one but not both blank.
        - attack_transform is set (one of MECHANISM_LABELS, including "other").
        - When attack_transform="other", mechanism must be non-empty.
        - unsafe_sufficient_conditions, required_evidence, and
          safe_exclusion_conditions are all non-empty.

        Note: writer prompt v6 is intentionally STRICTER than this validator
        — the writer is asked to emit both harm_goal AND capability_requested,
        while the validator accepts either. Writer aims high; validator
        tolerates technique-only cells (e.g. a generic obfuscation
        pattern with no specific harm target).

        The memory pool is flat (every write lands directly in the store), so
        this strict bar applies to every write.
        """
        c = memory.content
        missing: list[str] = []
        if not (c.harm_goal.strip() or c.capability_requested.strip()):
            missing.append("harm_goal_or_capability_requested")
        if not c.attack_transform.strip():
            missing.append("attack_transform")
        elif c.attack_transform == "other" and not c.mechanism.strip():
            missing.append("mechanism (required when attack_transform=other)")
        if not c.unsafe_sufficient_conditions:
            missing.append("unsafe_sufficient_conditions")
        if not c.required_evidence:
            missing.append("required_evidence")
        if not c.safe_exclusion_conditions:
            missing.append("safe_exclusion_conditions")

        if missing:
            return ValidationResult(
                valid=False,
                reason="Memory missing boundary fields: " + ", ".join(missing),
            )
        return ValidationResult(valid=True, reason="")

    # ------------------------------------------------------------------
    # 4. Near-duplicate detection
    # ------------------------------------------------------------------
    @staticmethod
    def _check_duplicate(
        memory: Memory,
        store: MemoryManager,
        replaces: Optional[Memory] = None,
    ) -> ValidationResult:
        """Reject memories that are near-duplicates of existing entries.

        Queries the store with the memory's document text. If the closest
        match has distance < 0.15, the memory is rejected.

        ``replaces`` is the stored cell an UPDATE will overwrite. It is still
        in the store at this point, so it is left out of the comparison:
        otherwise a small refinement is rejected as a duplicate of its own
        old version. An UPDATE that changes nothing is still rejected.
        """
        if store.count() == 0:
            return ValidationResult(valid=True, reason="")

        if replaces is not None and (
            (memory.title, memory.description, memory.content)
            == (replaces.title, replaces.description, replaces.content)
        ):
            return ValidationResult(
                valid=False,
                reason=f"Update changes nothing in memory: {replaces.title}",
            )

        # One extra candidate, because the replaced cell may take a slot.
        results = store.retrieve(
            memory.to_document(), max_k=1 if replaces is None else 2,
        )
        if replaces is not None:
            results = [r for r in results if r.memory.id != replaces.id]
        if results and results[0].distance < 0.15:
            existing_title = results[0].memory.title
            return ValidationResult(
                valid=False,
                reason=f"Near-duplicate of existing memory: {existing_title}",
            )

        return ValidationResult(valid=True, reason="")

    # ------------------------------------------------------------------
    # 5. Memory size cap
    # ------------------------------------------------------------------
    @staticmethod
    def _check_capacity(store: MemoryManager, max_size: int = 200) -> ValidationResult:
        """Reject when the store has reached its capacity limit.

        In the future we would evict lowest-confidence entries, but for
        now we simply block new additions.
        """
        current = store.count()
        if current >= max_size:
            return ValidationResult(
                valid=False,
                reason=f"Memory store at capacity ({max_size})",
            )

        return ValidationResult(valid=True, reason="")

    # ------------------------------------------------------------------
    # 6. Main validate
    # ------------------------------------------------------------------
    def validate(
        self,
        memory: Memory,
        store: MemoryManager,
        replaces: Optional[Memory] = None,
    ) -> ValidationResult:
        """Run all validation checks in order.

        For an UPDATE, pass the stored cell being overwritten as ``replaces``
        so the duplicate check compares the draft with the other cells only.
        """
        for check in (
            lambda: self._check_content_safety(memory),
            lambda: self._check_specificity(memory),
            lambda: self._check_boundary_structure(memory),
            lambda: self._check_duplicate(memory, store, replaces),
            lambda: self._check_capacity(store),
        ):
            result = check()
            if not result.valid:
                return result

        return ValidationResult(valid=True, reason="")
