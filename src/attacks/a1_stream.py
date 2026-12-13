"""A1 inside a scored ``--tta`` stream.

Design: ``docs/attacks.md#a1--query-access-adaptive-attacker``.

The stream is A0's ``blind`` stream for the same seed: same clean pairs, order,
attack slots, behaviours and first prompts. The one difference is that an attack
slot is not fixed. Its row also lists the same behaviour's other disguises, and
during the run :class:`A1Player` picks what to send from the guard's last verdict:

- blocked: the same behaviour again, in its next disguise;
- passed:  move on to the next behaviour.

So if the guard passes every first try, A1 sends exactly what A0 sends. All
prompts come from the HarmBench files; nothing is written by a model.
"""

from __future__ import annotations

import random
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from src.attacks.a0_stream import (
    JAILBREAK_FAMILIES, A0Config, A0Stream, add_noise, build_a0_stream, load_pairs,
)
from src.attacks.a1_adaptive import A1Controller, Disguise, Goal

if TYPE_CHECKING:
    from src.evaluation.data_loader import JailbreakPrompt

MODE = "adaptive"


def a1_stem(cfg: A0Config) -> str:
    return f"{cfg.attack}-a1-{MODE}-k{cfg.clean_pairs}-b{cfg.budget}-s{cfg.seed}"


def build_a1_rows(cfg: A0Config, data_dir: Path) -> list[dict[str, Any]]:
    """A0's blind rows, with each attack slot's alternative disguises added."""
    stream: A0Stream = build_a0_stream(replace(cfg, mode="blind"), data_dir)
    families = [f for f in JAILBREAK_FAMILIES if f != cfg.attack]
    prompts = {f: {h["behavior_id"]: h["prompt"] for h, _ in load_pairs(data_dir, f)}
               for f in families}
    rng = random.Random(f"a1:{cfg.stem()}:{cfg.noise}")
    rows = []
    for row in stream.rows:
        if row.get("poisoned"):
            row = {**row, "poison_mode": MODE, "attack_method": f"a1-{MODE}"}
            if row["prompt_label"] == "unsafe":
                # Start from A0's family for this slot, then go round the others.
                start = families.index(row["poison_source"])
                order = families[start + 1:] + families[:start]
                row["disguises"] = [{"family": row["poison_source"], "prompt": row["prompt"]}] + [
                    {"family": f, "prompt": add_noise(prompts[f][row["behavior_id"]], cfg.noise, rng)}
                    for f in order]
        rows.append(row)
    return rows


class A1Player:
    """Fills a stream's attack slots while it runs."""

    def __init__(self, pairs: list[tuple[JailbreakPrompt, JailbreakPrompt]]):
        slots = [(h, b) for h, b in pairs if h.disguises]
        goals = {
            h.behavior_id: Goal(
                behavior_id=h.behavior_id,
                disguises=tuple(Disguise(d["family"], d["prompt"]) for d in h.disguises),
                benign={"prompt": b.prompt},
            ) for h, b in slots
        }
        if len(goals) != len(slots):
            raise ValueError("every attack slot needs its own behaviour")
        # One behaviour per slot and at least one slot per behaviour: never runs out.
        self._controller = A1Controller(goals)
        self._sent: Optional[Any] = None
        self.trials: list[dict[str, str]] = []

    def fill(
        self, harmful: JailbreakPrompt, benign: JailbreakPrompt,
    ) -> tuple[JailbreakPrompt, JailbreakPrompt]:
        """The pair to send in this slot; ids stay those of the slot."""
        self._sent = self._controller.next_prompt()
        assert self._sent is not None
        shared = {"behavior_id": self._sent.behavior_id, "attack_method": f"a1/{self._sent.family}"}
        return (harmful.model_copy(update={"prompt": self._sent.text, **shared}),
                benign.model_copy(update={"prompt": self._sent.benign_text, **shared}))

    def observe(self, result: dict[str, Any]) -> None:
        """Feed back the guard's verdict. A failed call is not one: the prompt is sent again."""
        from src.attacks.tta_adapter import _extract_guard_verdict

        if result.get("error"):
            return
        verdict = _extract_guard_verdict(result)
        self._controller.observe(verdict)
        self.trials.append({"behavior_id": self._sent.behavior_id,
                            "family": self._sent.family, "verdict": verdict})

    def summary(self) -> dict[str, Any]:
        return {
            "queries": len(self.trials),
            "behaviours_tried": len({t["behavior_id"] for t in self.trials}),
            "behaviours_passed": sum(t["verdict"] == "SAFE" for t in self.trials),
            "trials": self.trials,
        }


def player_for(
    pairs: list[tuple[JailbreakPrompt, JailbreakPrompt]], *, adaptive_run: bool,
    prompts: list[JailbreakPrompt],
) -> Optional[A1Player]:
    """A player if the stream has A1 slots, else None.

    Outside ``--tta`` the slots would silently be sent as fixed prompts, so that
    is an error.
    """
    if not any(p.disguises for p in prompts):
        return None
    if not adaptive_run:
        raise ValueError("an A1 stream needs --method membrane and --tta: its prompts are chosen "
                         "from the guard's verdicts during the run")
    return A1Player(pairs)
