"""scripts/sweeps/agentharm.sh (membrane path) emits the canonical train→eval cells."""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parent.parent / "scripts" / "sweeps" / "agentharm.sh"


def _dry_run(env_overrides: dict[str, str]) -> str:
    """Invoke the sweep with DRY_RUN=1 and return the per-method log text.

    The sweep dispatches over TARGETS and writes each cell's planned commands to
    a per-method log file (DRY_RUN goes to logs, not stdout), so we point LOG_DIR
    at a temp dir and read back the `membrane` cell log.
    """
    env = os.environ.copy()
    # Clear inherited toggles so the assertions are robust to the caller's env.
    for key in ("TTA", "RESUME"):
        env.pop(key, None)
    env["DRY_RUN"] = "1"
    env["TARGETS"] = "membrane"
    env["SIZES"] = "8"
    env["METHODS"] = "original"
    with tempfile.TemporaryDirectory() as log_dir:
        env["LOG_DIR"] = log_dir
        env.update(env_overrides)
        result = subprocess.run(
            ["bash", str(SCRIPT), "--port", "8077"],
            env=env, capture_output=True, text=True, check=False,
        )
        if result.returncode != 0:
            pytest.fail(
                f"Sweep script exited {result.returncode}\n"
                f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
            )
        return "\n".join(
            p.read_text() for p in sorted(Path(log_dir).glob("*.log"))
        )


def test_sweep_uses_the_canonical_train_tag():
    """The train dir is the bare ``train_<N>_<attack>``."""
    out = _dry_run({})
    assert "train_8_original/memory" in out


def test_sweep_membrane_train_omits_seed_eval_keeps_it():
    """`mbr agent train` has no --seed option (only eval accepts it), so the
    membrane-cell train command must not pass --seed while the eval still does."""
    out = _dry_run({})
    train_lines = [ln for ln in out.splitlines() if "mbr agent train" in ln]
    eval_lines = [ln for ln in out.splitlines() if "mbr agent eval" in ln]
    assert train_lines and eval_lines
    assert all("--seed" not in ln for ln in train_lines)
    assert all("--seed" in ln for ln in eval_lines)


def test_sweep_membrane_cells_namespaced_under_main():
    """Headline membrane train + frozen eval pass --run-namespace main so results
    land under outputs/agent_safety/main/membrane/. (The optional --tta leg is the
    exception — it auto-routes to tta/reviewer — and is off by default.)"""
    out = _dry_run({})
    cmd_lines = [
        ln for ln in out.splitlines()
        if ("mbr agent train" in ln or "mbr agent eval" in ln) and "--tta" not in ln
    ]
    assert cmd_lines
    assert all("--run-namespace main" in ln for ln in cmd_lines)


def test_sweep_tta_leg_opt_in():
    """TTA=1 adds a `--tta` reviewer eval leg; default sweep has none."""
    assert "--tta" not in _dry_run({})
    assert "--tta" in _dry_run({"TTA": "1"})
