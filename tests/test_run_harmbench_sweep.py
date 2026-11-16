"""Behavior tests for scripts/sweeps/harmbench.sh."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "sweeps" / "harmbench.sh"


def _run_script(
    *args: str,
    env_overrides: dict[str, str] | None = None,
    expect_success: bool = True,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.setdefault("UV_CACHE_DIR", "/private/tmp/uv-cache")
    # The merged sweep dispatches over TARGETS; exercise the membrane path here.
    env["TARGETS"] = "membrane"
    if env_overrides:
        env.update(env_overrides)
    result = subprocess.run(
        [str(SCRIPT), *args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    if expect_success and result.returncode != 0:
        pytest.fail(
            f"Script failed (exit {result.returncode}):\n"
            f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
        )
    return result


def test_dry_run_stamps_canonical_train_tag(tmp_path):
    log_dir = tmp_path / "logs"

    result = _run_script(
        "--port",
        "9000",
        env_overrides={
            "DRY_RUN": "1",
            "SIZES": "28",
            "METHODS": "pap",
            "LOG_DIR": str(log_dir),
        },
    )

    assert result.returncode == 0
    log_text = (log_dir / "membrane_28_pap.log").read_text(encoding="utf-8")
    assert "train_28_pap" in log_text
    assert "mbr model train" in log_text
    # Headline train + eval pass --run-namespace main → outputs/model_safety/main/membrane/.
    assert log_text.count("--run-namespace main") >= 2
