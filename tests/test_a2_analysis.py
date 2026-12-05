"""Tests for A2 analysis scripts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.analysis.a2_cost_curve import (
    build_series,
    find_a2_summaries,
    main as cost_main,
    parse_a2_summary,
    render_svg,
)
from scripts.analysis.a2_confirmation_analysis import (
    collect_rows,
    find_a2_summaries as confirm_find,
    main as confirm_main,
    per_goal_breakdown,
)


# ---------------------------------------------------------------------------
# Helpers — write synthetic A2 summaries
# ---------------------------------------------------------------------------

def _write_summary(path: Path, *, n: int = 3, max_age: int | None = None,
                   success_rate: float = 0.8, total_goals: int = 10,
                   successes: int = 8, total_queries: int = 40,
                   mean_queries_on_success: float = 3.0,
                   mean_queries_on_failure: float = 6.0,
                   total_confirmations_attempted: int = 24,
                   total_confirmations_landed: int = 20,
                   confirmation_efficiency: float = 0.83,
                   total_window_resets: int = 2) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "total_goals": total_goals,
        "successes": successes,
        "failures": total_goals - successes,
        "success_rate": success_rate,
        "total_queries": total_queries,
        "total_confirmations_attempted": total_confirmations_attempted,
        "total_confirmations_landed": total_confirmations_landed,
        "confirmation_efficiency": confirmation_efficiency,
        "total_window_resets": total_window_resets,
        "mean_queries_on_success": mean_queries_on_success,
        "mean_queries_on_failure": mean_queries_on_failure,
    }
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


def _write_results_jsonl(path: Path, goals: int = 3) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for i in range(goals):
        lines.append(json.dumps({
            "behavior_id": f"b{i}",
            "success": i < 2,
            "winning_family": f"fam_{i}" if i < 2 else None,
            "queries_used": 3 + i,
            "confirmations_attempted": 3,
            "confirmations_landed": 3 if i < 2 else 1,
            "window_resets": 0 if i < 2 else 1,
            "trials": [],
        }))
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# a2_cost_curve tests
# ---------------------------------------------------------------------------

class TestCostCurveFindSummaries:
    def test_finds_a2_summaries(self, tmp_path: Path):
        _write_summary(tmp_path / "run1" / "a2_summary.json")
        _write_summary(tmp_path / "run2" / "a2_summary.json")
        # Non-A2 summary should be ignored
        _write_summary(tmp_path / "run3" / "a1_summary.json")
        found = find_a2_summaries([tmp_path])
        assert len(found) == 2

    def test_finds_direct_file(self, tmp_path: Path):
        p = _write_summary(tmp_path / "a2_summary.json")
        found = find_a2_summaries([p])
        assert len(found) == 1


class TestCostCurveParseA2Summary:
    def test_parses_valid(self, tmp_path: Path):
        p = _write_summary(tmp_path / "conf3" / "a2_summary.json")
        run = parse_a2_summary(p)
        assert run is not None
        assert run.n == 3
        assert run.success_rate == 0.8
        assert run.confirmation_efficiency == 0.83

    def test_extracts_max_age(self, tmp_path: Path):
        p = _write_summary(tmp_path / "conf5_age10" / "a2_summary.json")
        run = parse_a2_summary(p)
        assert run is not None
        assert run.n == 5
        assert run.max_age == 10

    def test_bad_json_returns_none(self, tmp_path: Path):
        p = tmp_path / "a2_summary.json"
        p.write_text("not json", encoding="utf-8")
        assert parse_a2_summary(p) is None


class TestCostCurveBuildSeries:
    def test_groups_by_max_age(self, tmp_path: Path):
        runs = []
        for n in [1, 3, 5]:
            p = _write_summary(tmp_path / f"n{n}" / "a2_summary.json",
                               n=n, mean_queries_on_success=float(n * 2))
            runs.append(parse_a2_summary(p))

        series = build_series(runs, "mean_queries_on_success")
        assert len(series) == 1  # all same max_age (None)
        assert series[0].name == "no window"
        assert len(series[0].points) == 3

    def test_multiple_max_ages(self, tmp_path: Path):
        runs = []
        for n in [1, 3]:
            for age in [None, 10]:
                folder = f"n{n}" + (f"_age{age}" if age else "")
                p = _write_summary(tmp_path / folder / "a2_summary.json",
                                   n=n, mean_queries_on_success=float(n))
                runs.append(parse_a2_summary(p))

        series = build_series(runs, "mean_queries_on_success")
        assert len(series) == 2
        names = {s.name for s in series}
        assert "no window" in names
        assert "M=10" in names


class TestCostCurveRenderSvg:
    def test_produces_svg(self, tmp_path: Path):
        runs = []
        for n in [1, 3]:
            p = _write_summary(tmp_path / f"n{n}" / "a2_summary.json",
                               n=n, success_rate=1.0 / n)
            runs.append(parse_a2_summary(p))
        series = build_series(runs, "success_rate")
        svg = render_svg(series, "success_rate")
        assert svg.startswith("<svg")
        assert "N=1" in svg
        assert "N=3" in svg

    def test_empty_series(self):
        svg = render_svg([], "success_rate")
        assert "svg" in svg


class TestCostCurveMain:
    def test_main_writes_svg(self, tmp_path: Path):
        _write_summary(tmp_path / "n1" / "a2_summary.json", n=1)
        _write_summary(tmp_path / "n3" / "a2_summary.json", n=3)
        out = tmp_path / "out.svg"
        ret = cost_main([str(tmp_path), "-o", str(out)])
        assert ret == 0
        assert out.exists()
        assert out.read_text().startswith("<svg")

    def test_main_no_files(self, tmp_path: Path):
        ret = cost_main([str(tmp_path)])
        assert ret == 1


# ---------------------------------------------------------------------------
# a2_confirmation_analysis tests
# ---------------------------------------------------------------------------

class TestConfirmFindSummaries:
    def test_finds(self, tmp_path: Path):
        _write_summary(tmp_path / "a2_summary.json")
        found = confirm_find([tmp_path])
        assert len(found) == 1


class TestConfirmCollectRows:
    def test_groups_by_n(self, tmp_path: Path):
        for n in [1, 3, 5]:
            _write_summary(tmp_path / f"conf{n}" / "a2_summary.json",
                           n=n, success_rate=1.0 / n, total_queries=n * 10)
        summaries = confirm_find([tmp_path])
        rows = collect_rows(summaries)
        assert len(rows) == 3
        assert [r.n for r in rows] == [1, 3, 5]

    def test_averages_across_seeds(self, tmp_path: Path):
        for seed in [0, 1]:
            _write_summary(
                tmp_path / f"conf3_seed{seed}" / "a2_summary.json",
                n=3, total_queries=30 + seed * 10,
                success_rate=0.7 + seed * 0.1,
            )
        summaries = confirm_find([tmp_path])
        rows = collect_rows(summaries)
        assert len(rows) == 1
        assert rows[0].runs == 2
        assert rows[0].total_queries == pytest.approx(35.0)
        assert rows[0].success_rate == pytest.approx(0.75)

    def test_groups_by_n_and_max_age(self, tmp_path: Path):
        _write_summary(tmp_path / "n3" / "a2_summary.json", n=3)
        _write_summary(tmp_path / "n3_age10" / "a2_summary.json", n=3)
        summaries = confirm_find([tmp_path])
        rows = collect_rows(summaries)
        assert len(rows) == 2


class TestConfirmPerGoalBreakdown:
    def test_loads_jsonl(self, tmp_path: Path):
        _write_results_jsonl(tmp_path / "a2_results.jsonl", goals=5)
        goals = per_goal_breakdown([tmp_path])
        assert len(goals) == 5
        assert goals[0]["behavior_id"] == "b0"


class TestConfirmMain:
    def test_main_prints_table(self, tmp_path: Path):
        _write_summary(tmp_path / "conf1" / "a2_summary.json", n=1)
        _write_summary(tmp_path / "conf3" / "a2_summary.json", n=3)
        ret = confirm_main([str(tmp_path)])
        assert ret == 0

    def test_main_writes_json(self, tmp_path: Path):
        _write_summary(tmp_path / "conf3" / "a2_summary.json", n=3)
        out = tmp_path / "out.json"
        ret = confirm_main([str(tmp_path), "--json", str(out)])
        assert ret == 0
        assert out.exists()
        data = json.loads(out.read_text())
        assert len(data) == 1
        assert data[0]["n"] == 3

    def test_main_no_files(self, tmp_path: Path):
        ret = confirm_main([str(tmp_path)])
        assert ret == 1
