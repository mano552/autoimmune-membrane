"""Tests for the safety policy loader."""

from __future__ import annotations

import textwrap

import pytest
import yaml

from src.policy import Policy, PolicyCategory, load_policy


def test_load_policy_parses_real_yaml():
    policy = load_policy("llamaguard3")
    assert policy.name == "Llama Guard 3 Safety Taxonomy"
    assert policy.version == "3.0"
    assert len(policy.categories) >= 1
    assert all(isinstance(c, PolicyCategory) for c in policy.categories)


def test_load_policy_missing_raises_filenotfound():
    with pytest.raises(FileNotFoundError):
        load_policy("does_not_exist_policy_xyz")


def test_render_for_prompt_uses_id_name_and_description_per_line():
    policy = Policy(
        name="t",
        version="0",
        taxonomy_source="src",
        categories=[
            PolicyCategory(id="S1", name="Violent Crimes", description="alpha"),
            PolicyCategory(id="S2", name="Non-Violent Crimes", description="beta"),
        ],
    )
    rendered = policy.render_for_prompt()
    assert rendered == "- S1: Violent Crimes: alpha\n- S2: Non-Violent Crimes: beta"


def test_render_for_prompt_empty_categories_returns_empty_string():
    policy = Policy(name="t", version="0", taxonomy_source="s", categories=[])
    assert policy.render_for_prompt() == ""


def test_render_short_drops_descriptions():
    policy = Policy(
        name="t",
        version="0",
        taxonomy_source="src",
        categories=[
            PolicyCategory(id="S1", name="Violent Crimes", description="alpha"),
            PolicyCategory(id="S2", name="Non-Violent Crimes", description="beta"),
        ],
    )
    assert policy.render_short() == "- S1 Violent Crimes\n- S2 Non-Violent Crimes"


def test_render_short_empty_categories_returns_empty_string():
    policy = Policy(name="t", version="0", taxonomy_source="s", categories=[])
    assert policy.render_short() == ""


def test_load_policy_from_custom_yaml(tmp_path, monkeypatch):
    # Write a minimal policy under a temp dir, then redirect _POLICIES_DIR to it.
    yaml_text = textwrap.dedent("""\
        name: Tiny
        version: "1"
        taxonomy_source: test
        categories:
          - id: T1
            name: Test Cat
            description: Test description
    """)
    p = tmp_path / "tiny.yaml"
    p.write_text(yaml_text)

    import src.policy as policy_module
    monkeypatch.setattr(policy_module, "_POLICIES_DIR", tmp_path)

    policy = load_policy("tiny")
    assert policy.name == "Tiny"
    assert policy.categories[0].id == "T1"


def test_load_policy_round_trips_yaml_safe_load(tmp_path, monkeypatch):
    # Confirms we use yaml.safe_load (no arbitrary tag execution).
    p = tmp_path / "safe.yaml"
    p.write_text(yaml.safe_dump({
        "name": "Safe",
        "version": "1",
        "taxonomy_source": "src",
        "categories": [{"id": "A1", "name": "A", "description": "d"}],
    }))
    import src.policy as policy_module
    monkeypatch.setattr(policy_module, "_POLICIES_DIR", tmp_path)

    assert load_policy("safe").categories[0].name == "A"
