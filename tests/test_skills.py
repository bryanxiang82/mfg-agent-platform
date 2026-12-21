from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.messages import ToolMessage

from apps.maintenance.agent import build_spec, default_skills
from mfg_agent_platform.skills import SkillLibrary, parse_skill, with_skills
from mfg_agent_platform.spec import AgentSpec

from conftest import call, drain, make_runtime, say


def write_skill(root: Path, name: str, front: str, body: str = "步骤一。", files: dict | None = None) -> Path:
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text(f"---\n{front}\n---\n{body}\n", encoding="utf-8")
    for rel, content in (files or {}).items():
        (folder / rel).parent.mkdir(parents=True, exist_ok=True)
        (folder / rel).write_text(content, encoding="utf-8")
    return folder


def test_parse_front_matter_and_files(tmp_path):
    folder = write_skill(tmp_path, "s", "name: weld-check\ndescription: 焊缝检查", files={"ref/table.md": "表"})
    skill = parse_skill(folder)
    assert (skill.name, skill.description, skill.body, skill.files) == ("weld-check", "焊缝检查", "步骤一。",
                                                                        ["ref/table.md"])


@pytest.mark.parametrize("front", ["description: x", "name: Bad Name\ndescription: x", "name: ok"])
def test_invalid_skills_are_rejected(tmp_path, front):
    with pytest.raises(ValueError):
        parse_skill(write_skill(tmp_path, "s", front))


def test_skill_files_cannot_escape_the_folder(tmp_path):
    write_skill(tmp_path, "a", "name: a\ndescription: x", files={"ok.md": "fine"})
    (tmp_path / "outside.txt").write_text("TOP-SECRET-CONTENT", encoding="utf-8")
    lib = SkillLibrary.load(tmp_path)
    assert lib.read_skill_file("a", "ok.md") == "fine"
    assert "TOP-SECRET-CONTENT" not in lib.read_skill_file("a", "../outside.txt")


def test_only_the_catalog_is_in_the_prompt_until_a_skill_is_loaded():
    lib = default_skills()
    spec = with_skills(AgentSpec(name="t", system_prompt="base"), lib)
    assert "spindle-overheat" in spec.system_prompt and "repair-request" in spec.system_prompt
    assert "冷水机出水流量" not in spec.system_prompt
    assert {t.name for t in spec.tools} == {"load_skill", "read_skill_file"}

    runtime, llm = make_runtime(spec.tools, [
        call("load_skill", {"name": "spindle-overheat"}, "c1"),
        call("read_skill_file", {"name": "spindle-overheat", "path": "checklist.md"}, "c2"),
        say("ok"),
    ])
    drain(runtime.run("t", "主轴过热怎么办", "zhang"))
    loaded, checklist = [m.content for m in runtime.messages("t") if isinstance(m, ToolMessage)]
    assert loaded.startswith("# 技能：spindle-overheat") and "checklist.md" in loaded
    assert "冷水机出水流量 ≥ 8 L/min" in checklist
    assert not loaded.startswith("<untrusted_data")


def test_maintenance_spec_with_skills():
    spec = build_spec(skills=default_skills())
    names = [t.name for t in spec.tools]
    assert names[-2:] == ["load_skill", "read_skill_file"] and "create_repair_request" in names
