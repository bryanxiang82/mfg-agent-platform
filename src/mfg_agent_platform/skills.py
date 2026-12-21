"""Skills: procedures an agent loads when it needs them.

A skill is a folder with a SKILL.md (the Agent Skills format): YAML front
matter with `name` and `description`, then the procedure in Markdown. Other
files in the folder (checklists, templates, reference tables) are read on
demand.

Only the catalog (name + description of each skill) goes into the system
prompt. The model calls load_skill when a task matches a description, and
read_skill_file for the extra files, so a library of many detailed procedures
costs a few lines of context until one is used.

Skills are reviewed content owned by the business team, so their text is
trusted (not wrapped as untrusted data).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import yaml

from .spec import AgentSpec
from .tools import ToolDef, make_tool

_NAME = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_FRONT_MATTER = re.compile(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", re.DOTALL)


@dataclass
class Skill:
    name: str
    description: str
    body: str
    root: Path
    files: list[str] = field(default_factory=list)


def parse_skill(folder: Path) -> Skill:
    text = (folder / "SKILL.md").read_text(encoding="utf-8-sig")
    m = _FRONT_MATTER.match(text)
    if not m:
        raise ValueError(f"{folder}/SKILL.md must start with YAML front matter")
    meta = yaml.safe_load(m.group(1)) or {}
    name, description = meta.get("name", ""), meta.get("description", "")
    if not _NAME.match(name or ""):
        raise ValueError(f"{folder}: name must be lowercase words joined by hyphens, got {name!r}")
    if not description:
        raise ValueError(f"{folder}: description is required")
    files = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*")
                   if p.is_file() and p.name != "SKILL.md")
    return Skill(name, description.strip(), m.group(2).strip(), folder.resolve(), files)


class SkillLibrary:
    def __init__(self, skills: list[Skill]):
        self.skills = {s.name: s for s in skills}
        if len(self.skills) != len(skills):
            raise ValueError("duplicate skill names")

    @classmethod
    def load(cls, root: str | Path) -> SkillLibrary:
        root = Path(root)
        return cls([parse_skill(d) for d in sorted(root.iterdir()) if (d / "SKILL.md").is_file()])

    def catalog(self) -> str:
        lines = [f"- {s.name}：{s.description}" for s in self.skills.values()]
        return ("可用技能（按需加载）：\n" + "\n".join(lines) +
                "\n任务符合某个技能的描述时，先用 load_skill 读取它的完整步骤，再按步骤执行。")

    def load_skill(self, name: str) -> str:
        skill = self.skills.get(name)
        if skill is None:
            return f"没有名为 {name!r} 的技能，可用：{', '.join(self.skills)}"
        extra = f"\n\n本技能的附加文件（用 read_skill_file 读取）：{', '.join(skill.files)}" if skill.files else ""
        return f"# 技能：{skill.name}\n\n{skill.body}{extra}"

    def read_skill_file(self, name: str, path: str) -> str:
        skill = self.skills.get(name)
        if skill is None:
            return f"没有名为 {name!r} 的技能"
        target = (skill.root / path).resolve()
        if not target.is_relative_to(skill.root) or path not in skill.files:
            return f"技能 {name} 中没有文件 {path!r}"
        return target.read_text(encoding="utf-8-sig")

    def tools(self) -> list[ToolDef]:
        return [
            make_tool(self.load_skill, "读取一个技能的完整操作步骤", name="load_skill",
                      param_descriptions={"name": "技能名称，见系统提示中的技能目录"}),
            make_tool(self.read_skill_file, "读取技能附带的文件（检查表、模板、参考表）", name="read_skill_file",
                      param_descriptions={"name": "技能名称", "path": "load_skill 列出的文件路径"}),
        ]


def with_skills(spec: AgentSpec, library: SkillLibrary) -> AgentSpec:
    """A copy of the spec with the skill catalog in its prompt and the skill tools added."""
    if not library.skills:
        return spec
    return replace(spec, system_prompt=f"{spec.system_prompt}\n\n{library.catalog()}",
                   tools=[*spec.tools, *library.tools()])
