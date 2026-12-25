"""Quality workflows: two patterns beyond a fixed sequence.

Quality issue analysis (orchestrator-workers): a planner splits the question
into sub-tasks (quality reports, process parameters, equipment records...);
workers search and extract facts in parallel, each fact tied to a passage;
citations that point at no real passage are dropped in code; an aggregator
writes the conclusion from the facts alone. What a user may not read never
reaches a worker, because every search runs as that user.

8D report draft (generator-evaluator): a generator drafts D1-D8 from the
evidence; an evaluator checks it (code: every section filled, key sections
cited, citations real, every number found in the evidence; model: is the root
cause supported, do the actions address it) and the generator revises with
that feedback, up to a fixed number of rounds.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from mfg_agent_platform.rag import KnowledgeBase, make_search_tool
from mfg_agent_platform.rag.tool import parse_hits
from mfg_agent_platform.safety import wrap_untrusted
from mfg_agent_platform.workflow import StepContext, Workflow

# ---- quality issue analysis --------------------------------------------------


class SubTask(BaseModel):
    topic: str = Field(description="子任务主题，例如：质量问题报告、热处理工艺参数、设备维修记录")
    query: str = Field(description="检索语句，包含零件号、报告编号、工序等关键词")


class Plan(BaseModel):
    subtasks: list[SubTask] = Field(description="2 到 4 个互不重复的子任务", max_length=4)


class Fact(BaseModel):
    text: str = Field(description="资料中的一条事实，尽量保留原文的数值和术语")
    citation: int = Field(description="事实所在的资料段落编号")


class Finding(BaseModel):
    facts: list[Fact] = Field(description="与问题相关的事实；资料中没有相关内容时为空列表", max_length=6)


class Report(BaseModel):
    conclusion: str = Field(description="一两句话的结论")
    causes: list[str] = Field(description="原因，只能来自事实列表")
    actions: list[str] = Field(description="已采取或建议的措施，只能来自事实列表")
    gaps: list[str] = Field(description="资料不足、无法确认的地方")


PLANNER = """你是质量工程师，负责把一个质量问题拆成 2 到 4 个检索子任务，分别查找不同类型的资料
（质量问题报告、工艺参数、设备维修与保养记录、检验标准等）。每个子任务给出一个检索语句。
问题涉及原因时，必须有一个子任务专门检索根本原因（检索语句包含“根本原因”和零件号或报告编号）；
问题涉及措施时，必须有一个子任务专门检索纠正措施和预防措施。"""

WORKER = """你负责一个子任务：从资料段落中摘出与问题相关的事实，每条事实注明所在段落编号。
只摘录资料中明确写出的内容，不要推测；资料中没有相关内容时返回空列表。"""

AGGREGATOR = """你是质量经理，根据各子任务摘出的事实，回答用户的质量问题。
原因和措施只能来自事实列表，不要补充事实中没有的内容；资料不足的地方写进 gaps。"""


def quality_analysis(ctx: StepContext, inputs: dict) -> dict:
    question = inputs["question"].strip()

    ctx.progress("拆解子任务")
    plan: Plan = ctx.llm(PLANNER, f"质量问题：{question}", schema=Plan)
    subtasks, seen = [], set()
    for s in plan.subtasks or [SubTask(topic="相关资料", query=question)]:
        if s.query not in seen:
            seen.add(s.query)
            subtasks.append(s)

    ctx.progress(f"并行检索 {len(subtasks)} 个子任务")
    results = ctx.tools([("search_knowledge", {"query": s.query}) for s in subtasks])

    ctx.progress("并行提取事实")
    findings: list[Finding] = ctx.llms([
        (WORKER, f"质量问题：{question}\n子任务：{s.topic}\n\n资料：\n{r.for_model()}", Finding)
        for s, r in zip(subtasks, results)
    ])

    facts: list[dict] = []
    seen_facts: set[str] = set()
    for s, r, f in zip(subtasks, results, findings):
        sources = {h["n"]: h["source"] for h in parse_hits(r.text)}
        for fact in f.facts:
            key = re.sub(r"\s+", "", fact.text)
            # A citation pointing at no real passage is dropped; so is a fact another worker already found.
            if fact.citation in sources and key not in seen_facts:
                seen_facts.add(key)
                facts.append({"topic": s.topic, "text": fact.text, "source": sources[fact.citation]})

    if not facts:
        return {"reply": "没有找到与这个问题相关、且你有权查看的资料，无法分析。", "facts": [],
                "subtasks": [s.model_dump() for s in subtasks]}

    ctx.progress("汇总结论")
    listing = "\n".join(f"F{i}（{x['topic']}）：{x['text']}" for i, x in enumerate(facts, 1))
    report: Report = ctx.llm(AGGREGATOR, f"质量问题：{question}\n\n事实：\n{listing}", schema=Report)

    lines = [f"**结论**：{report.conclusion}"]
    for title, items in (("原因", report.causes), ("措施", report.actions), ("资料不足", report.gaps)):
        if items:
            lines += ["", f"**{title}**："] + [f"- {x}" for x in items]
    lines += ["", "**依据**："] + [f"- F{i} {x['text']}（{x['source']}）" for i, x in enumerate(facts, 1)]
    return {"reply": "\n".join(lines), "facts": facts, "report": report.model_dump(),
            "subtasks": [s.model_dump() for s in subtasks]}


# ---- 8D report draft -----------------------------------------------------------

SECTIONS = ["d1_team", "d2_problem", "d3_containment", "d4_root_cause", "d5_corrective_actions",
            "d6_verification", "d7_prevention", "d8_closure"]
TITLES = dict(zip(SECTIONS, ["D1 团队", "D2 问题描述", "D3 临时措施", "D4 根本原因", "D5 永久纠正措施",
                             "D6 措施验证", "D7 预防再发", "D8 总结"]))
MUST_CITE = ["d2_problem", "d4_root_cause", "d5_corrective_actions"]


class EightD(BaseModel):
    d1_team: str
    d2_problem: str
    d3_containment: str
    d4_root_cause: str
    d5_corrective_actions: str
    d6_verification: str
    d7_prevention: str
    d8_closure: str


class Review(BaseModel):
    issues: list[str] = Field(description="需要修改的问题；没有问题时为空列表", max_length=5)


GENERATOR = """你是质量工程师，根据资料起草 8D 报告。每一节都要写，内容只能来自资料，
引用资料时用 [E编号] 标注，例如 [E2]。资料中没有的信息写“资料中未提及”，不要编造人名、数字或日期。"""

REVIEWER = """你是质量经理，审核 8D 报告草稿。只检查两点：
1. D4 根本原因是否有资料支撑；2. D5 措施是否针对 D4 的根本原因。
发现问题时，具体说明要怎么改；没有问题时返回空列表。"""

_CITE = re.compile(r"\[E(\d+)\]")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def check_draft(draft: EightD, evidence_text: str, evidence_ids: set[int]) -> list[str]:
    """The evaluator's checks done in code."""
    issues = []
    for key in SECTIONS:
        text = getattr(draft, key).strip()
        if len(text) < 6:
            issues.append(f"{TITLES[key]} 内容缺失或过短")
        cites = {int(n) for n in _CITE.findall(text)}
        if key in MUST_CITE and not cites:
            issues.append(f"{TITLES[key]} 没有引用资料，请用 [E编号] 标注依据")
        if bad := sorted(cites - evidence_ids):
            issues.append(f"{TITLES[key]} 引用了不存在的资料 {', '.join(f'E{n}' for n in bad)}")
        plain = _CITE.sub("", text)
        for number in dict.fromkeys(_NUMBER.findall(plain)):
            if (len(number) >= 2 or "." in number) and number not in evidence_text:
                issues.append(f"{TITLES[key]} 中的数字 {number} 在资料中找不到")
    return issues


def eight_d_draft(ctx: StepContext, inputs: dict) -> dict:
    issue, part = inputs["issue"].strip(), inputs.get("part_no", "").strip()
    max_rounds = int(inputs.get("max_rounds", 3))

    ctx.progress("检索资料")
    # One search per kind of evidence the sections need; the issue text alone mostly finds the problem description.
    queries = [issue, f"{issue} 根本原因", f"{issue} 纠正措施 预防措施", f"{issue} 临时措施 团队"]
    queries += [f"{part} 工艺参数"] if part else []
    results = ctx.tools([("search_knowledge", {"query": q}) for q in queries])
    evidence, seen = [], set()
    for r in results:
        for h in parse_hits(r.text):
            if (h["source"], h["content"]) not in seen:
                seen.add((h["source"], h["content"]))
                evidence.append(h)
    if not evidence:
        return {"reply": "没有找到与该问题相关、且你有权查看的资料，无法起草 8D 报告。", "passed": False, "rounds": 0}
    evidence_text = "\n\n".join(f"[E{i}] 出处：{h['source']}\n{h['content']}" for i, h in enumerate(evidence, 1))
    evidence_ids = set(range(1, len(evidence) + 1))
    wrapped, _ = wrap_untrusted("search_knowledge", evidence_text)

    history: list[list[str]] = []
    draft: EightD | None = None
    feedback = ""
    for round_no in range(1, max_rounds + 1):
        ctx.progress(f"起草第 {round_no} 版")
        previous = f"\n\n上一版草稿：\n{draft.model_dump_json()}\n\n需要修改的问题：\n{feedback}" if draft else ""
        draft = ctx.llm(GENERATOR, f"问题：{issue}\n\n资料：\n{wrapped}{previous}", schema=EightD)
        ctx.progress(f"审核第 {round_no} 版")
        issues = check_draft(draft, evidence_text, evidence_ids)
        review: Review = ctx.llm(REVIEWER, f"资料：\n{wrapped}\n\n草稿：\n{draft.model_dump_json()}", schema=Review)
        issues += review.issues
        history.append(issues)
        if not issues:
            break
        feedback = "\n".join(f"- {x}" for x in issues)

    passed = not history[-1]
    lines = [f"**8D 报告草稿**（{len(history)} 轮，{'审核通过' if passed else '仍有问题，需人工修改'}）", ""]
    lines += [f"**{TITLES[k]}**：{getattr(draft, k)}" for k in SECTIONS]
    if not passed:
        lines += ["", "**未解决的问题**："] + [f"- {x}" for x in history[-1]]
    lines += ["", "**资料**："] + [f"[E{i}] {h['source']}" for i, h in enumerate(evidence, 1)]
    return {"reply": "\n".join(lines), "draft": draft.model_dump(), "passed": passed,
            "rounds": len(history), "issues_per_round": history}


def build_quality_workflows(kb: KnowledgeBase) -> dict[str, Workflow]:
    search = make_search_tool(kb, k=5)
    return {
        "quality-analysis": Workflow("quality-analysis", quality_analysis, [search],
                                     description="质量问题分析：拆解、并行检索、汇总", data_class="confidential"),
        "8d-draft": Workflow("8d-draft", eight_d_draft, [search],
                             description="8D 报告草稿：起草、审核、修改", data_class="confidential"),
    }
