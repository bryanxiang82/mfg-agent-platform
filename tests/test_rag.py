from __future__ import annotations

import json
import zlib
from pathlib import Path

import httpx
import numpy as np
import pytest
from langchain_core.messages import ToolMessage

from mfg_agent_platform.identity import Principal
from mfg_agent_platform.rag import HttpReranker, KnowledgeBase, LlmReranker, make_search_tool
from mfg_agent_platform.rag.documents import chunk_blocks, parse
from mfg_agent_platform.rag.text import reciprocal_rank_fusion, tokenize

from conftest import ScriptedChatModel, call, drain, make_runtime, say


class HashEmbedder:
    """Bag of tokens hashed into a fixed-size vector: similar wording, similar vectors."""

    model_id = "hash-64"

    def __init__(self):
        self.calls = 0

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(64, dtype=np.float32)
        for tok in tokenize(text):
            v[zlib.crc32(tok.encode()) % 64] += 1
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_documents(self, texts):
        self.calls += 1
        return np.vstack([self._vec(t) for t in texts]) if texts else np.zeros((0, 64), np.float32)

    def embed_query(self, text):
        return self._vec(text)


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def docs(tmp_path) -> Path:
    root = tmp_path / "kb"
    write(root / "manual.md", "# 维修手册\n\n## 主轴过热\n\n报警 AL-2041 表示主轴温度超过 65 °C，"
          "先检查冷水机流量，正常不低于 8 L/min。\n\n## 换刀故障\n\n报警 AL-3105 表示刀库换刀超时，检查气压。\n")
    write(root / "quality/8d.md", "# 8D 报告 QR-2026-031\n\n根本原因：回火炉热电偶漂移，实际炉温偏高 50 °C。\n")
    write(root / "process/params.csv", "零件号,材料,回火温度\nGS-2201,20CrMnTi,180 °C\nGS-2205,42CrMo,560 °C\n")
    write(root / "_access.json", json.dumps({"rules": [
        {"pattern": "quality/*", "groups": ["quality"]},
        {"pattern": "process/*", "groups": ["engineering", "quality"]},
    ]}))
    return root


@pytest.fixture
def kb(tmp_path, docs) -> KnowledgeBase:
    base = KnowledgeBase(str(tmp_path / "kb.db"), HashEmbedder(), chunk_size=200)
    base.ingest_dir(docs)
    return base


QUALITY = Principal("q", frozenset({"quality"}))
ENGINEER = Principal("e", frozenset({"engineering"}))
OPERATOR = Principal("o", frozenset({"production"}))


# ---- text ------------------------------------------------------------------

def test_tokenize_chinese_bigrams_and_identifiers():
    tokens = tokenize("ＣＮＣ－０２主轴过热，报警 AL-2041")
    assert "cnc-02" in tokens and "cnc" in tokens and "02" in tokens
    assert {"主轴", "轴过", "过热"} <= set(tokens)
    assert "al-2041" in tokens and "2041" in tokens


def test_rank_fusion_rewards_agreement():
    assert reciprocal_rank_fusion([["a", "b", "c"], ["b", "c", "a"]])[0] == "b"


# ---- parsing and chunking --------------------------------------------------

def test_markdown_sections_and_tables_keep_their_header(tmp_path):
    rows = "\n".join(f"| AL-{i} | 报警说明 {i} 号，内容较长需要单独检查 |" for i in range(30))
    path = write(tmp_path / "m.md", f"# 手册\n\n## 报警表\n\n| 代码 | 含义 |\n|---|---|\n{rows}\n")
    chunks = chunk_blocks(parse(path), "m.md", size=300)
    assert len(chunks) > 1
    for c in chunks:
        assert c.section == "手册 > 报警表"
        assert c.content.startswith("| 代码 | 含义 |\n|---|---|")
    contents = "\n".join(c.content for c in chunks)
    assert all(f"AL-{i} " in contents for i in range(30))


def test_csv_rows_become_column_value_chunks(docs):
    chunks = chunk_blocks(parse(docs / "process/params.csv"), "params.csv")
    assert [c.content for c in chunks] == [
        "零件号: GS-2201；材料: 20CrMnTi；回火温度: 180 °C",
        "零件号: GS-2205；材料: 42CrMo；回火温度: 560 °C",
    ]
    assert chunks[1].section == "第 3 行"


def test_long_paragraphs_split_on_sentences(tmp_path):
    text = "。".join(f"第{i}条规定内容需要认真执行" for i in range(40)) + "。"
    chunks = chunk_blocks(parse(write(tmp_path / "t.txt", text)), "t.txt", size=120, overlap=20)
    assert len(chunks) > 3 and all(len(c.content) <= 150 for c in chunks)


def test_xlsx_and_docx(tmp_path):
    from docx import Document
    from openpyxl import Workbook

    wb = Workbook()
    wb.active.title = "保养"
    wb.active.append(["设备", "周期"])
    wb.active.append(["空压机排水", "每班"])
    wb.save(tmp_path / "p.xlsx")
    rows = chunk_blocks(parse(tmp_path / "p.xlsx"), "p.xlsx")
    assert rows[0].content == "设备: 空压机排水；周期: 每班" and rows[0].section == "保养 > 第 2 行"

    doc = Document()
    doc.add_heading("焊接规程", level=1)
    doc.add_heading("预热", level=2)
    doc.add_paragraph("板厚超过 12 mm 时，焊前预热至 80–100 °C，层间温度不超过 250 °C。")
    table = doc.add_table(rows=2, cols=2)
    table.rows[0].cells[0].text, table.rows[0].cells[1].text = "焊道", "电流"
    table.rows[1].cells[0].text, table.rows[1].cells[1].text = "打底焊", "160–180 A"
    doc.save(tmp_path / "w.docx")
    chunks = chunk_blocks(parse(tmp_path / "w.docx"), "w.docx")
    assert chunks[0].section == "焊接规程 > 预热" and "80–100 °C" in chunks[0].content
    assert "| 打底焊 | 160–180 A |" in chunks[0].content


# ---- knowledge base --------------------------------------------------------

@pytest.mark.parametrize("mode", ["vector", "bm25", "hybrid"])
def test_retrieval_finds_the_answer(kb, mode):
    hits = kb.retrieve("AL-2041 主轴温度", ENGINEER, k=1, mode=mode)
    assert "AL-2041" in hits[0].chunk.content
    assert hits[0].chunk.citation() == "manual.md — 维修手册 > 主轴过热"


def test_access_control_filters_before_ranking(kb):
    sources = lambda p: {h.chunk.source for h in kb.retrieve("QR-2026-031 回火 热电偶 GS-2205", p, k=10)}
    assert "quality/8d.md" in sources(QUALITY) and "process/params.csv" in sources(QUALITY)
    assert sources(ENGINEER) & {"quality/8d.md"} == set()
    assert "process/params.csv" in sources(ENGINEER)
    assert sources(OPERATOR) <= {"manual.md"}
    assert all(not h.chunk.groups for h in kb.retrieve("回火 热电偶", None, k=10))


def test_reranker_never_sees_restricted_chunks(kb):
    seen: list[str] = []

    def reranker(query, passages):
        seen.extend(passages)
        return list(range(len(passages)))

    kb.reranker = reranker
    kb.retrieve("QR-2026-031 热电偶", OPERATOR, k=5)
    assert seen and not any("热电偶" in p for p in seen)


def test_ingest_is_incremental(kb, docs):
    embedder = kb.embedder
    calls = embedder.calls
    assert kb.ingest_dir(docs)["unchanged"] == 3 and embedder.calls == calls

    write(docs / "manual.md", "# 维修手册\n\n## 主轴过热\n\n报警 AL-2041：主轴温度超过 70 °C，检查冷水机。\n")
    (docs / "process/params.csv").unlink()
    stats = kb.ingest_dir(docs)
    assert (stats["updated"], stats["removed"], stats["unchanged"]) == (1, 1, 1)
    assert "70 °C" in kb.retrieve("AL-2041", QUALITY, k=1)[0].chunk.content
    assert not any(c.source == "process/params.csv" for c in kb.chunks())


def test_access_rule_change_reindexes(kb, docs, tmp_path):
    write(docs / "_access.json", json.dumps({"rules": []}))
    assert kb.ingest_dir(docs)["updated"] == 2
    assert any(h.chunk.source == "quality/8d.md" for h in kb.retrieve("热电偶", OPERATOR, k=5))


def test_index_survives_restart(tmp_path, kb):
    reopened = KnowledgeBase(str(tmp_path / "kb.db"), HashEmbedder(), chunk_size=200)
    assert reopened.retrieve("AL-3105 换刀", ENGINEER, k=1)[0].chunk.section == "维修手册 > 换刀故障"


def test_changed_embedding_model_rebuilds(tmp_path, kb):
    other = HashEmbedder()
    other.model_id = "hash-64-v2"
    assert KnowledgeBase(str(tmp_path / "kb.db"), other, chunk_size=200).chunks() == []


def test_failed_file_does_not_stop_ingest(tmp_path, docs):
    (docs / "broken.pdf").write_bytes(b"not a pdf")
    base = KnowledgeBase(str(tmp_path / "x.db"), HashEmbedder())
    stats = base.ingest_dir(docs)
    assert stats["failed"] == 1 and stats["added"] == 3


# ---- rerankers -------------------------------------------------------------

def test_http_reranker_uses_the_cohere_format():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert request.url.path == "/v1/rerank" and body["model"] == "bge-reranker-v2-m3"
        return httpx.Response(200, json={"results": [
            {"index": 2, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.4},
        ]})

    rerank = HttpReranker("http://vllm/v1", "bge-reranker-v2-m3", transport=httpx.MockTransport(handler))
    assert rerank("q", ["a", "b", "c"]) == [2, 0, 1]


def test_llm_reranker_parses_numbers_and_fills_gaps():
    llm = ScriptedChatModel(responses=[say("3, 1, 3, 9")])
    assert LlmReranker(llm)("q", ["a", "b", "c"]) == [2, 0, 1]


# ---- the search tool in an agent -------------------------------------------

def test_search_tool_uses_the_callers_groups(kb):
    tool = make_search_tool(kb)
    assert set(tool.schema()["function"]["parameters"]["properties"]) == {"query"}

    def ask(principal):
        runtime, _ = make_runtime([tool], [call("search_knowledge", {"query": "QR-2026-031 热电偶"}), say("ok")])
        drain(runtime.run("t", "8D 报告的根本原因？", principal))
        return [m.content for m in runtime.messages("t") if isinstance(m, ToolMessage)][0]

    assert "热电偶漂移" in ask(QUALITY) and "quality/8d.md" in ask(QUALITY)
    assert "热电偶漂移" not in ask(OPERATOR)


def test_model_cannot_pass_a_principal(kb):
    tool = make_search_tool(kb)
    forged = {"query": "QR-2026-031 热电偶", "principal": {"user_id": "x", "groups": ["quality"]}}
    runtime, _ = make_runtime([tool], [call("search_knowledge", forged), say("ok")])
    drain(runtime.run("t", "go", OPERATOR))
    result = [m.content for m in runtime.messages("t") if isinstance(m, ToolMessage)][0]
    assert "热电偶漂移" not in result
