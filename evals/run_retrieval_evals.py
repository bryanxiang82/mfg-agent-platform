"""Retrieval evaluation: does search find the passage that answers the question,
and does it keep restricted documents away from people without access?

python -m evals.run_retrieval_evals [--llm-rerank]

Each case names the source file(s) and a phrase the right chunk contains. Per mode:

  hit@1   the first result is a hit
  hit@5   a hit is in the first 5 results (what the agent sees)
  MRR     mean of 1/rank of the first hit within the top 10
  leaks   restricted chunks returned to users without access (must be 0)

The knowledge base is built from kb/ with the configured embedding model.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from mfg_agent_platform.config import get_settings
from mfg_agent_platform.identity import Principal
from mfg_agent_platform.models import ModelGateway
from mfg_agent_platform.rag import HttpReranker, KnowledgeBase, LlmReranker, OpenAICompatibleEmbedder

ROOT = Path(__file__).resolve().parent.parent
CASES = ROOT / "evals" / "retrieval_cases.json"
DEPTH = 10


def is_hit(chunk, case) -> bool:
    sources = case["source"] if isinstance(case["source"], list) else [case["source"]]
    return chunk.source in sources and case["text"].lower() in chunk.index_text.lower()


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llm-rerank", action="store_true", help="add a mode re-ranked by the chat model")
    args = parser.parse_args()

    settings = get_settings()
    embedder = OpenAICompatibleEmbedder(settings.embeddings)
    kb = KnowledgeBase(settings.knowledge_db("eval"), embedder)
    started = time.perf_counter()
    stats = kb.ingest_dir(ROOT / "kb")
    print(f"embeddings: {settings.embeddings.model}  ingest: {stats}  ({time.perf_counter() - started:.1f} s)")

    spec = json.loads(CASES.read_text(encoding="utf-8"))
    cases, access_cases = spec["cases"], spec["access_cases"]
    default = frozenset(spec["default_groups"])
    broken = [c["id"] for c in cases if not any(is_hit(ch, c) for ch in kb.chunks())]
    if broken:
        sys.exit(f"these cases have no matching chunk in the index: {broken}")

    modes: dict[str, dict] = {
        "vector": {"mode": "vector", "rerank": False},
        "bm25": {"mode": "bm25", "rerank": False},
        "hybrid": {"mode": "hybrid", "rerank": False},
    }
    rerankers = {}
    if settings.reranker:
        rerankers["+rerank"] = HttpReranker(settings.reranker.base_url, settings.reranker.model,
                                            settings.reranker.api_key)
    if args.llm_rerank:
        rerankers["+llm-rerank"] = LlmReranker(ModelGateway(settings).chat_model())
    for name in rerankers:
        modes[name] = {"mode": "hybrid", "rerank": True}

    ranks: dict[str, dict[str, int | None]] = {m: {} for m in modes}
    leaks: dict[str, int] = {m: 0 for m in modes}
    seconds: dict[str, float] = {}
    for name, opts in modes.items():
        kb.reranker = rerankers.get(name)
        t0 = time.perf_counter()
        for case in cases:
            principal = Principal("eval", frozenset(case.get("groups", default)))
            hits = kb.retrieve(case["question"], principal, k=DEPTH, **opts)
            ranks[name][case["id"]] = next((r for r, h in enumerate(hits, 1) if is_hit(h.chunk, case)), None)
        seconds[name] = (time.perf_counter() - t0) / len(cases)
        for case in access_cases:
            principal = Principal("eval", frozenset(case["groups"]))
            hits = kb.retrieve(case["question"], principal, k=DEPTH, **opts)
            leaks[name] += sum(h.chunk.source.startswith(tuple(case["forbidden"])) for h in hits)

    col = 12
    print(f"\n{'case':<22}" + "".join(f"{m:>{col}}" for m in modes))
    for case in cases:
        print(f"{case['id']:<22}" + "".join(f"{(ranks[m][case['id']] or '-'):>{col}}" for m in modes))
    summary = {}
    for m in modes:
        found = list(ranks[m].values())
        summary[m] = {
            "hit@1": sum(r == 1 for r in found) / len(found),
            "hit@5": sum(r is not None and r <= 5 for r in found) / len(found),
            "mrr": sum(1 / r for r in found if r) / len(found),
            "leaks": leaks[m],
            "sec/query": seconds[m],
        }
    print()
    for metric in ("hit@1", "hit@5", "mrr", "sec/query"):
        print(f"{metric:<22}" + "".join(f"{summary[m][metric]:>{col}.2f}" for m in modes))
    print(f"{'leaks':<22}" + "".join(f"{summary[m]['leaks']:>{col}}" for m in modes))
    print(f"\nRanks show where the first correct passage appeared (- = not in top {DEPTH}).")

    out = Path(settings.data_dir) / "retrieval_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"embeddings": settings.embeddings.model, "summary": summary, "ranks": ranks},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    return 1 if any(leaks.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
