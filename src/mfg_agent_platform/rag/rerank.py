"""Re-rankers: reorder the top candidates by how well each answers the question.

A reranker takes (query, passages) and returns passage indexes, best first.

  HttpReranker  a cross-encoder such as bge-reranker-v2-m3 behind the
                Cohere-style /rerank API (vLLM, LiteLLM, Xinference)
  LlmReranker   asks a chat model to order the passages; slower and less
                precise, but needs no extra model deployment
"""

from __future__ import annotations

import re
from typing import Protocol

import httpx
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage


class Reranker(Protocol):
    def __call__(self, query: str, passages: list[str]) -> list[int]: ...


def _complete(order: list[int], n: int) -> list[int]:
    seen: list[int] = []
    for i in order:
        if 0 <= i < n and i not in seen:
            seen.append(i)
    return seen + [i for i in range(n) if i not in seen]


class HttpReranker:
    def __init__(self, base_url: str, model: str, api_key: str = "", timeout_s: float = 30.0,
                 transport: httpx.BaseTransport | None = None):
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.model = model
        self._client = httpx.Client(base_url=base_url.rstrip("/"), headers=headers, timeout=timeout_s,
                                    transport=transport)

    def __call__(self, query: str, passages: list[str]) -> list[int]:
        response = self._client.post("/rerank", json={"model": self.model, "query": query, "documents": passages})
        response.raise_for_status()
        results = sorted(response.json()["results"], key=lambda r: r["relevance_score"], reverse=True)
        return _complete([r["index"] for r in results], len(passages))


RERANK_PROMPT = (
    "You rank search results. Given a question and numbered passages, reply with "
    "the passage numbers ordered from most to least useful for answering the "
    "question, comma-separated, for example: 3,1,2. Reply with numbers only."
)


class LlmReranker:
    def __init__(self, llm: BaseChatModel, max_chars: int = 600):
        self.llm = llm
        self.max_chars = max_chars

    def __call__(self, query: str, passages: list[str]) -> list[int]:
        listing = "\n\n".join(f"[{n}] {p[:self.max_chars]}" for n, p in enumerate(passages, 1))
        reply = self.llm.invoke([
            SystemMessage(RERANK_PROMPT),
            HumanMessage(f"Question: {query}\n\nPassages:\n{listing}"),
        ])
        text = reply.content if isinstance(reply.content, str) else ""
        return _complete([int(m) - 1 for m in re.findall(r"\d+", text)], len(passages))
