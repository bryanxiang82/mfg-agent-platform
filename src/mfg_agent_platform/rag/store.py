"""Knowledge base: incremental ingest, access control and hybrid retrieval.

Storage is one SQLite file per knowledge base: documents, chunks and their
embeddings (float32 blobs). Search runs in memory with numpy, which is fast
enough for tens of thousands of chunks; a pgvector or Milvus backend replaces
this class's storage, not its interface.

Access control is applied before ranking: chunks the principal may not read
are removed from the candidate set, so they can never reach the model, the
re-ranker or a citation. Which groups may read a document comes from
`_access.json` in the documents folder:

  {"default_groups": [],
   "rules": [{"pattern": "quality/*", "groups": ["quality"]}, ...]}

The first matching rule wins; no groups means every signed-in user. In
production the same metadata would come from the document management system.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import logging
import os
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from ..identity import Principal
from .documents import Chunk, chunk_blocks, parse, supported_suffixes
from .embeddings import Embedder
from .rerank import Reranker
from .text import BM25, reciprocal_rank_fusion, tokenize

logger = logging.getLogger(__name__)

Mode = Literal["vector", "bm25", "hybrid"]
ACCESS_FILE = "_access.json"
ANONYMOUS = Principal("anonymous")
# Bump when parsing or chunking changes, so existing indexes are rebuilt.
CHUNKER_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS documents (
    source TEXT PRIMARY KEY, hash TEXT NOT NULL, title TEXT NOT NULL,
    groups TEXT NOT NULL, chunks INTEGER NOT NULL, ingested_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY, source TEXT NOT NULL, ord INTEGER NOT NULL,
    section TEXT NOT NULL, page INTEGER, title TEXT NOT NULL, content TEXT NOT NULL,
    groups TEXT NOT NULL, embedding BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_source ON chunks (source);
"""


@dataclass
class Hit:
    chunk: Chunk
    score: float


@dataclass
class AccessRules:
    rules: list[tuple[str, tuple[str, ...]]]
    default_groups: tuple[str, ...] = ()

    @classmethod
    def load(cls, docs_dir: Path) -> AccessRules:
        path = docs_dir / ACCESS_FILE
        if not path.exists():
            return cls([])
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            [(r["pattern"], tuple(sorted(r.get("groups", [])))) for r in data.get("rules", [])],
            tuple(sorted(data.get("default_groups", []))),
        )

    def groups_for(self, source: str) -> tuple[str, ...]:
        for pattern, groups in self.rules:
            if fnmatch.fnmatch(source, pattern):
                return groups
        return self.default_groups


class KnowledgeBase:
    def __init__(
        self,
        path: str,
        embedder: Embedder,
        *,
        reranker: Reranker | None = None,
        chunk_size: int = 800,
        chunk_overlap: int = 100,
        candidates: int = 30,
        rerank_candidates: int = 12,
    ):
        if path != ":memory:":
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.executescript(_SCHEMA)
        self._lock = threading.RLock()
        self.embedder = embedder
        self.reranker = reranker
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.candidates = candidates
        self.rerank_candidates = rerank_candidates
        if self._meta("settings") != self._settings():
            self._clear()
        self._load_index()

    # ---- settings ----------------------------------------------------------

    def _settings(self) -> str:
        """An index built with other settings or another embedding model is rebuilt."""
        return json.dumps({"chunker": CHUNKER_VERSION, "size": self.chunk_size,
                           "overlap": self.chunk_overlap, "embedder": self.embedder.model_id})

    def _meta(self, key: str) -> str | None:
        row = self._db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def _clear(self) -> None:
        with self._lock:
            self._db.execute("DELETE FROM chunks")
            self._db.execute("DELETE FROM documents")
            self._db.execute("INSERT OR REPLACE INTO meta VALUES ('settings', ?)", (self._settings(),))

    # ---- ingest ------------------------------------------------------------

    def ingest_dir(self, docs_dir: str | Path) -> dict[str, int]:
        """Index new and changed files; drop deleted ones. Returns counts."""
        root = Path(docs_dir)
        if not root.is_dir():
            raise FileNotFoundError(f"documents folder not found: {root.resolve()}")
        access = AccessRules.load(root)
        suffixes = supported_suffixes()
        files = {
            p.relative_to(root).as_posix(): p
            for p in sorted(root.rglob("*"))
            if p.is_file() and p.suffix.lower() in suffixes
            and not any(part.startswith((".", "~$")) for part in p.relative_to(root).parts)
        }
        known = dict(self._db.execute("SELECT source, hash FROM documents").fetchall())
        stats = {"files": len(files), "added": 0, "updated": 0, "removed": 0, "unchanged": 0, "failed": 0}

        for source in set(known) - set(files):
            self._delete(source)
            stats["removed"] += 1
        for source, path in files.items():
            groups = access.groups_for(source)
            digest = hashlib.sha256(path.read_bytes() + json.dumps(groups).encode()).hexdigest()
            if known.get(source) == digest:
                stats["unchanged"] += 1
                continue
            try:
                self.add_document(source, path, groups, digest)
            except Exception:
                logger.exception("failed to ingest %s", source)
                stats["failed"] += 1
                continue
            stats["updated" if source in known else "added"] += 1

        self._load_index()
        stats["chunks"] = len(self._ids)
        logger.info("ingest %s: %s", root, stats)
        return stats

    def add_document(self, source: str, path: Path, groups: tuple[str, ...] = (), digest: str = "") -> int:
        """Parse, chunk, embed and store one document, replacing any earlier version.
        Call refresh() afterwards (ingest_dir does) to make it searchable."""
        chunks = chunk_blocks(parse(path), source, self.chunk_size, self.chunk_overlap,
                              title=path.stem, groups=groups)
        vectors = self.embedder.embed_documents([c.index_text for c in chunks])
        with self._lock:
            self._db.execute("BEGIN")
            try:
                self._db.execute("DELETE FROM chunks WHERE source = ?", (source,))
                self._db.executemany(
                    "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [(c.id, c.source, n, c.section, c.page, c.title, c.content, json.dumps(list(c.groups)),
                      vectors[n].astype(np.float32).tobytes()) for n, c in enumerate(chunks)],
                )
                self._db.execute(
                    "INSERT OR REPLACE INTO documents VALUES (?, ?, ?, ?, ?, ?)",
                    (source, digest, path.stem, json.dumps(list(groups)), len(chunks), time.time()),
                )
                self._db.execute("COMMIT")
            except Exception:
                self._db.execute("ROLLBACK")
                raise
        return len(chunks)

    def _delete(self, source: str) -> None:
        with self._lock:
            self._db.execute("DELETE FROM chunks WHERE source = ?", (source,))
            self._db.execute("DELETE FROM documents WHERE source = ?", (source,))

    def refresh(self) -> None:
        self._load_index()

    def _load_index(self) -> None:
        rows = self._db.execute(
            "SELECT id, source, section, page, title, content, groups, embedding FROM chunks ORDER BY source, ord"
        ).fetchall()
        chunks = [Chunk(r[0], r[1], r[5], r[2], r[3], r[4], tuple(json.loads(r[6]))) for r in rows]
        matrix = np.vstack([np.frombuffer(r[7], dtype=np.float32) for r in rows]) if rows else None
        bm25 = BM25([tokenize(c.index_text) for c in chunks])
        with self._lock:
            self._ids = [c.id for c in chunks]
            self._chunks = chunks
            self._groups = [frozenset(c.groups) for c in chunks]
            self._matrix = matrix
            self._bm25 = bm25

    # ---- retrieval ---------------------------------------------------------

    def retrieve(self, query: str, principal: Principal | None = None, k: int = 5,
                 mode: Mode = "hybrid", rerank: bool | None = None) -> list[Hit]:
        principal = principal or ANONYMOUS
        with self._lock:
            chunks, groups, matrix, bm25 = self._chunks, self._groups, self._matrix, self._bm25
        allowed = np.array([principal.can_access(g) for g in groups], dtype=bool)
        if not allowed.any() or not query.strip():
            return []

        rankings: list[list[int]] = []
        scores: dict[int, float] = {}
        if mode in ("vector", "hybrid") and matrix is not None:
            sims = matrix @ self.embedder.embed_query(query)
            sims[~allowed] = -np.inf
            top = [int(i) for i in np.argsort(-sims)[: self.candidates] if allowed[i]]
            rankings.append(top)
            scores.update({i: float(sims[i]) for i in top})
        if mode in ("bm25", "hybrid"):
            kw = np.asarray(bm25.scores(tokenize(query)))
            kw[~allowed] = 0
            top = [int(i) for i in np.argsort(-kw)[: self.candidates] if kw[i] > 0]
            rankings.append(top)
            if mode == "bm25":
                scores.update({i: float(kw[i]) for i in top})
        ranked = rankings[0] if len(rankings) == 1 else [
            int(i) for i in reciprocal_rank_fusion([[str(i) for i in r] for r in rankings])
        ]

        use_reranker = self.reranker is not None if rerank is None else rerank and self.reranker is not None
        if use_reranker and len(ranked) > 1:
            head = ranked[: self.rerank_candidates]
            order = self.reranker(query, [chunks[i].index_text for i in head])
            ranked = [head[i] for i in order] + ranked[self.rerank_candidates:]
        return [Hit(chunks[i], scores.get(i, 0.0)) for i in ranked[:k]]

    # ---- status ------------------------------------------------------------

    def documents(self) -> list[dict]:
        rows = self._db.execute(
            "SELECT source, title, groups, chunks, ingested_at FROM documents ORDER BY source"
        ).fetchall()
        return [{"source": s, "title": t, "groups": json.loads(g), "chunks": n, "ingested_at": ts}
                for s, t, g, n, ts in rows]

    def chunks(self) -> list[Chunk]:
        with self._lock:
            return list(self._chunks)
