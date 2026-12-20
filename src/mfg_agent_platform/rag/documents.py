"""Parsing and chunking.

A parser turns a file into Blocks: paragraphs or tables, each with its
heading path and page. Chunking then packs blocks into chunks of about
chunk_size characters without crossing sections, and never cuts a table row:

  Markdown, Word  split by headings; large tables split by rows, each piece
                  repeating the header
  PDF             one section per page (layout-aware parsers such as Docling
                  can be registered for scanned or complex PDFs)
  Excel, CSV      one chunk per row, written as "column: value" pairs, so a
                  question about one part number or parameter finds its row

Parsers are looked up by file suffix; register_parser() adds or replaces one.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal

# Pieces shorter than this (a lone title, a page number) carry no answer but
# can outrank real passages on keyword overlap.
MIN_CHUNK_CHARS = 20


@dataclass
class Block:
    text: str
    section: str = ""
    page: int | None = None
    kind: Literal["text", "table", "row"] = "text"
    # For tables: the header lines repeated in every piece.
    header: str = ""


@dataclass
class Chunk:
    id: str
    source: str
    content: str
    section: str = ""
    page: int | None = None
    title: str = ""
    groups: tuple[str, ...] = field(default_factory=tuple)

    @property
    def index_text(self) -> str:
        """What gets embedded and keyword-scored: the title and section path add
        context that a chunk cut from the middle of a document would lack."""
        return "\n".join(p for p in (self.title, self.section, self.content) if p)

    def citation(self) -> str:
        parts = [self.source]
        if self.section:
            parts.append(self.section)
        if self.page:
            parts.append(f"第 {self.page} 页")
        return " — ".join(parts)


Parser = Callable[[Path], list[Block]]
_PARSERS: dict[str, Parser] = {}


def register_parser(suffixes: list[str], parser: Parser) -> None:
    for s in suffixes:
        _PARSERS[s.lower()] = parser


def supported_suffixes() -> set[str]:
    return set(_PARSERS)


def parse(path: Path) -> list[Block]:
    parser = _PARSERS.get(path.suffix.lower())
    if parser is None:
        raise ValueError(f"no parser for {path.suffix!r} files")
    return parser(path)


# ---- parsers ---------------------------------------------------------------

_HEADING = re.compile(r"^(#{1,4})\s+(.*?)\s*#*\s*$")
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)


def _paragraph_blocks(lines: list[str], section: str, page: int | None = None) -> list[Block]:
    """Group lines into paragraphs and tables (runs of lines starting with '|')."""
    blocks: list[Block] = []
    buf: list[str] = []
    in_table = False

    def flush() -> None:
        nonlocal buf
        text = "\n".join(buf).strip()
        if text:
            if in_table:
                rows = text.splitlines()
                has_rule = len(rows) > 1 and set(rows[1].replace("|", "").strip()) <= set("-: ")
                header = "\n".join(rows[:2]) if has_rule else rows[0]
                blocks.append(Block(text, section, page, "table", header))
            else:
                blocks.append(Block(text, section, page))
        buf = []

    for line in lines:
        is_table = line.lstrip().startswith("|")
        if not line.strip() or is_table != in_table:
            flush()
            in_table = is_table
        if line.strip():
            buf.append(line)
    flush()
    return blocks


def parse_markdown(path: Path) -> list[Block]:
    text = _HTML_COMMENT.sub("", path.read_text(encoding="utf-8-sig"))
    blocks: list[Block] = []
    headings: list[str] = []
    lines: list[str] = []
    for line in text.splitlines():
        m = _HEADING.match(line)
        if m:
            blocks += _paragraph_blocks(lines, " > ".join(headings))
            lines = []
            level = len(m.group(1))
            headings = headings[: level - 1] + [m.group(2)]
        else:
            lines.append(line)
    blocks += _paragraph_blocks(lines, " > ".join(headings))
    return blocks


def parse_text(path: Path) -> list[Block]:
    return _paragraph_blocks(path.read_text(encoding="utf-8-sig", errors="replace").splitlines(), "")


def parse_pdf(path: Path) -> list[Block]:
    from pypdf import PdfReader

    blocks: list[Block] = []
    for n, page in enumerate(PdfReader(str(path)).pages, start=1):
        blocks += _paragraph_blocks((page.extract_text() or "").splitlines(), "", n)
    return blocks


def _row_blocks(rows: list[list[str]], section: str) -> list[Block]:
    rows = [[(c or "").strip() for c in r] for r in rows if any((c or "").strip() for c in r)]
    if len(rows) < 2:
        return []
    header = rows[0]
    blocks = []
    for n, row in enumerate(rows[1:], start=2):
        pairs = [f"{h or f'列{i + 1}'}: {v}" for i, (h, v) in enumerate(zip(header, row)) if v]
        blocks.append(Block("；".join(pairs), f"{section} > 第 {n} 行" if section else f"第 {n} 行", kind="row"))
    return blocks


def parse_csv(path: Path) -> list[Block]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return _row_blocks(list(csv.reader(f)), "")


def parse_xlsx(path: Path) -> list[Block]:
    from openpyxl import load_workbook

    wb = load_workbook(path, read_only=True, data_only=True)
    blocks: list[Block] = []
    for ws in wb.worksheets:
        rows = [["" if v is None else str(v) for v in r] for r in ws.iter_rows(values_only=True)]
        blocks += _row_blocks(rows, ws.title)
    wb.close()
    return blocks


def parse_docx(path: Path) -> list[Block]:
    from docx import Document as DocxDocument

    doc = DocxDocument(str(path))
    blocks: list[Block] = []
    headings: list[str] = []
    paragraphs: list[str] = []

    def flush() -> None:
        if paragraphs:
            blocks.extend(_paragraph_blocks(paragraphs + [""], " > ".join(headings)))
            paragraphs.clear()

    body = doc.element.body
    tables = {t._tbl: t for t in doc.tables}
    paras = {p._p: p for p in doc.paragraphs}
    for el in body.iterchildren():
        if el in paras:
            p = paras[el]
            style = (p.style.name or "") if p.style is not None else ""
            m = re.match(r"(?:Heading|标题)\s*(\d)", style)
            if m and p.text.strip():
                flush()
                level = int(m.group(1))
                headings = headings[: level - 1] + [p.text.strip()]
            elif p.text.strip():
                paragraphs.append(p.text)
                paragraphs.append("")
        elif el in tables:
            flush()
            rows = [[c.text.strip() for c in r.cells] for r in tables[el].rows]
            if rows:
                lines = ["| " + " | ".join(r) + " |" for r in rows]
                lines.insert(1, "|" + "---|" * len(rows[0]))
                blocks.append(Block("\n".join(lines), " > ".join(headings), kind="table",
                                    header="\n".join(lines[:2])))
    flush()
    return blocks


register_parser([".md", ".markdown"], parse_markdown)
register_parser([".txt"], parse_text)
register_parser([".pdf"], parse_pdf)
register_parser([".csv"], parse_csv)
register_parser([".xlsx"], parse_xlsx)
register_parser([".docx"], parse_docx)


# ---- chunking --------------------------------------------------------------

_SENTENCE_END = re.compile(r"(?<=[。！？；.!?;])\s*|\n")


def _split_long_text(text: str, size: int, overlap: int) -> list[str]:
    sentences = [s for s in _SENTENCE_END.split(text) if s and s.strip()]
    pieces: list[str] = []
    current = ""
    for s in sentences:
        while len(s) > size:  # one sentence longer than a chunk
            if current:
                pieces.append(current)
                current = ""
            pieces.append(s[:size])
            s = s[size - overlap:]
        if current and len(current) + len(s) + 1 > size:
            pieces.append(current)
            current = current[-overlap:] if overlap else ""
        current = f"{current}\n{s}" if current else s
    if current:
        pieces.append(current)
    return pieces


def _split_table(block: Block, size: int) -> list[str]:
    rows = block.text.splitlines()[len(block.header.splitlines()):]
    pieces: list[str] = []
    current: list[str] = []
    for row in rows:
        if current and len(block.header) + sum(len(r) + 1 for r in current) + len(row) > size:
            pieces.append("\n".join([block.header, *current]))
            current = []
        current.append(row)
    if current:
        pieces.append("\n".join([block.header, *current]))
    return pieces


def chunk_blocks(blocks: list[Block], source: str, size: int = 800, overlap: int = 100,
                 title: str = "", groups: tuple[str, ...] = ()) -> list[Chunk]:
    texts: list[tuple[str, str, int | None]] = []  # (content, section, page)
    current, cur_section, cur_page = "", None, None

    def flush() -> None:
        nonlocal current
        if len(current.strip()) >= MIN_CHUNK_CHARS:
            texts.append((current, cur_section or "", cur_page))
        current = ""

    for b in blocks:
        if b.section != cur_section or b.page != cur_page or b.kind == "row":
            flush()
            cur_section, cur_page = b.section, b.page
        if b.kind == "row":  # a table row is meaningful however short it is
            texts.append((b.text, b.section, b.page))
            continue
        if len(b.text) > size:
            flush()
            parts = _split_table(b, size) if b.kind == "table" else _split_long_text(b.text, size, overlap)
            texts.extend((p, b.section, b.page) for p in parts)
            continue
        if current and len(current) + len(b.text) + 2 > size:
            flush()
        current = f"{current}\n\n{b.text}" if current else b.text
    flush()

    return [
        Chunk(f"{source}#{n}", source, content.strip(), section, page, title, groups)
        for n, (content, section, page) in enumerate(texts)
    ]
