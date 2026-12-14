"""Structural windows with Unicode coordinates. No tokenizer downloads."""

import re
from dataclasses import dataclass

from deep_research_agent.models import EvidenceSpan
from deep_research_agent.snapshots import Block, Page, digest

# Count CJK characters and punctuation individually. Bound long ASCII identifiers.
TOKEN = re.compile(r"[A-Za-z0-9_]{1,16}|[^\s]|\s{1,16}")
TOKENIZER = "unicode16-v1"


@dataclass(frozen=True)
class Document:
    source_id: str
    doc_id: str
    page: Page
    version: str
    snippet: bool = False

    def span(self, start, end, rule, headings=()):
        text = self.page.text[start:end]
        key = digest(f"{self.doc_id}:{self.version}:{rule}:{start}:{end}")
        return EvidenceSpan(
            source_id=self.source_id,
            doc_id=self.doc_id,
            snapshot_id=self.version,
            chunk_id=key,
            heading_path=list(headings),
            start=start,
            end=end,
            token_count=count_tokens(text),
            text=text,
            kind="snippet" if self.snippet else "body",
            chunker_version=rule,
        )


def count_tokens(text: str) -> int:
    return sum(1 for _ in TOKEN.finditer(text))


@dataclass
class Chunk:
    span: EvidenceSpan
    header: EvidenceSpan | None = None


def _sections(page):
    group = []
    for b in page.blocks or [Block(start=0, end=len(page.text), kind="p", headings=())]:
        if group and (
            b.headings != group[-1].headings
            or b.kind.startswith("h")
            or b.kind in ("pre", "thead")
            or group[-1].kind == "pre"
            or (group[-1].kind == "tr" and b.kind != "tr")
        ):
            yield group
            group = []
        group.append(b)
    if group:
        yield group


def chunk_document(
    doc: Document, size: int = 384, overlap: int = 64, *, structural: bool = True
) -> list[Chunk]:
    if not 0 <= overlap < size:
        raise ValueError("Overlap must be smaller than chunk size")
    page = doc.page
    rule = f"{TOKENIZER}-{'structure' if structural else 'fixed'}-{size}-{overlap}"
    sections = (
        _sections(page)
        if structural
        else [[Block(start=0, end=len(page.text), kind="fixed", headings=())]]
    )
    chunks = []
    for group in sections:
        first = group[0]
        header = None
        if first.kind == "thead" and len(group) > 1:
            candidate = doc.span(first.start, first.end, rule, first.headings)
            if candidate.token_count < size // 2:
                header = candidate
        text = page.text
        # Offsets index tokens only for this section, never cross a heading.
        ends = [first.start, *(m.end() for m in TOKEN.finditer(text, first.start, group[-1].end))]
        breaks = {b.end for b in group}
        i = 0
        while i < len(ends) - 1:
            repeat = header if header and ends[i] >= header.end else None
            capacity = size - (repeat.token_count + 1 if repeat else 0)
            j = min(len(ends) - 1, i + capacity)
            if structural and j < len(ends) - 1:
                possible = range(j, i + capacity // 2, -1)
                if first.kind == "pre":
                    functions = (
                        k
                        for k in possible
                        if text.startswith(
                            ("\ndef ", "\nclass ", "\nasync def ", "\nfunction "), ends[k]
                        )
                    )
                    j = next(functions, None) or next(
                        (k for k in possible if text[ends[k] - 1] == "\n"), j
                    )
                else:
                    j = next((k for k in possible if ends[k] in breaks), None) or next(
                        (k for k in possible if text[ends[k] - 1] in "。！？.!?\n"), j
                    )
            a, b = ends[i], ends[j]
            if text[a:b].strip():
                chunks.append(Chunk(doc.span(a, b, rule, first.headings), repeat))
            if j == len(ends) - 1:
                break
            following = max(i + 1, j - overlap)
            if structural and overlap:
                following = next(
                    (
                        k
                        for k in range(following, j)
                        if ends[k] in breaks or text[ends[k] - 1] in "。！？.!?\n"
                    ),
                    following,
                )
            i = following
    return chunks
