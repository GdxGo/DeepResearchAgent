"""Versioned, content-addressed page snapshots outside the graph checkpoints."""

import hashlib
import re
from pathlib import Path
from threading import Lock
from uuid import uuid4

from bs4 import BeautifulSoup, NavigableString, Tag
from pydantic import BaseModel, Field


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class Block(BaseModel):
    start: int
    end: int
    kind: str
    headings: tuple[str, ...]


class Page(BaseModel):
    text: str
    blocks: list[Block] = Field(default_factory=list)
    truncated_by: list[str] = Field(default_factory=list)
    status: str = "body"

    @property
    def version(self) -> str:
        return digest(self.model_dump_json())

    def limit(self, maximum: int) -> "Page":
        if len(self.text) <= maximum:
            return self
        return Page(
            text=self.text[:maximum],
            blocks=[
                b.model_copy(update={"end": min(b.end, maximum)})
                for b in self.blocks
                if b.start < maximum
            ],
            truncated_by=[*self.truncated_by, "characters"],
            status=self.status,
        )


def normalize(raw: str, *, html: bool = True) -> Page:
    """Compute all offsets while assembling the canonical text, including plain text."""
    parts = []
    blocks = []
    headings = {}
    cursor = 0

    def add(kind, value):
        nonlocal cursor
        text = value.strip("\n") if kind == "pre" else " ".join(value.split())
        if not text.strip():
            return
        if re.fullmatch("h[1-6]", kind):
            level = int(kind[1])
            for depth in list(headings):
                if depth >= level:
                    del headings[depth]
            headings[level] = text[:160]
        parts.append(text)
        blocks.append(
            Block(
                start=cursor, end=cursor + len(text), kind=kind, headings=tuple(headings.values())
            )
        )
        cursor += len(text) + 1

    if html:
        soup = BeautifulSoup(raw, "html.parser")
        for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "template"]):
            tag.decompose()
        pending = []

        def flush():
            add("p", "".join(pending))
            pending.clear()

        def visit(node):
            if isinstance(node, NavigableString):
                if type(node) is NavigableString:
                    pending.append(str(node))
                return
            if not isinstance(node, Tag):
                return
            kind = node.name
            if kind in ("pre", "tr", "h1", "h2", "h3", "h4", "h5", "h6"):
                flush()
                if kind == "tr":
                    cells = [c.get_text(" ", strip=True) for c in node(["th", "td"])]
                    add("thead" if node.th else "tr", " | ".join(cells))
                else:
                    add(kind, node.get_text())
                return
            boundary = kind in (
                "li",
                "p",
                "div",
                "section",
                "article",
                "br",
                "table",
                "blockquote",
                "main",
            )
            if boundary:
                flush()
            for child in node.children:
                visit(child)
            if boundary:
                add("li" if kind == "li" else "p", "".join(pending))
                pending.clear()

        visit(soup.body or soup)
        flush()
    else:
        for line in raw.splitlines():
            add("p", line)
    return Page(text="\n".join(parts), blocks=blocks, status="body" if parts else "empty")


# Bound lock memory while serializing publication of identical content across store
# instances. Atomic replacement still protects readers in other processes.
_SNAPSHOT_LOCKS = tuple(Lock() for _ in range(256))


class SnapshotStore:
    def __init__(self, directory: Path):
        self.directory = directory

    def save(self, page: Page) -> str:
        payload = page.model_dump_json()
        key = digest(payload)
        with _SNAPSHOT_LOCKS[int(key[:2], 16)]:
            self._publish(key, payload.encode())
        return key

    def _publish(self, key: str, payload: bytes) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        target = self.directory / f"{key}.json"
        if target.exists() and target.read_bytes() == payload:
            return
        tmp = target.with_suffix(f".{uuid4().hex}.tmp")
        try:
            tmp.write_bytes(payload)
            try:
                tmp.replace(target)
            except PermissionError:
                # Windows may deny replacement while another reader has the winner open.
                if not target.exists() or target.read_bytes() != payload:
                    raise
        finally:
            tmp.unlink(missing_ok=True)

    def load(self, key: str) -> Page:
        if not re.fullmatch("[0-9a-f]{64}", key):
            raise ValueError("Invalid snapshot ID")
        with _SNAPSHOT_LOCKS[int(key[:2], 16)]:
            payload = (self.directory / f"{key}.json").read_bytes()
        page = Page.model_validate_json(payload)
        if page.version != key:
            raise ValueError("Snapshot hash mismatch")
        return page
