"""Knowledge providers own their resources and expose the same pinned search API."""

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Protocol

from .schemas import EvidenceRequest, EvidenceResponse, SearchRequest, SearchResponse

_calls: ContextVar[list | None] = ContextVar("kb_calls", default=None)


@contextmanager
def record_calls():
    events = []
    token = _calls.set(events)
    try:
        yield events
    finally:
        _calls.reset(token)


def record_tool(name: str, duration_ms: float, status: str, **details):
    events = _calls.get()
    if events is not None:
        events.append(dict(tool=name, duration_ms=round(duration_ms, 2), status=status, **details))


class KnowledgeBackend(Protocol):
    name: str

    async def pin(self, collection: str) -> str: ...
    async def search(self, request: SearchRequest) -> SearchResponse: ...
    async def get_evidence(self, request: EvidenceRequest) -> EvidenceResponse: ...
    async def close(self) -> None: ...
