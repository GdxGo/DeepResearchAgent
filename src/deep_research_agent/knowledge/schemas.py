"""Wire types shared by direct retrieval and the six read-only MCP tools."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from deep_research_agent.models import SourceRecord

from .dense import Hit

Hash = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]
Query = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
Strategy = Literal["bm25", "dense", "hybrid"]
PAGE_SIZE = 32768


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Empty(Contract):
    pass


class Collection(Contract):
    collection: Name


class IndexRequest(Collection):
    index_version: Hash | None = None


class Pinned(Collection):
    index_version: Hash


class SearchRequest(IndexRequest):
    query: Query
    additional_queries: list[Query] = Field(default_factory=list, max_length=8)
    retrieval: Strategy = "hybrid"
    top_k: int = Field(default=5, ge=1, le=20, strict=True)


class SearchResponse(Pinned):
    hits: list[Hit] = Field(max_length=20)
    strategy: Strategy
    details: dict
    sources: list[SourceRecord] = Field(max_length=20)


class DocumentKey(Pinned):
    doc_id: Hash
    snapshot_id: Hash


class DocumentRequest(DocumentKey):
    offset: int = Field(default=0, ge=0, strict=True)
    limit: int = Field(default=4000, ge=1, le=PAGE_SIZE, strict=True)
    format: Literal["text", "snapshot_json"] = "text"


class DocumentPage(DocumentKey):
    title: str
    url: str
    offset: int
    total: int
    text: str = Field(max_length=PAGE_SIZE)
    next_offset: int | None


class EvidenceRequest(DocumentKey):
    start: int = Field(ge=0, strict=True)
    end: int = Field(gt=0, strict=True)

    @model_validator(mode="after")
    def check_interval(self):
        if not 0 < self.end - self.start <= 8192:
            raise ValueError("Expected a nonempty interval up to 8192 characters")
        return self


class EvidenceResponse(EvidenceRequest):
    text: str = Field(max_length=8192)
    snapshot_verified: Literal[True] = True


class IndexStats(Pinned):
    encoder: str
    documents: int
    with_body: int
    chunks: int
    embeddings: int


class Collections(Contract):
    collections: list[str]


class VersionInfo(Contract):
    index_version: Hash
    active: bool
    created_at: str


class VersionsRequest(Collection):
    offset: int = Field(default=0, ge=0, strict=True)
    limit: int = Field(default=20, ge=1, le=100, strict=True)


class Versions(Collection):
    versions: list[VersionInfo]
    next_offset: int | None
