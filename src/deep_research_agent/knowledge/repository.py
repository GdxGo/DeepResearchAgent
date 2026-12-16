"""Input adapters and version-scoped queries shared by both retrieval paths."""

from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import and_, func, select
from sqlalchemy.orm import Session

from deep_research_agent.models import ResearchReport
from deep_research_agent.replay import load_cases
from deep_research_agent.snapshots import Page, SnapshotStore, digest

from .tables import Document, Embedding, Member, Passage, Release, Version


@dataclass(frozen=True)
class InputPage:
    url: str
    title: str
    page: Page
    status: str = "body"

    @property
    def doc_id(self):
        return digest(self.url)


def read_pages(path: Path, store: SnapshotStore) -> list[InputPage]:
    if path.is_dir():
        return [
            InputPage(d["url"], d["title"], d["page"], d["status"])
            for c in load_cases(path)
            for d in c["documents"]
        ]
    report = ResearchReport.model_validate_json(path.read_bytes())
    result = []
    for source in report.sources:
        if source.snapshot_id:
            page = store.load(source.snapshot_id)
        else:
            page = Page(text=source.content, status="body" if source.content.strip() else "empty")
        result.append(
            InputPage(
                str(source.url),
                source.title,
                page,
                "body" if page.text.strip() else source.fetch_status,
            )
        )
    return result


def find_index(collection: str, version: str | None = None):
    condition = Release.index_version == version if version else Release.active.is_(True)
    return select(Release).where(Release.collection == collection, condition)


def resolve_index(session: Session, collection: str, version: str | None = None) -> Release:
    release = session.scalar(find_index(collection, version))
    if not release:
        raise ValueError("No matching knowledge index. Ingest a corpus first.")
    return release


def corpus_query(release: Release):
    return (
        select(
            Passage,
            Version.doc_id,
            Version.snapshot_id,
            Version.chunker,
            Member.title,
            Document.url,
        )
        .select_from(Member)
        .join(Version, Member.version_id == Version.version_id)
        .join(Document, Document.doc_id == Member.doc_id)
        .join(Passage, Passage.version_id == Version.version_id)
        .where(Member.index_version == release.index_version)
    )


def with_embeddings(stmt, release):
    return stmt.join(
        Embedding,
        and_(Embedding.chunk_id == Passage.chunk_id, Embedding.encoder_id == release.encoder_id),
    )


def stats(session: Session, release: Release):
    documents, with_body, expected = session.execute(
        select(
            func.count(),
            func.count().filter(Version.chunk_count > 0),
            func.coalesce(func.sum(Version.chunk_count), 0),
        )
        .select_from(Member)
        .join(Version, Version.version_id == Member.version_id)
        .where(Member.index_version == release.index_version)
    ).one()
    corpus = corpus_query(release)
    chunks = session.scalar(select(func.count()).select_from(corpus.subquery()))
    vectors = session.scalar(
        select(func.count()).select_from(with_embeddings(corpus, release).subquery())
    )
    if chunks != expected or vectors != expected:
        raise ValueError("Incomplete knowledge index")
    return dict(
        index_version=release.index_version,
        collection=release.collection,
        encoder=release.encoder_id,
        documents=documents,
        with_body=with_body,
        chunks=chunks,
        embeddings=vectors,
    )
