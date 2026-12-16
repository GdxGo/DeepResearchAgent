"""Persistent document versions. Published indexes point to immutable rows."""

from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class Document(Base):
    __tablename__ = "documents"
    doc_id: Mapped[str] = mapped_column(primary_key=True)
    url: Mapped[str] = mapped_column(unique=True)


class Version(Base):
    __tablename__ = "document_versions"
    version_id: Mapped[str] = mapped_column(primary_key=True)
    doc_id: Mapped[str] = mapped_column(ForeignKey("documents.doc_id"))
    snapshot_id: Mapped[str]
    content_hash: Mapped[str]
    status: Mapped[str]
    chunker: Mapped[str]
    chunk_count: Mapped[int]
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    __table_args__ = (UniqueConstraint("doc_id", "version_id"), CheckConstraint("chunk_count >= 0"))


class Passage(Base):
    __tablename__ = "chunks"
    chunk_id: Mapped[str] = mapped_column(primary_key=True)
    version_id: Mapped[str] = mapped_column(ForeignKey("document_versions.version_id"), index=True)
    start_offset: Mapped[int]
    end_offset: Mapped[int]
    heading_path: Mapped[list[str]] = mapped_column(JSONB)
    content: Mapped[str]
    table_header: Mapped[str]
    token_count: Mapped[int]
    __table_args__ = (
        CheckConstraint("start_offset >= 0 AND end_offset > start_offset"),
        CheckConstraint("length(content) = end_offset - start_offset"),
        UniqueConstraint("version_id", "start_offset", "end_offset"),
    )


class Embedding(Base):
    __tablename__ = "chunk_embeddings"
    chunk_id: Mapped[str] = mapped_column(ForeignKey("chunks.chunk_id"), primary_key=True)
    encoder_id: Mapped[str] = mapped_column(primary_key=True)
    input_hash: Mapped[str]
    embedding: Mapped[list[float]] = mapped_column(Vector(384))
    __table_args__ = (Index("ix_embedding_cache", "encoder_id", "input_hash"),)


class Release(Base):
    __tablename__ = "index_versions"
    index_version: Mapped[str] = mapped_column(primary_key=True)
    collection: Mapped[str]
    encoder_id: Mapped[str]
    active: Mapped[bool]
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    __table_args__ = (
        Index("ix_one_active", "collection", unique=True, postgresql_where=text("active")),
    )


class Member(Base):
    __tablename__ = "index_members"
    index_version: Mapped[str] = mapped_column(
        ForeignKey("index_versions.index_version"), primary_key=True
    )
    doc_id: Mapped[str] = mapped_column(primary_key=True)
    version_id: Mapped[str]
    title: Mapped[str]
    __table_args__ = (
        ForeignKeyConstraint(
            ["doc_id", "version_id"], ["document_versions.doc_id", "document_versions.version_id"]
        ),
    )
