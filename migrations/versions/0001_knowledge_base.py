"""knowledge_base"""

import pgvector.sqlalchemy
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.create_table(
        "documents",
        sa.Column("doc_id", sa.String(), nullable=False),
        sa.Column("url", sa.String(), nullable=False),
        sa.PrimaryKeyConstraint("doc_id"),
        sa.UniqueConstraint("url"),
    )
    op.create_table(
        "index_versions",
        sa.Column("index_version", sa.String(), nullable=False),
        sa.Column("collection", sa.String(), nullable=False),
        sa.Column("encoder_id", sa.String(), nullable=False),
        sa.Column("active", sa.Boolean(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("index_version"),
    )
    op.create_index(
        "ix_one_active",
        "index_versions",
        ["collection"],
        unique=True,
        postgresql_where=sa.text("active"),
    )
    op.create_table(
        "document_versions",
        sa.Column("version_id", sa.String(), nullable=False),
        sa.Column("doc_id", sa.String(), nullable=False),
        sa.Column("snapshot_id", sa.String(), nullable=False),
        sa.Column("content_hash", sa.String(), nullable=False),
        sa.Column("status", sa.String(), nullable=False),
        sa.Column("chunker", sa.String(), nullable=False),
        sa.Column("chunk_count", sa.Integer(), nullable=False),
        sa.Column(
            "ingested_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("chunk_count >= 0"),
        sa.ForeignKeyConstraint(
            ["doc_id"],
            ["documents.doc_id"],
        ),
        sa.PrimaryKeyConstraint("version_id"),
        sa.UniqueConstraint("doc_id", "version_id"),
    )
    op.create_table(
        "chunks",
        sa.Column("chunk_id", sa.String(), nullable=False),
        sa.Column("version_id", sa.String(), nullable=False),
        sa.Column("start_offset", sa.Integer(), nullable=False),
        sa.Column("end_offset", sa.Integer(), nullable=False),
        sa.Column("heading_path", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("content", sa.String(), nullable=False),
        sa.Column("table_header", sa.String(), nullable=False),
        sa.Column("token_count", sa.Integer(), nullable=False),
        sa.CheckConstraint("length(content) = end_offset - start_offset"),
        sa.CheckConstraint("start_offset >= 0 AND end_offset > start_offset"),
        sa.ForeignKeyConstraint(
            ["version_id"],
            ["document_versions.version_id"],
        ),
        sa.PrimaryKeyConstraint("chunk_id"),
        sa.UniqueConstraint("version_id", "start_offset", "end_offset"),
    )
    op.create_index(op.f("ix_chunks_version_id"), "chunks", ["version_id"], unique=False)
    op.create_table(
        "index_members",
        sa.Column("index_version", sa.String(), nullable=False),
        sa.Column("doc_id", sa.String(), nullable=False),
        sa.Column("version_id", sa.String(), nullable=False),
        sa.Column("title", sa.String(), nullable=False),
        sa.ForeignKeyConstraint(
            ["doc_id", "version_id"],
            ["document_versions.doc_id", "document_versions.version_id"],
        ),
        sa.ForeignKeyConstraint(
            ["index_version"],
            ["index_versions.index_version"],
        ),
        sa.PrimaryKeyConstraint("index_version", "doc_id"),
    )
    op.create_table(
        "chunk_embeddings",
        sa.Column("chunk_id", sa.String(), nullable=False),
        sa.Column("encoder_id", sa.String(), nullable=False),
        sa.Column("input_hash", sa.String(), nullable=False),
        sa.Column("embedding", pgvector.sqlalchemy.Vector(dim=384), nullable=False),
        sa.ForeignKeyConstraint(
            ["chunk_id"],
            ["chunks.chunk_id"],
        ),
        sa.PrimaryKeyConstraint("chunk_id", "encoder_id"),
    )
    op.create_index(
        "ix_embedding_cache", "chunk_embeddings", ["encoder_id", "input_hash"], unique=False
    )


def downgrade():
    op.drop_index("ix_embedding_cache", table_name="chunk_embeddings")
    op.drop_table("chunk_embeddings")
    op.drop_table("index_members")
    op.drop_index(op.f("ix_chunks_version_id"), table_name="chunks")
    op.drop_table("chunks")
    op.drop_table("document_versions")
    op.drop_index("ix_one_active", table_name="index_versions", postgresql_where=sa.text("active"))
    op.drop_table("index_versions")
    op.drop_table("documents")
