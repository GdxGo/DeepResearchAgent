"""Manage a versioned knowledge corpus without invoking any external LLM or search API."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from deep_research_agent.config import Settings
from deep_research_agent.knowledge.database import engine
from deep_research_agent.knowledge.embeddings import E5, download
from deep_research_agent.knowledge.hybrid import KnowledgeReader
from deep_research_agent.knowledge.indexing import publish
from deep_research_agent.knowledge.repository import read_pages, resolve_index, stats
from deep_research_agent.snapshots import SnapshotStore


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    commands.add_parser("download", help="Cache pinned E5 weights from Hugging Face")
    ingest = commands.add_parser("ingest", help="Merge a replay directory or report JSON")
    ingest.add_argument("path", type=Path)
    ingest.add_argument("--replace", action="store_true", help="Publish only the supplied corpus")
    info = commands.add_parser("stats")
    search = commands.add_parser("search")
    search.add_argument("query")
    search.add_argument("--retrieval", choices=("bm25", "dense", "hybrid"), default="dense")
    search.add_argument("--top-k", type=int, default=5)
    for cmd in (ingest, info, search):
        cmd.add_argument("--collection", default="default")
    for cmd in (info, search):
        cmd.add_argument("--index-version")
    return root


def run(args, settings):
    if args.command == "download":
        return {"directory": str(download(settings.kb_model_dir))}
    db = engine(settings)
    encoder = E5(settings.kb_model_dir)
    try:
        if args.command == "ingest":
            store = SnapshotStore(settings.snapshot_directory)
            return publish(
                db,
                read_pages(args.path, store),
                store,
                encoder,
                collection=args.collection,
                batch_size=settings.kb_batch_size,
                replace=args.replace,
            )
        with Session(db) as session:
            release = resolve_index(session, args.collection, args.index_version)
            if args.command == "stats":
                return stats(session, release)
            version = release.index_version
        result = KnowledgeReader(db, encoder, timeout=settings.kb_timeout_seconds).search(
            args.collection, version, [args.query], args.retrieval, args.top_k
        )
        return {
            "index_version": version,
            "retrieval": result.strategy,
            "details": result.details,
            "hits": [{**asdict(hit), "span": hit.span.model_dump()} for hit in result.hits],
        }
    finally:
        db.dispose()


def main():
    args = parser().parse_args()
    try:
        result = run(args, Settings())
    except ImportError as exc:
        raise SystemExit(
            "Install optional dependencies with uv sync --extra dev --extra embedding"
        ) from exc
    except SQLAlchemyError as exc:
        raise SystemExit(
            f"{type(exc).__name__}: check knowledge-db, credentials and migrations."
        ) from None
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from None
    if not sys.stdout.isatty() and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
