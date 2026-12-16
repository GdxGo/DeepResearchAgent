"""Incremental publication. All DB writes and the active pointer change commit together."""

import json
from time import perf_counter

from sqlalchemy import select, text, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from deep_research_agent.chunking import TOKENIZER, chunk_document, count_tokens
from deep_research_agent.chunking import Document as ChunkDocument
from deep_research_agent.snapshots import SnapshotStore, digest

from .embeddings import MAX_TOKENS, REVISION, Encoder, checked, passage_input
from .repository import InputPage, find_index, stats
from .tables import Document, Embedding, Member, Passage, Release, Version

RULE = f"{TOKENIZER}-structure-384-64-e5-{REVISION[:12]}-512-v1"


def _pieces(span, header, encoder):
    """Split oversized inputs against the real tokenizer, keeping exact offsets."""
    headings = list(span.heading_path)
    if encoder.length(passage_input("", headings, header)) > 128:
        header = ""
        headings = []
    pending = [(span.start, span.text)]
    while pending:
        start, part = pending.pop()
        if not part.strip():
            continue
        if encoder.length(passage_input(part, headings, header)) <= MAX_TOKENS:
            yield start, part, headings, header
        else:
            if len(part) < 2:
                raise ValueError("Cannot fit passage into encoder window")
            mid = len(part) // 2
            pending.extend([(start + mid, part[mid:]), (start, part[:mid])])


def _version(session, source, store, encoder):
    key = store.save(source.page)
    vid = digest(f"{source.doc_id}:{key}:{source.status}:{RULE}")
    if session.get(Version, vid):
        return vid
    session.execute(
        insert(Document)
        .values(doc_id=source.doc_id, url=source.url)
        .on_conflict_do_nothing(index_elements=["doc_id"])
    )
    doc = ChunkDocument("", source.doc_id, source.page, key)
    passages = {}
    for chunk in chunk_document(doc):
        header = chunk.header.text if chunk.header else ""
        for start, part, headings, heading_row in _pieces(chunk.span, header, encoder):
            end = start + len(part)
            cid = digest(f"{vid}:{start}:{end}")
            passages[cid] = dict(
                chunk_id=cid,
                version_id=vid,
                start_offset=start,
                end_offset=end,
                content=part,
                heading_path=headings,
                table_header=heading_row,
                token_count=count_tokens(part),
            )
    if source.page.text.strip() and not passages:
        raise ValueError("Nonempty page produced no chunks")
    session.add(
        Version(
            version_id=vid,
            doc_id=source.doc_id,
            snapshot_id=key,
            content_hash=digest(source.page.text),
            status=source.status,
            chunker=RULE,
            chunk_count=len(passages),
        )
    )
    session.flush()
    if passages:
        session.execute(insert(Passage), list(passages.values()))
    return vid


def _encode_missing(session, release, encoder, batch_size):
    existing = select(Embedding.chunk_id).where(Embedding.encoder_id == encoder.encoder_id)
    pending = session.scalars(
        select(Passage)
        .join(Member, Member.version_id == Passage.version_id)
        .where(Member.index_version == release.index_version, Passage.chunk_id.not_in(existing))
        .order_by(Passage.chunk_id)
    )
    inputs = {}
    mapping = {}
    for p in pending:
        value = passage_input(p.content, p.heading_path, p.table_header)
        key = digest(value)
        inputs[key] = value
        mapping[p.chunk_id] = key

    vectors = {}
    keys = list(inputs)
    for i in range(0, len(keys), 500):
        cached = session.execute(
            select(Embedding.input_hash, Embedding.embedding)
            .where(
                Embedding.encoder_id == encoder.encoder_id,
                Embedding.input_hash.in_(keys[i : i + 500]),
            )
            .distinct(Embedding.input_hash)
        )
        vectors.update(dict(cached.all()))
    missing = [key for key in keys if key not in vectors]
    started = perf_counter()
    for i in range(0, len(missing), batch_size):
        batch = missing[i : i + batch_size]
        encoded = checked(encoder.encode([inputs[key] for key in batch]), len(batch))
        vectors.update(zip(batch, encoded, strict=True))
    elapsed = perf_counter() - started
    if mapping:
        session.execute(
            insert(Embedding),
            [
                dict(
                    chunk_id=cid,
                    encoder_id=encoder.encoder_id,
                    input_hash=key,
                    embedding=vectors[key],
                )
                for cid, key in mapping.items()
            ],
        )
    return dict(encoded=len(missing), new_vectors=len(mapping), encode_ms=round(elapsed * 1000, 2))


def publish(
    engine,
    pages: list[InputPage],
    store: SnapshotStore,
    encoder: Encoder,
    *,
    collection="default",
    batch_size=8,
    replace=False,
):
    if not pages or not collection.strip() or batch_size < 1:
        raise ValueError("A collection, non-empty corpus and positive batch size are required")
    started = perf_counter()
    unique = {}
    for page in pages:
        if unique.setdefault(page.doc_id, page) != page:
            raise ValueError("Conflicting versions for one URL in the same import")
    with Session(engine, expire_on_commit=False) as session, session.begin():
        # One writer per DB. Readers see the preceding committed version during encoding.
        session.execute(text("SELECT pg_advisory_xact_lock(45710183)"))
        active = session.scalar(find_index(collection))
        members = {}
        if active and not replace:
            for m in session.scalars(
                select(Member).where(Member.index_version == active.index_version)
            ):
                members[m.doc_id] = (m.version_id, m.title)
        kept_previous = 0
        for doc_id, source in unique.items():
            if doc_id in members and not source.page.text.strip():
                previous = session.get(Version, members[doc_id][0])
                if previous.chunk_count:
                    kept_previous += 1
                    continue
            vid = _version(session, source, store, encoder)
            members[doc_id] = (vid, source.title)
        version = digest(json.dumps([collection, encoder.encoder_id, members], sort_keys=True))
        release = session.get(Release, version)
        if not release:
            release = Release(
                index_version=version,
                collection=collection,
                encoder_id=encoder.encoder_id,
                active=False,
            )
            session.add(release)
            session.flush()
            session.execute(
                insert(Member),
                [
                    dict(index_version=version, doc_id=key, version_id=value[0], title=value[1])
                    for key, value in members.items()
                ],
            )
        counters = _encode_missing(session, release, encoder, batch_size)
        info = stats(session, release)
        if info["documents"] != len(members):
            raise ValueError("Incomplete document membership")
        if not release.active:
            session.execute(
                update(Release)
                .where(Release.collection == collection, Release.active.is_(True))
                .values(active=False)
            )
            release.active = True
    return {
        **info,
        **counters,
        "kept_previous": kept_previous,
        "reused": info["chunks"] - counters["encoded"],
        "elapsed_ms": round((perf_counter() - started) * 1000, 2),
    }
