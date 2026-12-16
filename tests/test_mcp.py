"""Contract, service isolation, cancellation and real SDK STDIO round-trip tests."""

import asyncio
import os
from unittest.mock import AsyncMock

import aiosqlite
import pytest
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import ValidationError

from deep_research_agent.config import Settings
from deep_research_agent.graph import DeepResearchGraph
from deep_research_agent.jobs import ResearchJobManager
from deep_research_agent.knowledge.backend import record_calls
from deep_research_agent.knowledge.direct import DirectKnowledgeBackend
from deep_research_agent.knowledge.hybrid import KnowledgeReader
from deep_research_agent.knowledge.indexing import publish
from deep_research_agent.knowledge.schemas import (
    DocumentKey,
    DocumentPage,
    DocumentRequest,
    EvidenceRequest,
    IndexRequest,
    SearchRequest,
    VersionsRequest,
)
from deep_research_agent.mcp_integration.backend import MCPKnowledgeBackend
from deep_research_agent.mcp_integration.client import KnowledgeClient, ToolFailure, parameters
from deep_research_agent.mcp_integration.tools import TOOLS
from deep_research_agent.models import ResearchReport, ResearchRequest
from deep_research_agent.replay import ReplayModel
from deep_research_agent.service import ResearchService, checkpoint_serializer, knowledge_resources
from deep_research_agent.snapshots import SnapshotStore
from tests.test_knowledge_db import Stub, page
from tests.test_knowledge_db import db as db

requires_db = pytest.mark.skipif(os.getenv("DRA_TEST_KB") != "1", reason="requires PostgreSQL")
key = dict(collection="test", index_version="a" * 64, doc_id="b" * 64, snapshot_id="c" * 64)


@pytest.mark.parametrize(
    "invalid",
    [
        dict(query="  "),
        dict(query="q" * 4001),
        dict(top_k=0),
        dict(top_k=21),
        dict(top_k=True),
        dict(collection=" "),
        dict(index_version="../outside"),
        dict(additional_queries=["a"] * 9),
        dict(retrieval="arbitrary"),
        dict(file="outside.json"),
    ],
)
def test_search_schema(invalid):
    with pytest.raises(ValidationError):
        SearchRequest.model_validate({"query": "猫", "collection": "test", **invalid})


@pytest.mark.parametrize(("start", "end"), [(-1, 2), (0, 0), (1, 1), (2, 1), (1, 8194)])
def test_invalid_evidence_bounds(start, end):
    with pytest.raises(ValidationError):
        EvidenceRequest(**key, start=start, end=end)


@pytest.mark.parametrize("invalid", [dict(limit=32769), dict(offset=-1), dict(format="path")])
def test_document_bounds(invalid):
    with pytest.raises(ValidationError):
        DocumentRequest.model_validate({**key, **invalid})


def test_backend_factory_never_constructs_database_in_mcp_mode(monkeypatch, tmp_path):
    def forbidden(*a, **kw):
        raise AssertionError("Agent tried to create a database engine")

    monkeypatch.setattr("deep_research_agent.knowledge.direct.engine", forbidden)
    settings = Settings(kb_backend="mcp_stdio", kb_password="", mcp_cache_dir=tmp_path)
    backend, cache = knowledge_resources(settings)
    assert isinstance(backend, MCPKnowledgeBackend) and cache.directory == tmp_path
    assert backend.client._task is None
    assert "DRA_OPENAI_API_KEY" not in backend.client.server.env
    assert "DRA_TAVILY_API_KEY" not in backend.client.server.env


async def test_client_deadline_and_closed_session(monkeypatch):
    client = KnowledgeClient(Settings(mcp_timeout_seconds=0.05))

    async def stall():
        await asyncio.sleep(5)

    with monkeypatch.context() as m:
        m.setattr(client, "connect", stall)
        with record_calls() as calls, pytest.raises(TimeoutError):
            await client.call("list_collections")
    assert calls[0]["status"] == "error"
    await client.close()
    with pytest.raises(ToolFailure):
        await client.connect()


@pytest.mark.parametrize(
    "change",
    [
        dict(next_offset=0),
        dict(total=0),
        dict(doc_id="d" * 64),
        dict(text='{"text":"different"}', total=20),
    ],
)
async def test_bad_snapshot_page_never_cached(change, tmp_path):
    client = AsyncMock()
    store = SnapshotStore(tmp_path)
    payload = dict(
        **key,
        title="title",
        url="https://example.org/",
        offset=0,
        total=1,
        text="x",
        next_offset=None,
    )
    client.call.return_value = DocumentPage(**{**payload, **change})
    with pytest.raises(ToolFailure):
        await MCPKnowledgeBackend(client, store)._snapshot(DocumentKey(**key))
    assert not list(tmp_path.glob("*.json"))


async def test_snapshot_paging_reassembles_unicode_and_repairs_corrupt_cache(tmp_path):
    from deep_research_agent.knowledge.schemas import PAGE_SIZE
    from deep_research_agent.snapshots import normalize

    original = normalize("独立证据片段" * 8000, html=False)
    value = original.model_dump_json()
    identity = DocumentKey(**{**key, "snapshot_id": original.version})
    store = SnapshotStore(tmp_path)
    (tmp_path / f"{original.version}.json").write_text("{}", encoding="utf8")
    pages = []
    for offset in range(0, len(value), PAGE_SIZE):
        end = min(offset + PAGE_SIZE, len(value))
        pages.append(
            DocumentPage(
                **identity.model_dump(),
                title="title",
                url="https://example.org/",
                offset=offset,
                total=len(value),
                next_offset=end if end < len(value) else None,
                text=value[offset:end],
            )
        )
    client = AsyncMock()
    client.call.side_effect = pages
    remote = MCPKnowledgeBackend(client, store)
    assert await remote._snapshot(identity) == original
    assert client.call.await_count == len(pages) > 1
    assert store.load(original.version) == original


@pytest.fixture
def catalog(db, tmp_path):
    store = SnapshotStore(tmp_path / "server")
    model = Stub()
    item = page("feed", "小猫的喂食时间是每天八点。")
    release = publish(db, [item], store, model, collection="test")
    publish(db, [page("hidden", "禁止访问的资料。")], store, model, collection="private")
    backend = DirectKnowledgeBackend(KnowledgeReader(db, model), store, frozenset({"test"}))
    identity = dict(
        collection="test",
        index_version=release["index_version"],
        doc_id=item.doc_id,
        snapshot_id=item.page.version,
    )
    return backend, identity


@requires_db
@pytest.mark.parametrize(
    "bad",
    [
        dict(snapshot_id="0" * 64),
        dict(doc_id="a" * 64),
        dict(index_version="c" * 64),
        dict(collection="private"),
    ],
)
async def test_reject_foreign_membership_before_file_access(catalog, bad, monkeypatch):
    backend, identity = catalog
    monkeypatch.setattr(backend.store, "load", lambda _: pytest.fail("unauthorized snapshot read"))
    with pytest.raises((PermissionError, ValueError, LookupError)):
        await backend.get_document(DocumentRequest(**{**identity, **bad}))


@requires_db
async def test_evidence_end_must_fit_and_hash_must_match(catalog):
    backend, identity = catalog
    with pytest.raises(ValueError):
        await backend.get_evidence(EvidenceRequest(**identity, start=0, end=77))
    p = backend.store.directory / (identity["snapshot_id"] + ".json")
    p.write_text('{"text":"changed"}', encoding="utf8")
    with pytest.raises(ValueError, match="hash"):
        await backend.get_evidence(EvidenceRequest(**identity, start=0, end=1))


@requires_db
async def test_versions_page_and_old_release(catalog):
    backend, identity = catalog
    current = publish(
        backend.reader.db,
        [page("feed", "小猫的喂食时间是每天九点。")],
        backend.store,
        Stub(),
        collection="test",
    )
    first = await backend.list_versions(VersionsRequest(collection="test", limit=1))
    assert first.next_offset == 1 and first.versions[0].index_version == current["index_version"]
    second = await backend.list_versions(VersionsRequest(collection="test", offset=1))
    assert (
        not second.versions[0].active
        and second.versions[0].index_version == identity["index_version"]
    )
    assert (await backend.get_index_stats(IndexRequest(collection="test"))).documents == 1
    assert (await backend.get_evidence(EvidenceRequest(**identity, start=0, end=2))).text == "小猫"


def remote_for(catalog, tmp_path):
    direct, _ = catalog
    config = Settings(mcp_collections="test", mcp_timeout_seconds=40)
    server = parameters(config)
    schema = direct.reader.db.get_execution_options()["schema_translate_map"][None]
    server.env.update(
        PGOPTIONS=f"-c search_path={schema},public",
        DRA_SNAPSHOT_DIRECTORY=str(direct.store.directory),
    )
    client = KnowledgeClient(config, server=server)
    return MCPKnowledgeBackend(client, SnapshotStore(tmp_path / "isolated-client"))


@requires_db
async def test_stdio_all_six_tools_schema_failures_and_cache(catalog, tmp_path):
    _, identity = catalog
    remote = remote_for(catalog, tmp_path)
    async with remote.client as client:
        assert set(client.tools) == set(TOOLS)
        assert (await client.call("list_collections")).collections == ["test"]
        assert (await client.call("list_versions", collection="test")).versions[0].active
        assert await remote.pin("test") == identity["index_version"]
        for name, args in [
            ("search_knowledge", dict(collection="test", query="猫", top_k=0)),
            ("get_index_stats", dict(collection="private")),
            ("get_evidence", dict(**identity, start=0, end=500)),
        ]:
            result = await (await client.connect()).call_tool(name, args)
            assert result.isError and result.structuredContent is None
        evidence = await remote.get_evidence(EvidenceRequest(**identity, start=0, end=2))
        assert evidence.text == "小猫"
        part = await client.call("get_document", **identity, offset=1, limit=2)
        assert part.next_offset == 3 and part.text == "猫的"
        request = SearchRequest(
            collection="test",
            query="小猫",
            retrieval="bm25",
            index_version=identity["index_version"],
        )
        with record_calls() as calls:
            found = await remote.search(request)
            again = await remote.search(request)
        assert found.hits == again.hits and found.hits[0].span.text.startswith("小猫")
        assert [c["tool"] for c in calls] == [
            "search_knowledge",
            "get_document",
            "search_knowledge",
        ]
        empty = await remote.search(request.model_copy(update={"query": "no_match_407"}))
        assert not empty.hits
        results = await asyncio.gather(*(client.call("list_collections") for _ in range(8)))
        assert all(r.collections == ["test"] for r in results)
    assert client._task.done() and client._session is None


@requires_db
async def test_stdio_cancel_republish_restart_preserves_evidence(catalog, tmp_path):
    direct, identity = catalog
    question = "小猫的喂食时间是几点？"
    entered = asyncio.Event()

    class Pause(ReplayModel):
        async def create_plan(self, *a, **kw):
            entered.set()
            await asyncio.Event().wait()

    def manager(llm):
        conn = aiosqlite.connect(tmp_path / "cp.sqlite")
        backend = remote_for(catalog, tmp_path)
        graph = DeepResearchGraph(
            model=llm,
            search_provider=None,
            page_fetcher=None,
            knowledge=backend,
            snapshot_store=backend.store,
            checkpointer=AsyncSqliteSaver(conn, serde=checkpoint_serializer()),
        )
        service = ResearchService(
            graph, run_directory=tmp_path / "runs", checkpoint_connection=conn
        )
        return ResearchJobManager(service, job_directory=tmp_path / "jobs")

    first = manager(Pause([question]))
    req = ResearchRequest(
        question=question, collection="test", knowledge_only=True, retrieval="bm25"
    )
    try:
        job = await first.submit(req)
        await asyncio.wait_for(entered.wait(), 45)
        assert (await first.cancel(job.run_id)).completed_steps[-1] == "bind_index"
    finally:
        await first.close()
    publish(
        direct.reader.db,
        [page("feed", "小猫的喂食时间是每天九点。")],
        direct.store,
        Stub(),
        collection="test",
    )
    second = manager(ReplayModel([question]))
    try:
        await second.resume(job.run_id)
        assert (await second.wait(job.run_id)).status == "completed"
        report = ResearchReport.model_validate_json(
            (tmp_path / "runs" / f"{job.run_id}.json").read_bytes()
        )
        assert report.index_version == identity["index_version"]
        assert "八点" in report.answer_markdown and "九点" not in report.answer_markdown
        assert report.metrics.search_queries == report.metrics.knowledge_fallbacks == 0
        calls = [c["tool"] for e in report.trace for c in e.retrieval_details.get("mcp_calls", [])]
        assert report.metrics.mcp_calls == len(calls)
        assert report.metrics.mcp_retries == report.metrics.mcp_failures == 0
        assert report.metrics.mcp_duration_ms > 0
        assert calls == ["get_index_stats", "search_knowledge", "get_document"]
    finally:
        await second.close()
