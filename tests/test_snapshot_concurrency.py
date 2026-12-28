"""Concurrent graph instances can share one content-addressed snapshot directory."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from time import sleep

from deep_research_agent.snapshots import Page, SnapshotStore


def test_same_page_published_once_across_stores(tmp_path, monkeypatch):
    page = Page(text="same page")
    start = Barrier(8, timeout=10)
    replace = Path.replace
    writes = []

    def delayed_publish(temp, target):
        if target.parent == tmp_path:
            writes.append(target)
            sleep(0.03)
        return replace(temp, target)

    monkeypatch.setattr(Path, "replace", delayed_publish)

    def persist(_):
        store = SnapshotStore(tmp_path)
        start.wait()
        key = store.save(page)
        return store.load(key)

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert list(pool.map(persist, range(8))) == [page] * 8
    assert writes == [tmp_path / f"{page.version}.json"]
    assert not list(tmp_path.glob("*.tmp"))
