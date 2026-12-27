import base64
import hashlib
import json
import sys

import httpx
import pytest
from bs4 import BeautifulSoup

from deep_research_agent import api
from deep_research_agent.studio import project, render
from deep_research_agent.studio.__main__ import main
from examples.studio import build
from tests.test_api import StubReportService
from tests.test_evaluation import _report


def payload(html):
    soup = BeautifulSoup(html, "html.parser")
    return json.loads(soup.select_one("#payload").string)


async def test_demo_links_real_decisions_to_budget_baseline(tmp_path):
    runs, matrix = await build(tmp_path)
    assert len(runs) == 7 and len(matrix["profiles"]) == 6
    assert runs[0]["messages"][0]["delivered"] == ["W1"]
    assert runs[0]["conflicts"][0][1]["source"] == "S3"
    assert any(e["meta"].get("reopened") == ["W1"] for e in runs[0]["events"])
    assert any(e["meta"].get("action") == "handoff" for e in runs[1]["events"])
    assert any(e["op"] == "adaptive_route" for e in runs[2]["events"])
    assert len({(r["profile"], r["mode"]) for r in runs[3:]}) == 4
    for row in runs[3:]:
        delta = matrix["profiles"][row["profile"]]["tight_vs_standard"]
        assert row["passed"] == (row["mode"] == "standard" or row["case"] not in delta["regressed"])
    html = render(runs, matrix, demo=True)
    assert payload(html) == dict(runs=runs, benchmark=matrix, demo=True)
    assert "run_id" not in html and "data/runs" not in html


async def test_replay_endpoint_isolated_and_escapes_embedded_text(monkeypatch):
    attack = "</script><script>alert(1)</script>"
    report = _report(attack)
    report.errors = ["private exception details"]
    report.question = attack
    monkeypatch.setattr(api, "_service", StubReportService(report))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://test"
    ) as client:
        result = await client.get(f"/runs/{report.run_id}/replay")
        assert (await client.get("/runs/missing/replay")).status_code == 404
    assert result.status_code == 200 and result.headers["cache-control"] == "no-store"
    assert result.headers["x-frame-options"] == "DENY"
    assert attack not in result.text
    assert "private exception" not in result.text
    data = payload(result.text)
    assert data["runs"][0]["question"] == attack
    assert not data["demo"] and data["benchmark"] is None
    soup = BeautifulSoup(result.text, "html.parser")
    assert not soup.select("[src], [href]")
    assert len(soup.select("script")) == 2
    digest = base64.b64encode(hashlib.sha256(soup.select("script")[1].string.encode()).digest())
    assert digest.decode() in soup.select_one("[http-equiv]")["content"]


def test_offline_export_multiple_reports(tmp_path, monkeypatch):
    path = tmp_path / "run.json"
    path.write_text(_report("No trace.").model_dump_json(), encoding="utf8")
    out = tmp_path / "local.html"
    argv = ["studio", str(path), str(path), "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    main()
    data = payload(out.read_text(encoding="utf8"))
    assert len(data["runs"]) == 2 and not data["demo"]
    assert data["runs"][0] == project(_report("No trace."))
    monkeypatch.setattr(sys, "argv", ["studio", str(path), "--out", str(path)])
    with pytest.raises(SystemExit):
        main()
    with pytest.raises(ValueError):
        render([])
