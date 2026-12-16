"""Drive the installed Codex app-server's own MCP client without a model turn or global install."""

import asyncio
import json
import os
import shutil
import sys
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory

from deep_research_agent.mcp_integration.tools import TOOLS


def write_joint_page(output, proof):
    """Join a matching prior agent demo with this verified app-server response."""
    inspector = output / "inspector.html"
    log = output / "agent.json"
    if not (inspector.is_file() and log.is_file()):
        return
    agent = json.loads(log.read_text("utf8"))
    if (
        agent["index_version"] != proof["index_version"]
        or agent["stable_top3"][0] != proof["chunk_id"]
    ):
        return
    doc = inspector.read_text("utf8")
    calls = " → ".join(escape(c) for c in proof["calls"])
    start, end = proof["evidence_range"]
    card = f"""<section class="claim"><div class="claim-top">
<h2>Codex app-server · 独立客户端调用记录</h2>
<span class="badge linked">原文校验通过</span></div>
<p>已发现 {len(proof["tools"])} 个工具　·　{calls}</p>
<div class="score">快照 {escape(proof["snapshot_id"][:12])} ·
片段 {escape(proof["chunk_id"][:12])} · 校验范围 [{int(start)}, {int(end)})</div>
</section>"""
    (output / "joint-check.html").write_text(
        doc.replace("</main>", card + "</main>"), encoding="utf8"
    )


async def run(home):
    exe = shutil.which("codex")
    if not exe:
        raise RuntimeError("Install Codex CLI to run this optional demo")
    config = f"""
[features]
plugins = false
remote_plugin = false

[mcp_servers.dra]
command = {json.dumps(sys.executable)}
cwd = {json.dumps(str(Path.cwd()))}
args = ["-m", "deep_research_agent.mcp_server"]
startup_timeout_sec = 45
tool_timeout_sec = 60
[mcp_servers.dra.env]
DRA_MCP_COLLECTIONS = "default"
HF_HUB_OFFLINE = "1"
PYTHONUTF8 = "1"
"""
    (home / "config.toml").write_text(config, encoding="utf8")
    proc = await asyncio.create_subprocess_exec(
        exe,
        "app-server",
        cwd=home,
        env={**os.environ, "CODEX_HOME": str(home)},
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        limit=4 * 1024 * 1024,
    )
    sequence = 0

    async def rpc(method, params, *, notify=False):
        nonlocal sequence
        sequence += 1
        data = dict(method=method, params=params)
        if not notify:
            data["id"] = sequence
        proc.stdin.write(json.dumps(data).encode() + b"\n")
        await proc.stdin.drain()
        if notify:
            return
        async with asyncio.timeout(90):
            while True:
                line = await proc.stdout.readline()
                if not line:
                    raise RuntimeError(f"Codex exited during {method}")
                msg = json.loads(line)
                if msg.get("id") == sequence:
                    if "error" in msg:
                        raise RuntimeError(f"{method}: {msg['error']['message'][:200]}")
                    return msg["result"]

    try:
        await rpc(
            "initialize",
            dict(
                clientInfo=dict(name="dra-demo", version="1.0.0"),
                capabilities=dict(experimentalApi=True),
            ),
        )
        await rpc("initialized", {}, notify=True)
        session = await rpc(
            "thread/start",
            dict(ephemeral=True, cwd=str(home), approvalPolicy="never", sandbox="read-only"),
        )
        thread = session["thread"]["id"]
        print("Codex ephemeral thread ready", flush=True)
        status = await rpc("mcpServerStatus/list", dict(serverName="dra", threadId=thread))
        tools = sorted(next(s["tools"] for s in status["data"] if s["name"] == "dra"))
        if set(tools) != set(TOOLS):
            raise RuntimeError(f"Incorrect discovery: {tools}")
        print("tools/list", tools, flush=True)

        async def call(name, **args):
            result = await rpc(
                "mcpServer/tool/call",
                dict(threadId=thread, server="dra", tool=name, arguments=args),
            )
            if result.get("isError"):
                raise RuntimeError(f"Codex tool call failed: {name}")
            print("tools/call", name, "OK", flush=True)
            return result["structuredContent"]

        index = await call("get_index_stats", collection="default")
        scope = dict(collection="default", index_version=index["index_version"])
        response = await call(
            "search_knowledge", **scope, query="MCS 27 门限", retrieval="hybrid", top_k=3
        )
        assert response["strategy"] == "hybrid" and not response["details"].get("fallback")
        span = next(h["span"] for h in response["hits"] if "24 dB" in h["span"]["text"])
        evidence = await call(
            "get_evidence",
            **scope,
            **{k: span[k] for k in ("doc_id", "snapshot_id", "start", "end")},
        )
        assert evidence["text"] == span["text"] and evidence["snapshot_verified"]
        proof = dict(
            client="Codex app-server",
            tools=tools,
            **scope,
            calls=["get_index_stats", "search_knowledge", "get_evidence"],
            strategy=response["strategy"],
            chunk_id=span["chunk_id"],
            evidence_range=[span["start"], span["end"]],
            snapshot_id=span["snapshot_id"],
            verified=True,
        )
        output = Path("data/evaluations/mcp")
        await asyncio.to_thread(output.mkdir, parents=True, exist_ok=True)
        (output / "codex.json").write_text(json.dumps(proof, indent=2), encoding="utf8")
        await asyncio.to_thread(write_joint_page, output, proof)
        print("Verified pinned evidence", span["chunk_id"])
    finally:
        proc.stdin.close()
        try:
            await asyncio.wait_for(proc.communicate(), 15)
        except TimeoutError:
            proc.terminate()
            await proc.communicate()


if __name__ == "__main__":
    with TemporaryDirectory(prefix="dra-codex-") as directory:
        asyncio.run(run(Path(directory)))
