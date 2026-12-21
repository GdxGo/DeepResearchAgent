"""Safe standalone HTML renderer for claim-level citation inspection."""

from html import escape
from itertools import groupby

from deep_research_agent.evidence import unassigned_verifier_issues
from deep_research_agent.models import ClaimEvidenceRecord, ResearchReport

_STATUS_LABELS = {
    "linked": "已关联原文",
    "weak_match": "弱匹配",
    "uncited": "未引用",
    "unknown_source": "未知来源",
    "flagged": "验证器标记",
}


_RELATIONS = {
    "entailment": "同条件支持",
    "contradiction": "同条件矛盾",
    "neutral": "条件不同或证据不足",
    "unchecked": "规则未判定",
}


def _location(item):
    labels = {
        "writing": "本次写作可见",
        "supplemental": "事后补充，写作不可见",
        "unavailable": "无可用摘录",
        "legacy": "旧记录，未记录写作范围",
    }
    label = labels[item.origin]
    if item.start is not None:
        label += f" · 快照 {(item.snapshot_id or '—')[:12]} · [{item.start}, {item.end})"
    return escape(label)


def render_evidence_inspector(report: ResearchReport) -> str:
    """Render one report's evidence map with all untrusted values escaped."""

    summary = report.claim_evidence_summary
    cards = "".join(_render_claim(record) for record in report.claim_evidence)
    if not cards:
        cards = '<div class="empty">该报告没有可展示的声明记录。</div>'
    warnings = "".join(
        f'<p class="issue">{escape(issue.severity.upper())} · {escape(issue.claim)}：'
        f"{escape(issue.reason)}</p>"
        for issue in unassigned_verifier_issues(report)
    )
    warning_card = (
        f'<section class="claim"><h2>未关联到具体声明的核验问题</h2>{warnings}</section>'
        if warnings
        else ""
    )
    knowledge = ""
    if report.collection:
        calls = [c for e in report.trace for c in e.retrieval_details.get("mcp_calls", [])]
        knowledge = (
            f'<p class="question">知识库 {escape(report.collection)} · '
            f"{escape(report.retrieval)} · 索引 {escape((report.index_version or '未绑定')[:12])}"
            f" · 本地来源 {report.metrics.knowledge_sources}"
            f" · 降级 {report.metrics.knowledge_fallbacks}</p>"
        )
        if calls:
            groups = groupby(str(c.get("tool", "")) for c in calls)
            steps = " → ".join(
                escape(tool) + (f" × {n}" if n > 1 else "")
                for tool, group in groups
                for n in [len(list(group))]
            )
            transport = escape(str(calls[0].get("transport", "stdio")).upper())
            knowledge += (
                f'<p class="question">MCP · {transport} · {len(calls)} 次调用 · {steps}</p>'
            )
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta http-equiv="Content-Security-Policy"
    content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
  <meta name="referrer" content="no-referrer">
  <title>证据检查 · {escape(report.run_id)}</title>
  <style>
    :root {{ color-scheme: light; --ink:#172033; --muted:#647084; --line:#dce2ea;
      --panel:#fff; --canvas:#f4f7fb; --accent:#2957d3; }}
    * {{ box-sizing:border-box; }} body {{ margin:0; background:var(--canvas); color:var(--ink);
      font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif; }}
    main {{ width:min(1100px,calc(100% - 32px)); margin:32px auto 64px; }}
    header,.claim,.empty {{ background:var(--panel); border:1px solid var(--line);
      border-radius:14px; box-shadow:0 5px 20px rgba(32,50,80,.06); }}
    header {{ padding:24px; }} h1 {{ margin:0 0 8px; font-size:26px; }}
    .question {{ color:var(--muted); margin:0; }} .stats {{ display:grid;
      grid-template-columns:repeat(auto-fit,minmax(130px,1fr)); gap:10px; margin-top:20px; }}
    .stat {{ padding:12px; border-radius:10px; background:#f5f7fb; }}
    .stat strong {{ display:block; font-size:22px; }} .stat span {{ color:var(--muted); }}
    .legend {{ margin:18px 2px; color:var(--muted); }}
    .claim {{ margin:14px 0; padding:20px; }} .claim-top {{ display:flex;
      align-items:flex-start; gap:10px; justify-content:space-between; }}
    .claim h2 {{ margin:0; font-size:17px; }} .badge {{ white-space:nowrap; padding:4px 9px;
      border-radius:999px; font-size:12px; font-weight:650; background:#edf1f7; }}
    .linked {{ color:#12653e; background:#e5f6ec; }} .weak_match {{ color:#805400;
      background:#fff2cc; }} .uncited,.unknown_source,.flagged {{ color:#982c2c;
      background:#fee8e7; }} .citations {{ color:var(--accent); margin:8px 0 0; }}
    .evidence {{ margin-top:14px; padding-top:14px; border-top:1px solid var(--line); }}
    .source {{ font-weight:650; }} .source a {{ color:var(--accent); }}
    blockquote {{ margin:8px 0; padding:10px 12px; border-left:3px solid #9aacd5;
      background:#f8faff; border-radius:4px; }}
    .score,.issue {{ color:var(--muted); font-size:13px; }}
    .issue {{ color:#8d3131; }} .empty {{ padding:24px; }}
    @media (max-width:640px) {{ .claim-top {{ display:block; }} .badge {{ display:inline-block;
      margin-top:8px; }} main {{ width:min(100% - 20px,1100px); margin-top:10px; }} }}
  </style>
</head>
<body><main>
  <header>
    <h1>声明级证据检查</h1>
    <p class="question">{escape(report.question)}</p>
    {knowledge}
    <div class="stats">
      {_stat("声明", summary.total_claims)}
      {_stat("引用覆盖", _percent(summary.citation_coverage))}
      {_stat("原文关联", _percent(summary.lexical_link_rate))}
      {_stat("被标记的声明", summary.flagged_claims)}
    </div>
  </header>
  <p class="legend">“原文关联”是确定性的词汇重合指标，不代表独立事实判定；
    语义风险由验证器标记单独展示。</p>
  {warning_card}
  {cards}
</main></body></html>"""


def _render_claim(record: ClaimEvidenceRecord) -> str:
    citation_text = ", ".join(record.citation_ids) if record.citation_ids else "无"
    evidence = "".join(
        f"""<div class="evidence">
          <div class="source">{escape(item.source_id)} · {escape(item.source_title)} ·
            <a href="{escape(str(item.source_url), quote=True)}" target="_blank"
              rel="noopener noreferrer">打开来源</a>
          </div>
          <blockquote>{escape(item.excerpt)}</blockquote>
          <div class="score">词汇重合：{item.lexical_overlap:.1%} · {_RELATIONS[item.relation]}
          · {_location(item)}</div>
        </div>"""
        for item in record.evidence
    )
    issues = "".join(
        f'<p class="issue">{escape(issue.severity.upper())}：{escape(issue.reason)}</p>'
        for issue in record.verifier_issues
    )
    label = _STATUS_LABELS[record.status]
    return f"""<section class="claim">
      <div class="claim-top">
        <h2>{escape(record.claim_id)} · {escape(record.claim_text)}</h2>
        <span class="badge {record.status}">{label}</span>
      </div>
      <p class="citations">引用：{escape(citation_text)}</p>
      {issues}{evidence}
    </section>"""


def _stat(label: str, value: object) -> str:
    return (
        f'<div class="stat"><strong>{escape(str(value))}</strong><span>{escape(label)}</span></div>'
    )


def _percent(value: float) -> str:
    return f"{value:.0%}"
