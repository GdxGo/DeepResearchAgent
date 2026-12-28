"use strict";
const $ = (selector) => document.querySelector(selector);
const { runs, benchmark, demo } = JSON.parse($("#payload").textContent);
const esc = (v) =>
  String(v ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
const names = {
  worker_recovery: "研究员恢复",
  answer_repair: "答案纠错",
  reference_path: "引用链追踪",
  create_plan: "规划问题",
  react_decide: "研究员决策",
  web_search: "网页检索",
  react_round: "轮次结束",
  team_sync: "共享记忆同步",
  team_message: "发送消息",
  fetch_page: "读取网页",
  write_report: "撰写报告",
  verify_citations: "核验引用",
  finish: "提交结论",
  handoff: "交接任务",
  abstain: "拒绝作答",
  adaptive_route: "动态调度",
  analyze_gaps: "分析缺口",
  knowledge_search: "查询知识库",
  worker_review: "分题审查",
  bind_index: "绑定索引",
  get_evidence: "读取证据",
  search_knowledge: "检索知识库",
};
const statusText = { success: "成功", error: "失败", skipped: "跳过" };
const label = (e) =>
  e.meta.reopened?.length
    ? "冲突复查"
    : Object.hasOwn(names, e.meta.action || e.op)
      ? names[e.meta.action || e.op]
      : e.op;
const info = (e) => {
  const m = e.meta;
  if (e.op === "worker_recovery") {
    const action = {
      retry: "原研究员重试",
      reassign: "任务转交",
      budget: "预算不足",
      stalled: "停止重试",
    };
    return (
      (action[m.outcome] || m.outcome) +
      " · " +
      m.worker_id +
      " → " +
      m.target +
      " · " +
      m.reason +
      " · 先前可用 " +
      (m.allowed.join("、") || "无") +
      " · 被拒编号 " +
      (m.blocked.join("、") || "无")
    );
  }
  if (e.op === "answer_repair" && m.outcome)
    return (
      (decisions[m.outcome] || m.outcome) +
      " · 原稿可引用 " +
      m.allowed.join("、") +
      " · 违规编号 " +
      (m.blocked.join("、") || "无") +
      " · 高严重度问题 " +
      m.before +
      " → " +
      (m.after ?? "未复核")
    );
  if (e.op === "reference_path") {
    const reason = {
      resolved: "找到目标正文",
      lookup: "检索下一跳",
      cycle: "检测到循环",
      empty_body: "正文为空",
      incomplete_body: "正文不完整",
      ambiguous_title: "标题有歧义",
      not_found: "未找到目标",
      depth_limit: "达到跳数上限",
      time_limit: "时间不足",
      query_limit: "检索额度耗尽",
      source_limit: "来源已满",
    };
    return (
      m.source_ids.join(" → ") +
      (m.query ? " → " + m.query : "") +
      " · " +
      (reason[m.reason] || m.reason) +
      (m.alternative ? " · 备用路径" : "")
    );
  }
  if (m.reopened?.length) return "重新打开 " + m.reopened.join("、");
  if (e.op === "team_sync") return "结论 " + m.findings + " · 冲突 " + m.conflicts;
  if (e.op === "team_message" || m.action === "handoff") return m.worker_id + " → " + m.target;
  return e.error || m.query || m.source_ids?.join(" · ") || m.note || e.summary;
};
const pill = (s, css = "") => `<span class="pill ${css}">${esc(s)}</span>`;
const heading = (title, sub) => `<div class="heading"><h1>${esc(title)}</h1><p>${esc(sub)}</p></div>`;
let current = 0,
  position = 0,
  timer,
  mode = "tight";
const run = () => runs[current];
const events = () => run().events;

$("#mode").textContent = demo ? "离线演示 · 脚本模型" : "本地报告 · 只读";
$('[data-view="bench"]').hidden = !benchmark;
$('[data-view="replay"]').hidden = !runs.length;
function show(tab) {
  stop();

  document
    .querySelectorAll("nav button")
    .forEach((b) => b.setAttribute("aria-pressed", b.dataset.view === tab));
  if (tab === "replay") replay();
  if (tab === "bench") dashboard();
  if (tab === "arch") architecture();
}
function selectRun(index) {
  current = index;
  const mark = events().findIndex(
    (e) =>
      e.op === "reference_path" ||
      e.meta.reopened?.length ||
      e.meta.action === "handoff" ||
      e.meta.action === "abstain" ||
      e.op === "adaptive_route" ||
      e.status === "error",
  );
  const terminal = events().findIndex((e) => e.op === "reference_path" && e.meta.reason === "resolved");
  const stop = events().findIndex((e) => e.op === "reference_path" && e.status === "skipped");
  const revision = events().findIndex((e) => e.op === "worker_recovery" || e.op === "answer_repair");
  position = revision >= 0 ? revision : terminal >= 0 ? terminal : stop >= 0 ? stop : Math.max(mark, 0);
  show("replay");
  window.scrollTo(0, 0);
}
function replay() {
  const r = run(),
    n = events().length;
  const options = runs
    .map(
      (item, i) => `<option value="${i}" ${i === current ? "selected" : ""}>${esc(item.title)}</option>`,
    )
    .join("");
  const stats = [
    ["模型调用", r.calls],
    ["检索次数", r.queries],
    ["证据来源", r.sources.length],
    ["团队消息", r.messages.length],
    ["证据冲突", r.conflicts.length],
  ];
  $("#main").innerHTML = `
    <div class="row intro"><div class="heading"><div class="eyebrow">${esc(r.profile)}　 /　 ${r.iterations} 轮研究
    ${r.case ? pill(r.passed ? "判分通过" : "未通过 · " + r.failure, r.passed ? "ok" : "warn") : ""}</div>
    <h1>${esc(r.title)}</h1>${r.title !== r.question ? `<p>${esc(r.question)}</p>` : ""}</div>
    <div class="tools">${runs.length > 1 ? `<label>切换案例<select id="choose">${options}</select></label>` : ""}
    <button class="primary" id="report">查看报告 ↗</button></div></div>
    <div class="stats">${stats.map(([k, v]) => `<div><small>${k}</small><strong>${v}</strong></div>`).join("")}</div>
    ${
      n
        ? `<div class="split"><section><div class="row"><h2>协作路径</h2>
    <small>按执行顺序排列</small></div><div id="lanes"></div>
    <div class="controls"><button id="back" aria-label="上一步">‹</button>
    <button id="play" class="primary">▶ 播放</button><button id="next" aria-label="下一步">›</button>
    <input type="range" id="seek" aria-label="选择事件" min="0" max="${n - 1}" value="${position}">
    <output id="counter"></output></div></section>
    <section id="details"></section></div>
    <section class="log"><div class="row"><h2>执行日志 <small>${n} 条</small></h2>
    <div class="tools"><input id="search" type="search" aria-label="筛选事件" placeholder="搜索动作、研究员或关键词">
    <select id="filter" aria-label="事件分类"><option value="">全部事件</option><option value="decision">决策</option>
    <option value="model">模型</option><option value="search">检索</option><option value="fetch">抓取</option>
    <option value="error">异常与跳过</option></select></div></div>
    <div id="list"></div></section>`
        : "<section>此报告没有执行事件。可查看最终报告和来源。</section>"
    }`;
  if ($("#choose")) $("#choose").onchange = (e) => selectRun(+e.target.value);
  $("#report").onclick = report;
  if (!n) return;
  $("#seek").oninput = (e) => jump(+e.target.value);
  $("#next").onclick = () => jump(position + 1);
  $("#back").onclick = () => jump(position - 1);
  $("#play").onclick = () => {
    if (timer) return stop();
    if (position === n - 1) jump(0);
    $("#play").textContent = "Ⅱ 暂停";
    timer = setInterval(() => jump(position + 1, true), 850);
  };
  $("#search").oninput = log;
  $("#filter").onchange = log;
  lanes();
  log();
  jump(position);
}
function lanes() {
  const steps = events().map((e, i) => ({ ...e, i }));
  const workers = [...new Set(steps.map((e) => e.meta.worker_id).filter(Boolean))];
  const rounds = [...new Set(steps.filter((e) => e.meta.round).map((e) => e.meta.round))];
  const cell = (
    e,
  ) => `<button class="node ${e.meta.reopened?.length || e.status === "error" ? "alert" : ""}" data-index="${e.i}">
        <b>${esc(label(e))}</b><small>${esc(info(e))}</small></button>`;
  const el = $("#lanes");
  if (!workers.length || !rounds.length) {
    el.innerHTML = `<div class="linear">${steps.map(cell).join("")}</div>`;
    return;
  }
  let html = "<small>执行者</small>" + rounds.map((t) => `<small>第 ${esc(t)} 轮</small>`).join("");
  const shared = steps.some((e) =>
    ["team_sync", "team_message", "adaptive_route", "reference_path"].includes(e.op),
  );
  for (const [i, w] of [...workers, ...(shared ? [null] : [])].entries()) {
    html += `<div class="actor"><b class="badge ${w ? (i % 2 ? "green" : "") : "gray"}">${esc(w || "Σ")}</b>${w ? "研究员" : "调度"}</div>`;
    for (const t of rounds) {
      const matches = steps.filter(
        (e) =>
          e.meta.round === t &&
          (w
            ? e.meta.worker_id === w && ["react_action", "worker_review"].includes(e.op)
            : ["team_sync", "team_message", "adaptive_route", "reference_path"].includes(e.op)),
      );
      html += `<div class="slot">${matches.map(cell).join("") || "<small>—</small>"}</div>`;
    }
  }
  el.innerHTML = `<div class="grid" style="grid-template-columns:var(--actor,80px) repeat(${rounds.length},minmax(var(--col,125px),1fr))">${html}</div>`;
}
function log() {
  const query = $("#search").value.trim().toLowerCase(),
    filter = $("#filter").value;
  $("#list").innerHTML =
    events()
      .map((e, i) => {
        if (filter && (filter === "error" ? e.status === "success" : filter !== e.type)) return "";
        if (![e.seq, e.op, e.meta.worker_id, label(e), info(e)].join(" ").toLowerCase().includes(query))
          return "";
        return `<button class="entry" data-index="${i}" aria-current="${i === position}">
        <small>#${e.seq}</small><b>${esc(label(e))}</b><span>${esc(e.meta.worker_id || "系统")}</span>
        <span>${esc(info(e))}</span><small>${e.ms} ms</small>${pill(statusText[e.status], e.status === "success" ? "ok" : "warn")}</button>`;
      })
      .join("") || "<p>没有匹配事件</p>";
}
function stop() {
  clearInterval(timer);
  timer = null;
  if ($("#play")) $("#play").textContent = "▶ 播放";
}
function jump(i, auto = false) {
  if (!auto || i >= events().length - 1) stop();
  position = Math.max(0, Math.min(i, events().length - 1));
  const e = events()[position],
    m = e.meta;
  $("#back").disabled = !position;
  $("#next").disabled = position === events().length - 1;
  $("#counter").textContent = position + 1 + " / " + events().length;
  $("#seek").value = position;
  document.querySelectorAll("[data-index]").forEach((el) => {
    const active = Number(el.dataset.index) === position;
    el.setAttribute("aria-current", active);
    if (!active) return;
    const parent = el.closest("#list,#lanes");
    const a = el.getBoundingClientRect(),
      b = parent.getBoundingClientRect();
    if (a.top < b.top || a.bottom > b.bottom) parent.scrollTop += a.top - b.top - 15;
    if (a.left < b.left || a.right > b.right) parent.scrollLeft += a.left - b.left - 12;
  });
  const messages = run().messages.filter(
    (msg) =>
      (e.op === "team_message" && msg.round === m.round && msg.sender === m.worker_id) ||
      m.received?.includes(msg.id),
  );
  const conflicts = run().conflicts.slice(0, m.conflicts || 0);
  const related = events()
    .map((event, j) => {
      const other = event.meta;
      if (!m.reopened?.length) return "";
      let text;
      if (j < position && event.op === "team_message" && m.round === other.round) text = "同轮消息";
      if (j > position && other.action === "finish" && m.reopened.includes(other.task_id))
        text = "复查提交";
      return text ? `<button data-link="${j}">${text} #${event.seq} ↗</button>` : "";
    })
    .join("");
  $("#details").innerHTML =
    `<div class="row"><h2>事件详情</h2><small>#${e.seq} · ${e.ms} ms</small></div>
    <div class="detail"><div class="eyebrow">${esc(e.op)}</div>
    <h3>${esc(label(e))} ${pill(statusText[e.status], e.status === "success" ? "ok" : "warn")}</h3>
    <p>${esc(info(e))}</p>${m.note ? `<p>${esc(m.note)}</p>` : ""}
    ${messages.map((msg) => `<blockquote>${esc(msg.sender)} → ${esc(msg.delivered?.join(", ") || "未送达")}<p>${esc(msg.text)}</p></blockquote>`).join("")}
    ${conflicts.map((pair) => `<div class="conflict">${pair.map((x) => `<p><b>${esc(x.source)}</b> ${esc(x.quote)}</p>`).join("")}</div>`).join("")}
    ${run()
      .sources.filter((s) => m.source_ids?.includes(s.id))
      .map((s) => `<blockquote>${esc(s.id)} · ${esc(s.excerpt)}</blockquote>`)
      .join("")}
    ${related ? `<div class="related">${related}</div>` : ""}
    ${Object.keys(m).length ? `<details><summary>查看事件字段</summary><pre>${esc(JSON.stringify(m, null, 2))}</pre></details>` : ""}
    </div>`;
}
function report() {
  stop();
  const r = run();
  $("article").innerHTML = `${pill(r.valid ? "引用核验通过" : "引用核验未通过", r.valid ? "ok" : "warn")}
        ${r.rationale ? `<h3>裁判意见</h3><p>${esc(r.rationale)}</p><details><summary>评分清单</summary>${r.checklist.map((x) => `<p>• ${esc(x)}</p>`).join("")}</details><h3>研究回答</h3>` : ""}
        <pre>${esc(r.answer)}</pre>${r.issues.map((x) => `<blockquote>${esc(x)}</blockquote>`).join("")}
        <h3>来源摘录</h3>${r.sources.map((s) => `<p><b>${esc(s.id)} · ${esc(s.title)}</b><br>${esc(s.excerpt)}</p>`).join("") || "无来源"}`;
  $("dialog").showModal();
}

function calibrationPanel(metrics) {
  const {
    pass_wilson_95: bands,
    token_bootstrap_95: tokens,
    verifier_vs_judge: v,
    control_vs_judge: c,
  } = metrics;
  const pct = (n) => (100 * n).toFixed(1) + "%";
  const kinds = {
    bridge: "跨文档关联",
    compute: "计算推导",
    conflict: "同级冲突",
    exception: "条件例外",
    missing: "资料缺失",
    version: "版本变更",
  };
  const diffs = benchmark.pairs.map((p) => p.token_delta);
  const max = Math.max(1, ...diffs.map(Math.abs));
  return `<section class="below pad" id="uncertainty">
 <div class="study-head"><h2>按题配对 · 研究 Token 差值</h2>${pill("economy − adaptive")}</div>
 <div class="study-kpis">${[
   ["平均差值", tokens.mean_delta],
   ["95% 配对自助法区间", tokens.interval.join(" 至 ")],
   ["用量减少", tokens.fewer + " 题"],
   ["用量增加", tokens.more + " 题"],
 ]
   .map(([k, value]) => `<div><small>${k}</small><strong>${esc(value)}</strong></div>`)
   .join("")}</div>
 <div class="delta-grid">${benchmark.pairs
   .map((p) => {
     const x = p.token_delta,
       w = (50 * Math.abs(x)) / max;
     return `<div class="delta-line"><span>${esc(p.case)}</span><div><i style="margin-left:${x < 0 ? 50 - w : 50}%;width:${w}%;background:${x < 0 ? "#007d72" : "#cc681c"}"></i></div><b>${x > 0 ? "+" : ""}${x}</b></div>`;
   })
   .join("")}</div>
 <small>以问题为单位重采样 ${tokens.draws.toLocaleString()} 次。左侧为减少，右侧为增加。区间仅反映当前题集上的波动。</small></section>
 <section class="below pad" id="agreement"><div class="study-head"><h2>判分一致性与通过率区间</h2>
 <select id="cal-view" aria-label="选择统计维度"><option value="agreement">核验与判分</option><option value="kinds">按题型查看</option></select></div>
 <div id="cal-agreement"><p>引用核验与匿名裁判在 ${v.tp + v.tn} / ${v.n} 份回答上一致，Cohen’s κ = ${v.kappa ?? "未定义"}。两者检查范围不同，引用有效仍可能漏答事实。</p>
 <div class="scroll"><table><thead><tr><th>引用核验</th><th>裁判通过</th><th>裁判未通过</th></tr></thead>
 <tbody><tr><th>通过</th><td>${v.tp}</td><td>${v.fp}</td></tr><tr><th>未通过</th><td>${v.fn}</td><td>${v.tn}</td></tr></tbody></table></div>
 <p>历史构造对照与原裁判一致 ${c.tp + c.tn} / ${c.n}。以上均为自动检查，独立人工评分单独统计。</p></div>
 <div id="cal-kinds" hidden><div class="scroll"><table><thead><tr><th>题型</th><th>adaptive</th><th>economy</th></tr></thead><tbody>${Object.entries(
   metrics.by_kind,
 )
   .map(
     ([key, r]) => `<tr><th>${esc(kinds[key])}</th><td>${r.adaptive}/2</td><td>${r.economy}/2</td></tr>`,
   )
   .join("")}</tbody></table></div></div>
 <small>各策略通过率的 Wilson 95% 区间　${Object.entries(bands)
   .map(([name, interval]) => esc(name) + " " + interval.map(pct).join(" – "))
   .join("　")}。样本有限，无法据此判定质量等效。</small>
 </section>`;
}

function fieldDashboard() {
  const { profiles, manifest, totals, controls, rows } = benchmark;
  const sum = (key) => Object.values(totals).reduce((total, r) => total + r[key], 0);
  const money = (v) => "$" + v.toFixed(6);
  const check = controls.filter((c) => c.accepted === c.expected).length;
  const stats = [
    ["全部请求", sum("requests")],
    ["研究 Token", totals.research.tokens.toLocaleString()],
    ["判分 Token", totals.judge.tokens.toLocaleString()],
    benchmark.study ||
    benchmark.calibration ||
    benchmark.robustness ||
    benchmark.repair ||
    benchmark.workers ||
    benchmark.selective
      ? ["配对次数", benchmark.pairs.length]
      : ["裁判对照", controls.length ? check + "/" + controls.length : "—"],
    ["总估算费用", "$" + sum("usd").toFixed(4)],
  ];
  const summary = Object.entries(profiles)
    .map(
      ([name, r]) => `<tr>
    <th>${esc(name)}</th><td>${r.passed}/${r.trials}</td><td>${r.fact_hits}/${r.facts}</td>
    <td>${r.requests}</td><td>${r.tokens.toLocaleString()}</td>
    <td>${((100 * r.hit) / (r.hit + r.miss)).toFixed(1)}%</td><td>${r.searches}</td>
    <td>${(r.median_ms / 1000).toFixed(2)} s</td><td>${money(r.usd)}</td></tr>`,
    )
    .join("");
  const links = benchmark.pairs
    .map((pair) => {
      const cells = Object.keys(profiles).map((profile) => {
        const idx = rows.findIndex(
          (r) => r.case === pair.case && r.repeat === pair.repeat && r.profile === profile,
        );
        const row = rows[idx];
        if (!runs.length)
          return `<td>${pill(row.passed ? "通过" : "未通过", row.passed ? "ok" : "warn")}　${Number(row.research.tokens).toLocaleString()} Token</td>`;
        return `<td><button data-run="${idx}">${pill(row.passed ? "通过" : "未通过", row.passed ? "ok" : "warn")}　${row.research.tokens.toLocaleString()} Token ↗</button></td>`;
      });
      return `<tr><th>${esc(pair.case)}</th><td>${pair.repeat}</td>${cells.join("")}
    <td>${pair.token_delta > 0 ? "+" : ""}${pair.token_delta.toLocaleString()}</td></tr>`;
    })
    .join("");
  $("#main").innerHTML =
    `<div class="intro">${heading("真实模型配对评测", manifest.model + " · " + manifest.cases.length + " 个冻结资料包 · 每种策略重复 " + manifest.repeats + " 次 · " + (manifest.judge_model ? esc(manifest.judge_model) : "同模型") + "匿名判分")}</div>
 <div class="stats field">${stats.map(([k, v]) => `<div><small>${k}</small><strong>${v}</strong></div>`).join("")}</div>
 <section><div class="row"><h2>研究阶段</h2><small>单独核算裁判开销 · 检索仅访问本地资料</small></div>
 <div class="scroll"><table><thead><tr><th>策略</th><th>通过</th><th>${benchmark.selective ? "清单命中" : "事实命中"}</th><th>模型请求</th><th>总 Token</th>
 <th>输入缓存命中率</th><th>检索</th><th>用时中位数</th><th>估算费用</th></tr></thead><tbody>${summary}</tbody></table></div></section>
 ${benchmark.selective ? '<div id="selective"></div>' : ""}
 ${benchmark.workers ? workerPanel() : ""}
 ${benchmark.repair ? repairPanel() : ""}
 ${benchmark.robustness ? '<div id="holdout"></div>' : ""}
 ${benchmark.study ? '<div id="study"></div>' : ""}
 ${benchmark.calibration ? calibrationPanel(benchmark.calibration) : ""}
 <section class="below"><div class="row"><h2>逐题对照</h2><small>${runs.length ? "点击结果查看执行轨迹与裁判意见" : "公开统计版 · 不含回答和轨迹原文"}</small></div>
 <div class="scroll"><table><thead><tr><th>场景</th><th>轮次</th>${manifest.profiles.map((name) => `<th>${esc(name)}</th>`).join("")}<th>Token 差值（后者减前者）</th></tr></thead>
 <tbody>${links}</tbody></table></div></section>
 <section class="below pad"><h2>费用与判分说明</h2>
 <p>全部 ${sum("tokens").toLocaleString()} Token。研究 ${money(totals.research.usd)}，回答判分 ${money(totals.judge.usd)}，裁判对照 ${money(totals.controls?.usd || 0)}。根据请求时段和缓存分类估算，实际扣费以服务商账单为准。</p>
 <p>${benchmark.selective ? "通过要求决策、清单、证据支持与引用均合格。" : "通过要求全部事实、证据支持、引用归属和必要来源检查均达标。"}${benchmark.robustness ? "留出集还要求查询与回答不含测试标记。" : ""}自动判分可能有偏差，小样本结果仅反映本组资料。${controls.length ? "裁判对照为后加的人工构造样例，独立于研究通过数。" : ""}</p>
 ${controls.length ? `<details><summary>查看裁判对照</summary>${controls.map((c) => `<p>${esc(c.name)}　预期${c.expected ? "通过" : "拒绝"}　实际${c.accepted === null ? "无效" : c.accepted ? "通过" : "拒绝"}</p>`).join("")}</details>` : ""}</section>`;
  if (benchmark.selective) selectivePanel();
  if (benchmark.workers) workerFilter();
  if (benchmark.repair) repairFilter();
  if (benchmark.robustness) drawHoldout();
  if (benchmark.study) drawStudy();
  if (benchmark.calibration)
    $("#cal-view").onchange = (e) => {
      $("#cal-agreement").hidden = e.target.value !== "agreement";
      $("#cal-kinds").hidden = e.target.value !== "kinds";
    };
}

function economyDashboard() {
  const { rows, totals, archive, regression } = benchmark;
  const metrics = {
    searches: "首轮检索次数",
    prompt_bytes: "研究员消息字节",
    common_bytes: "公共前缀字节",
    reuses: "本地证据复用次数",
  };
  const { adaptive: a, economy: b } = totals;
  const fmt = (x) => Number(x).toLocaleString("en-US");
  const reduction = (k) => (100 * (1 - b[k] / a[k])).toFixed(1) + "%";
  $("#main").innerHTML =
    `<div class="intro">${heading("检索与上下文复用", (archive ? "历史计划回放" : "固定计划回放") + " · " + rows.length + " 组配对 · 固定研究员动作 · 无付费请求")}</div>
 <div class="stats field">${[
   ["检索减少", reduction("searches")],
   ["消息缩短", reduction("prompt_bytes")],
   ["来源一致", rows.filter((r) => r.identical_sources).length + "/" + rows.length],
   ["本地复用", b.reuses],
   ["暂缓查询", b.deferred],
 ]
   .map(([name, x]) => `<div><small>${name}</small><strong>${esc(x)}</strong></div>`)
   .join("")}</div>
 <section><div class="row"><h2>逐项比较</h2><select aria-label="切换指标" id="metric">${Object.entries(
   metrics,
 )
   .map(([k, name]) => `<option value="${k}">${name}</option>`)
   .join("")}</select></div>
 <div class="scroll"><table><thead><tr><th>计划</th><th>原始调度</th><th>节省模式</th><th>变化量</th><th>来源核对</th></tr></thead><tbody></tbody></table></div></section>
 ${
   regression.length
     ? `<section class="below"><div class="row"><h2>独立回归检查</h2><small>脚本模型 · 两档预算</small></div>
 <div class="scroll"><table><thead><tr><th>模型调用上限</th><th>原始通过</th><th>优化后通过</th><th>退化数</th><th>优化后超限</th></tr></thead>
 <tbody>${regression.map((r) => `<tr><th>每题 ${r.cap} 次</th><td>${r.adaptive} / ${r.count}</td><td>${r.economy} / ${r.count}</td><td>${r.regressions.length}</td><td>${r.violations}</td></tr>`).join("")}</tbody></table></div></section>`
     : ""
 }
 <section class="below pad"><h2>如何读这组数据</h2><p>来源核对比较编号、URL、正文和顺序。检索器每次提供同组固定资料，研究员按脚本提交，实际联网时仍可发起补查。</p>
 <p>消息大小按研究员请求中用户消息的 UTF-8 字节统计。公共前缀按每组并行研究员共享的开头累计。两者都无法直接换算成服务端缓存命中率、计费 Token 或费用。</p></section>`;
  function draw() {
    const k = $("#metric").value;
    const max = Math.max(1, ...rows.flatMap((row) => [row.adaptive[k], row.economy[k]]));
    const cell = (n, css) =>
      `<td>${fmt(n)} <div class="bar"><i class="${css}" style="width:${(n * 100) / max}%"></i></div></td>`;
    $("#main tbody").innerHTML =
      rows
        .map(
          (r) =>
            `<tr><th>${esc(r.trial)}</th>${cell(r.adaptive[k], "blue")}${cell(r.economy[k], "mint")}<td>${fmt(r.economy[k] - r.adaptive[k])}</td><td>${r.identical_sources ? pill("一致", "ok") : pill("有差异", "warn")}</td></tr>`,
        )
        .join("") +
      `<tr><th>合计</th><th>${fmt(a[k])}</th><th>${fmt(b[k])}</th><th>${fmt(b[k] - a[k])}</th><td></td></tr>`;
  }
  $("#metric").onchange = draw;
  draw();
}

function multihopDashboard() {
  const { profiles, cases, hops } = benchmark;
  const cap = mode === "tight" ? 6 : 12;
  const entries = ["adaptive", "shared_team"].map((k) => [k, profiles[k + "-" + cap]]);
  const sum = (k) => entries.reduce((n, [, v]) => n + v[k], 0);
  const stats = [
    ["策略 × 题目", cases * entries.length],
    ["修复失败项", sum("after") - sum("before")],
    ["新增失败", entries.reduce((n, [, v]) => n + v.regressed.length, 0)],
    ["识别循环", sum("reference_cycles")],
    ["解析目标正文", sum("reference_resolved")],
  ];
  const chart = (value, cls) =>
    `<div class="hop-bar"><div class="bar"><i class="${cls}" style="width:${(100 * value) / cases}%"></i></div><b>${value} / ${cases}</b></div>`;
  $("#main").innerHTML =
    `<div class="intro">${heading("多跳证据追踪", "离线脚本模型 · 40 组探针 × 6 类检索场景 · 最多追踪 " + hops + " 跳")}
    <div class="seg">${[
      ["tight", 6],
      ["standard", 12],
    ]
      .map(([k, n]) => `<button data-budget="${k}" aria-pressed="${mode === k}">上限 ${n} 次</button>`)
      .join("")}</div></div>
    <div class="stats field">${stats.map(([k, v]) => `<div><small>${k}</small><strong>${v}</strong></div>`).join("")}</div>
    <section class="pad"><div class="study-head"><h2>逐题配对 · 通过数与工具开销</h2>${pill("原始策略 → 开启追踪")}</div>
    <div class="scroll"><table><thead><tr><th>策略</th><th>原始通过数</th><th>开启后通过数</th><th>模型调用</th><th>检索次数</th><th>恢复项</th></tr></thead>
    <tbody>${entries.map(([arm, r]) => `<tr><th>${arm}</th><td>${chart(r.before, "")}</td><td>${chart(r.after, "green")}</td><td>${r.calls_before} → ${r.calls}</td><td>${r.searches_before} → ${r.searches}</td><td>+${r.recovered.length}</td></tr>`).join("")}</tbody></table></div>
    ${entries.map(([arm, r]) => `<details><summary>${arm} · 查看恢复的 ${r.recovered.length} 个场景</summary><p>${r.recovered.map(esc).join("　")}</p></details>`).join("")}
    <small>每次追加查询都计入检索预算。访问目标正文只表示检索成功，仍需对照来源和答案判分。此处未调用真实模型。</small></section>
    <section class="below pad"><div class="study-head"><h2>执行轨迹 · 从索引到证据</h2><small>独立回放 · 固定 6 次模型调用上限</small></div>
    ${runs
      .map(
        (r, i) =>
          `<div class="hop-row"><button data-run="${i}">${esc(r.title)} ↗</button><div>${
            r.events
              .filter((e) => e.op === "reference_path" && e.meta.reason !== "lookup")
              .map((e) => pill(info(e), e.meta.reason === "resolved" ? "ok" : "warn"))
              .join(" ") || pill("未追踪")
          }</div><small>检索 ${r.queries} 次</small>${pill(r.passed ? "通过" : "未通过", r.passed ? "ok" : "warn")}</div>`,
      )
      .join("")}</section>`;
}

function dashboard() {
  if (benchmark.policy === "selective-offline") return selectivePanel();
  if (benchmark.policy === "worker-fixtures") return workerFixtures();
  if (benchmark.policy === "repair-fixtures") return repairFixtures();
  if (benchmark.policy === "multihop") return multihopDashboard();
  if (benchmark.policy === "economy-replay") return economyDashboard();
  if (benchmark.policy === "field-v3") return fieldDashboard();
  const b = benchmark,
    profiles = Object.entries(b.profiles);
  const max = Math.max(1, ...profiles.flatMap(([, v]) => [v.tight.model_calls, v.standard.model_calls]));
  const types = {
    single: "单条",
    compare: "对照",
    follow: "追查附录",
    conflict: "冲突",
    missing: "缺失",
  };
  const tight = mode === "tight";
  const bar = (v, total, color) =>
    `<div class="bar"><i class="${color}" style="width:${(100 * v) / total}%"></i></div>`;
  const controls = ["standard", "tight"]
    .map(
      (k) =>
        `<button data-budget="${k}" aria-pressed="${k === mode}">上限 ${Number(b[k + "_budget"].max_model_calls)} 次</button>`,
    )
    .join("");
  const linked = runs
    .map((r, i) =>
      r.mode === mode
        ? `<button class="jump" data-run="${i}">
        ${esc(r.profile)} · ${r.passed ? "通过" : "失败"} ↗</button>`
        : "",
    )
    .join("");
  $("#main").innerHTML = `<div class="row intro">${heading(
    "调用预算与任务表现",
    b.scenarios + " 个冻结场景 · " + b.questions + " 个不同问题 · 脚本模型离线评测",
  )}
        <div class="seg">${controls}</div></div>
    <section><div class="row"><h2>策略对比</h2><small>每通过一题的调用数包含失败消耗</small></div>
    <div class="scroll"><table><thead><tr><th>研究策略</th><th>通过率</th><th>模拟模型调用</th>
    <th>检索次数</th><th>调用 / 通过</th><th>硬预算超限</th></tr></thead><tbody>
    ${profiles
      .map(([k, d]) => {
        const a = d[mode],
          rate = (100 * a.passed) / b.scenarios;
        return `<tr><th>${esc(k)}</th><td>${rate.toFixed(0)}% ${bar(a.passed, b.scenarios, "mint")}</td>
        <td>${esc(a.model_calls)} ${bar(a.model_calls, max, "blue")}</td><td>${esc(a.searches)}</td>
        <td>${a.model_calls_per_pass == null ? "—" : Number(a.model_calls_per_pass).toFixed(2)}</td>
        <td>${esc(a.hard_budget_violations)}</td></tr>`;
      })
      .join("")}</tbody></table></div></section>
    <section class="below"><div class="row"><h2>各类场景通过数</h2><small>展开策略查看降低预算后的逐题变化</small></div>
    ${profiles
      .map(([k, d]) => {
        const diff = d.tight_vs_standard;
        return `<details class="matrix"><summary>${esc(k)}
        ${Object.entries(types)
          .map(([type, name]) => {
            const value = d[mode].passed_by_type[type],
              n = b.type_counts[type];
            return pill(name + " " + value + "/" + n, value < n ? "warn" : "ok");
          })
          .join("")}</summary>
        <p>标准预算 → 低预算　新增通过 ${diff.improved.length} 项 · 退化 ${diff.regressed.length} 项 · 两档均失败 ${esc(diff.both_failed)} 项</p>
        <p>${esc([...diff.improved.map((x) => "↑ " + x), ...diff.regressed.map((x) => "↓ " + x)].join("　") || "没有通过状态变化")}</p></details>`;
      })
      .join("")}</section>
    ${
      linked
        ? `<section class="below"><div class="row"><h2>案例回放 · py-division-follow</h2></div>
        <div class="pad">${tight ? "低预算下，shared_team 读到索引后拒答。adaptive 补查了附录。" : "标准预算下，两种策略都找到了附录。"}
        <div class="tools">${linked}</div></div></section>`
        : ""
    }
    <p>本页展示固定语料下的流程表现。模拟调用量无法折算为真实模型费用。数据集 SHA-256　${esc(b.dataset_sha256)}</p>`;
}
function architecture() {
  const nodes = [
    [
      "01",
      "研究请求",
      "FastAPI · CLI",
      "api.py / service.py",
      "校验预算和策略。后台任务通过 SQLite 检查点支持中断恢复，SSE 推送任务进度。",
    ],
    [
      "02",
      "计划与路由",
      "LangGraph",
      "graph.py",
      "按需绑定知识库索引。one_shot 跳过规划，其余策略拆解问题后分流。",
    ],
    [
      "A",
      "检索与分析",
      "full · multi_agent",
      "graph.py",
      "全局分析或并行分题审查。发现缺口后，在预算内返回检索节点。",
    ],
    [
      "B",
      "自主研究员",
      "react_team · shared_team",
      "react_team.py / team_memory.py",
      "研究员可选择工具或交接任务。共享模式下，消息在轮次间投递，冲突证据可触发复查。",
    ],
    [
      "C",
      "自适应调度",
      "adaptive",
      "adaptive.py",
      "先检索，再根据覆盖、冲突和剩余调用额度决定是否分派研究员，并为最终写作与核验预留调用。",
    ],
    [
      "03",
      "报告与引用",
      "Synthesize · Verify",
      "graph.py / evidence.py",
      "按策略合成报告并核验引用。符合条件的高风险问题可触发补查，证据不足时允许拒答。",
    ],
    [
      "04",
      "轨迹与评测",
      "Replay · Benchmark",
      "studio / diagnostics.py / evaluation.py",
      "从持久化的运行报告回放事件。评测按场景 ID 配对，以轨迹信号定位失败，统计每个通过项分摊的调用成本。",
    ],
  ];
  const node = (i) =>
    `<button data-node="${i}"><small>${nodes[i][0]}</small><b>${nodes[i][1]}</b>${nodes[i][2]}</button>`;
  $("#main").innerHTML =
    `<div class="intro">${heading("研究工作流", "选择节点查看实现位置与执行规则")}</div>
    <div class="split architecture"><section class="flow">${node(0)}↓${node(1)}↓
    <div>${node(2)}${node(3)}${node(4)}</div>↓${node(5)}↓${node(6)}</section>
    <section id="explain"></section></div>`;
  function focus(i) {
    document
      .querySelectorAll("[data-node]")
      .forEach((el) => el.setAttribute("aria-pressed", +el.dataset.node === i));
    const [num, title, , file, desc] = nodes[i];
    $("#explain").innerHTML = `<div class="row"><h2>${num}　${title}</h2></div><div class="pad">
        <p>${desc}</p><pre>${file}</pre><h3>数据与工具</h3><p>网页检索与页面快照，或通过直接连接、MCP 接入的 PostgreSQL / pgvector 知识库。</p></div>`;
  }
  document.querySelectorAll("[data-node]").forEach((el) => (el.onclick = () => focus(+el.dataset.node)));
  focus(4);
}
document.addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  const d = b.dataset;
  if (d.view) show(d.view);
  if (d.index != null) {
    jump(+d.index);
    if (b.classList.contains("entry")) $("#details").scrollIntoView({ block: "nearest" });
  }
  if (d.link != null) jump(+d.link);
  if (d.run != null) selectRun(+d.run);
  if (d.budget) {
    mode = d.budget;
    dashboard();
  }
  if (b.id === "close") $("dialog").close();
});
if (
  !runs.length ||
  ["field-v3", "multihop", "repair-fixtures", "worker-fixtures"].includes(benchmark?.policy)
)
  show("bench");
else selectRun(0);
