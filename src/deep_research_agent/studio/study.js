"use strict";

function drawStudy() {
  const { profiles, rows, pairs, study } = benchmark;
  const arms = Object.keys(profiles);
  const fmt = (n) => Number(n).toLocaleString("en-US");
  const delta = (a, b) =>
    a ? (((b - a) * 100) / a > 0 ? "+" : "") + (((b - a) * 100) / a).toFixed(1) + "%" : "—";
  const { adaptive: a, economy: b } = profiles;
  const group = (arm) => rows.filter((r) => r.profile === arm);
  const total = (arm, fn) => group(arm).reduce((s, r) => s + fn(r), 0);
  const causes = {
    plan_overlap: "规划子问题重复或为空",
    missing_source: "缺少必要来源正文",
    duplicate: "重复查询或动作",
    handoff: "任务交接失败",
    communication: "消息发送失败",
    undelivered: "消息无接收记录",
    unsupported: "裁判标记证据不足",
    citation_gap: "引用缺失或归属错误",
    budget: "预算限制",
    invalid_judge: "裁判输出无效",
    fact_gap: "事实清单未通过",
    citation: "内部引用核验失败",
  };
  const reason = (key) => (Object.hasOwn(causes, key) ? causes[key] : key);
  const signals = (review) =>
    review.signals
      .map((s) => pill(reason(s.category) + (s.step ? " #" + s.step : ""), "warn"))
      .join(" ") || "未触发诊断规则";
  const labels = ["原始调度", "＋ 分批检索", "＋ 证据复用", "＋ 压缩提示词"];
  const failures = rows.filter((r) => !r.passed);
  const options = pairs
    .map((p, i) => `<option value="${i}">${esc(p.case)} · 第 ${p.repeat} 轮</option>`)
    .join("");
  $("#study").innerHTML = `
 <section class="below pad">
 <div class="study-head"><h2>通过率与研究成本</h2><select id="breakdown" aria-label="Token 分布"><option value="stage">按执行阶段</option><option value="cache">按缓存与输出</option></select></div>
 <div class="study-kpis">${[
   ["通过率变化", ((b.passed / b.trials - a.passed / a.trials) * 100).toFixed(1) + " 个百分点"],
   ["研究 Token", delta(a.tokens, b.tokens)],
   ["检索次数", delta(a.searches, b.searches)],
   ["估算研究费用", delta(a.usd, b.usd)],
 ]
   .map(([label, value]) => `<div><small>${label}</small><strong>${value}</strong></div>`)
   .join("")}</div>
 <div id="distribution"></div>
 <p>相对原始调度，${pairs.filter((p) => p.token_delta < 0).length} / ${pairs.length} 组配对的研究 Token 减少。仅 ${benchmark.manifest.cases.length} 个独立问题，同题两轮，不能推断质量等效。</p>
 </section>
 <section class="below pad">
 <div class="study-head"><h2>逐步消融 · 离线回放</h2>${pill(study.ablation.rows.length + " 份固定计划 · 脚本模型")}</div>
 <div class="scroll"><table><thead><tr><th>累计启用</th><th>检索</th><th>证据渲染</th><th>本地复用</th><th>研究员消息 / 字节</th><th>公共前缀 / 字节</th></tr></thead>
 <tbody>${["adaptive", "search", "reuse", "economy"]
   .map((key, i) => {
     const r = study.ablation.totals[key];
     return `<tr><th>${labels[i]}</th><td>${r.searches}</td><td>${r.renders}</td><td>${r.reuses}</td><td>${fmt(r.prompt_bytes)}</td><td>${fmt(r.common_bytes)}</td></tr>`;
   })
   .join("")}</tbody></table></div>
 <small>各组保留相同来源。公共前缀以每份计划内研究员用户消息的最长相同开头计量，按 UTF-8 字节求和。不能换算为供应商缓存命中或费用。</small></section>
 <section class="below pad">
 <div class="study-head"><h2>失败诊断</h2><select id="review" aria-label="诊断范围"><option value="failed">实测失败（${failures.length}）</option><option value="all">全部实测（${rows.length}）</option><option value="probe">离线注入（${study.probes.length}）</option></select></div>
 <div id="incidents"></div></section>
 <section class="below pad" id="traces"><div class="study-head"><h2>配对轨迹</h2><select id="pair" aria-label="选择配对">${options}</select></div>
 <p>${runs.length ? "点击事件查看原始步骤。" : "公开版仅展示步骤摘要。"}重复查询按忽略大小写及多余空格后的查询摘要判断。重复返回指同次运行再次返回完整资料包。</p>
 <div class="study-pair"></div></section>`;
  function distribution() {
    const byCache = $("#breakdown").value === "cache";
    const keys = byCache
      ? ["hit", "miss", "output"]
      : [...new Set(rows.flatMap((r) => r.analysis.steps.filter((s) => s.tokens).map((s) => s.op)))];
    const legend = { hit: "输入命中", miss: "输入未命中", output: "模型输出", ...names };
    const colors = ["#4451de", "#008479", "#dc8a30", "#9664c4", "#467490"];
    const max = Math.max(a.tokens, b.tokens);
    $("#distribution").innerHTML = arms
      .map((arm) => {
        const p = profiles[arm];
        const parts = keys.map((key, i) => ({
          color: colors[i % colors.length],
          name: esc(legend[key] || key),
          n: byCache
            ? p[key]
            : total(arm, (r) => r.analysis.steps.reduce((s, t) => s + (t.op === key ? t.tokens : 0), 0)),
        }));
        return `<div class="study-head"><b>${esc(arm)} · ${fmt(p.tokens)} Token</b><small>通过 ${p.passed}/${p.trials}　每通过一项分摊 ${p.passed ? "$" + (p.usd / p.passed).toFixed(6) : "—"}</small></div>
     <div class="study-bar">${parts.map((x) => `<span style="width:${max ? (100 * x.n) / max : 0}%;background:${x.color}"></span>`).join("")}</div>
     <div class="study-key">${parts.map((x) => `<small><i style="background:${x.color}"></i>${x.name} ${fmt(x.n)}</small>`).join("")}</div>`;
      })
      .join("");
  }
  function review() {
    const mode = $("#review").value;
    if (mode === "probe") {
      $("#incidents").innerHTML =
        `<p>只验证规则能否定位人工构造的异常，不计入真实通过率。编号对应离线样例的步骤。</p>${study.probes.map((item) => `<div class="study-head probe"><b>${esc(reason(item.expected))}</b><span>${signals(item)}</span></div>`).join("")}`;
      return;
    }
    const selected = mode === "all" ? rows : failures;
    $("#incidents").innerHTML = selected.length
      ? `<p>信号用于定位待复核的步骤，不能证明失败原因。选择记录对照两种策略。</p>` +
        selected
          .map((r) => {
            const index = pairs.findIndex((p) => p.case === r.case && p.repeat === r.repeat);
            return `<div class="study-head"><button data-pair="${index}">${esc(r.case)} · ${r.repeat} · ${esc(r.profile)} ↓</button>${pill(r.passed ? "通过" : reason(r.analysis.primary), r.passed ? "ok" : "warn")}<span>${signals(r.analysis)}</span></div>`;
          })
          .join("")
      : `<p>${rows.length} 次运行均通过，未观察到失败。切换到「离线注入」查看诊断规则的测试结果。</p>`;
  }
  function compare() {
    const pair = pairs[+$("#pair").value];
    $(".study-pair").innerHTML = arms
      .map((arm) => {
        const i = rows.findIndex(
          (r) => r.case === pair.case && r.repeat === pair.repeat && r.profile === arm,
        );
        const r = rows[i],
          x = r.analysis,
          tag = runs.length ? "button" : "div";
        return `<div><div class="study-head"><b>${esc(arm)} · ${fmt(r.research.tokens)} Token</b>${pill(r.passed ? "通过" : "未通过", r.passed ? "ok" : "warn")}</div>
      <small>事实 ${r.facts.filter(Boolean).length}/${r.fact_count} · 检索 ${r.searches} · 重复查询 ${x.repeated_queries} · 重复返回 ${x.repeated_results} · 本地复用 ${r.prefix_reuses}</small>
      <p>${signals(x)}</p>
      ${x.steps.map((s, j) => `<${tag} class="study-step" ${runs.length ? `data-trial="${i}" data-step="${j}"` : ""}><small>#${s.seq}</small><span>${esc(s.worker)} ${esc(label({ op: s.op, meta: { action: s.action } }))}</span>${s.status === "success" ? (s.tokens ? fmt(s.tokens) + " Token" : "") : pill(statusText[s.status], "warn")}</${tag}>`).join("")}</div>`;
      })
      .join("");
  }
  $("#incidents").onclick = (e) => {
    const btn = e.target.closest("[data-pair]");
    if (btn) {
      $("#pair").value = btn.dataset.pair;
      compare();
      $("#traces").scrollIntoView();
    }
  };
  $(".study-pair").onclick = (e) => {
    const btn = e.target.closest("[data-trial]");
    if (btn) {
      selectRun(+btn.dataset.trial);
      jump(+btn.dataset.step);
    }
  };
  $("#breakdown").onchange = distribution;
  $("#review").onchange = review;
  $("#pair").onchange = compare;
  distribution();
  review();
  compare();
}
