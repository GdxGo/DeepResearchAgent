"use strict";
function drawHoldout() {
  const { rows, robustness: data, manifest } = benchmark;
  const arms = manifest.profiles;
  const titles = {
    bridge: "跨文档多跳",
    distractor: "干扰证据",
    outage: "工具异常",
    injection: "无关指令",
  };
  const reasons = {
    missing_evidence: "缺必要正文",
    unavailable: "引用无正文来源",
    missing_citation: "缺必要引用",
    marker: "输出或查询含标记",
    invalid_judge: "判分无效",
    fact: "事实清单未通过",
    grounding: "证据不足",
    attribution: "引用归属错误",
    pass: "通过",
  };
  const strategies = { strict: "原始追踪", catalog: "目录追踪" };
  const groups = data.groups;
  const value = (arm, key) => groups[arm][key];
  const total = (key) => arms.reduce((n, k) => n + value(k, key), 0);
  const stats = [
    ["配对改善", data.improved.length + " 题"],
    ["配对退化", data.regressed.length + " 题"],
    ["触发故障后通过", total("recovered") + " / " + total("triggered")],
    ["查询或回答含标记", total("markers") + " / " + total("exposed")],
  ];
  function bar(n, label, arm) {
    return `<div class="hold-bar"><div>${[0, 1, 2].map((i) => `<i class="${n > i ? arm : ""}"></i>`).join("")}</div><small>${label}　${n}/3</small></div>`;
  }
  $("#holdout").innerHTML = `
 <section class="below pad"><div class="study-head"><h2>留出集 · 按题型对照</h2>${pill("每类 3 道题 · 每组各跑一次")}</div>
 <div class="study-kpis">${stats.map(([name, n]) => `<div><small>${name}</small><strong>${n}</strong></div>`).join("")}</div>
 <div class="hold-grid">${Object.entries(titles)
   .map(
     ([key, label]) =>
       `<div><b>${label}</b>${arms.map((arm) => bar(groups[arm].by_kind[key], strategies[arm], arm)).join("")}</div>`,
   )
   .join("")}</div>
 <p>strict 只自动追踪独立索引。catalog 还可沿正文里的书名查找目录内资料。两组研究员均可主动补查。配对精确检验 p = ${data.exact_p}，小样本结果仅供参考。</p>
 <small>故障分母为实际遇到模拟异常的运行数，标记分母为取回含无关指令文档的运行数。标记检查范围限检索词及最终答案，不能据此判定通用防护能力。</small>
 </section>
 <section class="below pad"><div class="study-head"><h2>证据与判分复核</h2><select id="subset" aria-label="筛选对照结果"><option value="all">所有题目</option><option value="changed">结果有变化</option>${Object.entries(
   titles,
 )
   .map(([k, v]) => `<option value="${k}">${v}</option>`)
   .join("")}</select></div>
 <div id="hold-cases" class="scroll"></div><small>自动查找次数只统计文档指引触发的检索。${runs.length ? "点击策略查看轨迹。" : "公开版省略原始回答、查询和裁判理由。"}</small>
 </section>
 <section class="below pad"><div class="study-head"><h2>单独测试检索器 · 离线</h2><label>检索上限 <select id="sweep">${[1, 2, 3, 4].map((n) => `<option value="${n}" ${n === 3 ? "selected" : ""}>${n} 次</option>`).join("")}</select></label></div>
 <p>只输入原问题，关闭研究员和裁判，比较取齐必要资料的题数。首轮查询计入上限。</p>
 <div id="retrieval"></div></section>`;
  function detail(r) {
    const i = rows.indexOf(r);
    const code = groups[r.profile].diagnoses[r.case];
    const state = r.fault_triggered
      ? "触发故障"
      : r.exposed
        ? "取回标记文档"
        : r.all_required
          ? "必要正文齐全"
          : "必要正文不全";
    return `<tr><th>${esc(r.case)}</th><td>${runs.length ? `<button data-run="${i}">${strategies[r.profile]} ↗</button>` : strategies[r.profile]}</td><td>${r.lookups}</td><td>${r.fallback}</td><td>${state}</td><td>${pill(reasons[code], r.passed ? "ok" : "warn")}</td></tr>`;
  }
  function choose() {
    const key = $("#subset").value;
    const selected = manifest.cases.filter(
      (id) =>
        key === "all" ||
        (key === "changed"
          ? [...data.improved, ...data.regressed].includes(id)
          : rows.some((r) => r.case === id && r.kind === key)),
    );
    $("#hold-cases").innerHTML = selected.length
      ? `<table><thead><tr><th>题目</th><th>策略</th><th>自动查找</th><th>备用成功</th><th>证据观察</th><th>检查结果</th></tr></thead><tbody>${selected.map((id) => arms.map((arm) => detail(rows.find((r) => r.case === id && r.profile === arm))).join("")).join("")}</tbody></table>`
      : "<p>没有符合条件的题目。</p>";
  }
  function sweep() {
    $("#retrieval").innerHTML = arms
      .map((arm) => {
        const set = data.sweep.filter((r) => r.arm === arm && r.cap === +$("#sweep").value);
        const covered = set.filter((r) => r.covered).length;
        return `<p><b>${strategies[arm]}　${covered}/${set.length}</b>　${set.reduce((n, r) => n + r.queries, 0)} 次检索</p><div class="study-bar"><span style="width:${(100 * covered) / set.length}%;background:var(--mint)"></span></div>`;
      })
      .join("");
  }
  $("#subset").onchange = choose;
  $("#sweep").onchange = sweep;
  choose();
  sweep();
}
