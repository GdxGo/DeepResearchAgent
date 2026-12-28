"use strict";
const decisions = {
  accepted: "已采用",
  rejected: "已回退",
  budget: "额度不足",
  not_needed: "未触发",
  off: "关闭",
};
function repairFixtures() {
  const bar = (n, total) =>
    `<div class="hold-bar"><div>${Array.from({ length: total }, (_, i) => `<i class="${i < n ? "catalog" : ""}"></i>`).join("")}</div></div>`;
  const labels = {
    clean: "正常首稿",
    outage: "引用不可用主档",
    unknown: "编造来源编号",
    bad: "重写丢失必要依据",
    error: "重写调用异常",
    tight: "只剩一次调用",
  };
  const { matrix, cases } = benchmark;
  $("#main").innerHTML =
    `<div class="intro">${heading("答案纠错 · 故障注入", cases.length + " 份虚构资料 × 6 种情形 × 两种策略 · 脚本模型 · 全程离线")}</div>
 <section class="pad"><div class="row"><h2>核验与回退</h2>${pill(runs.length + " 次运行")}</div>
 <p>两组都使用相同的目录检索。只在写作环节注入指定故障。每次先取得备份，再核对最终答案中的两项事实、引用和核验结果。</p>
 <div class="scroll"><table id="repair-table"><thead><tr><th>情形</th><th>原策略通过</th><th>纠错组通过</th><th>额外调用合计</th><th>示例决策</th><th>首题轨迹</th></tr></thead><tbody>${Object.entries(
   matrix,
 )
   .map(([key, r]) => {
     const i = runs.findIndex((x) => x.mode === key && x.arm === "repair");
     return `<tr><th>${labels[key]}</th><td>${r.before}/${cases.length}</td><td>${r.after}/${cases.length} ${bar(r.after, cases.length, "mint")}</td><td>+${r.extra_calls}</td><td>${pill(decisions[r.outcomes[0]], r.outcomes[0] === "accepted" ? "ok" : "")}</td><td><button data-scenario="${esc(key)}" data-run="${i}">查看回放 ↗</button></td></tr>`;
   })
   .join("")}</tbody></table></div></section>
 <section class="pad below"><h2>如何解读</h2><p>重写无效或调用失败时应保留带错误标记的原稿。剩余额度不足以执行一次重写和一次复核时直接跳过。这些场景的零通过符合预期。</p><small>脚本预先指定了模型输出，仅测试流程控制。切换上方回放页可选择全部样例。</small></section>`;
}
function repairPanel() {
  const { repair: r } = benchmark;
  const { catalog: a, repair: b } = r.groups;
  const stats = [
    ["配对改善 / 退化", r.improved.length + " / " + r.regressed.length],
    ["引用无正文来源的回答", a.unavailable + " → " + b.unavailable],
    ["纠错组首稿通过", b.first_pass + " 题"],
    ["采用重写且通过", b.revision_pass + " 题"],
  ];
  return `<section class="pad below"><div class="study-head"><h2>答案纠错 · 故障复盘</h2>${pill("配对精确检验 p = " + Number(r.exact_p.toPrecision(3)))}</div>
 <div class="study-kpis">${stats.map(([label, n]) => `<div><small>${label}</small><strong>${n}</strong></div>`).join("")}</div>
 <p>两组均开启目录追踪。repair 额外限制可引用的正文，并在符合条件时重写一次。首稿通过按只写作一次且通过最终判分统计。原策略有 ${a.no_writing} 题、纠错组有 ${b.no_writing} 题未进入写作。下表展示纠错组的决策，可筛选出现过错误引用的配对。</p>
 <label>显示范围　<select id="repair-filter"><option value="all">全部配对</option><option value="blocked">任一组最终引用无正文来源</option><option value="changed">结果有变化</option><option value="revision">触发纠错决策</option></select></label>
 <div class="scroll"><table id="repair-pairs"><thead><tr><th>场景</th><th>原策略</th><th>纠错组</th><th>纠错决策</th><th>高严重度问题</th><th>取齐所需正文</th></tr></thead><tbody></tbody></table></div></section>`;
}
function repairFilter() {
  const { rows, pairs } = benchmark;
  function result(row) {
    let label = !row.analysis.writes
      ? "未写作"
      : row.analysis.unavailable_ids.length
        ? "无正文引用"
        : row.passed
          ? "通过"
          : "未通过";
    const tag = pill(label, row.passed ? "ok" : "warn");
    return runs.length ? `<button data-run="${rows.indexOf(row)}">${tag} ↗</button>` : tag;
  }
  function refresh() {
    const key = $("#repair-filter").value;
    $("#repair-pairs tbody").innerHTML =
      pairs
        .map((p) => {
          const [a, b] = benchmark.manifest.profiles.map((arm) =>
            rows.find((row) => row.case === p.case && row.profile === arm),
          );
          const d = b.analysis;
          if (
            (key === "changed" && !p.pass_delta) ||
            (key === "blocked" && !a.analysis.unavailable_ids.length && !d.unavailable_ids.length) ||
            (key === "revision" && d.outcome === "not_needed")
          )
            return "";
          return `<tr><th>${esc(p.case)}</th><td>${result(a)}</td><td>${result(b)}</td><td>${decisions[d.outcome]}</td><td>${d.before == null ? "—" : esc(d.before) + " → " + esc(d.after ?? "未复核")}</td><td>${b.all_required ? "是" : "否"}</td></tr>`;
        })
        .join("") || '<tr><td colspan="6">没有符合条件的配对。</td></tr>';
  }
  $("#repair-filter").onchange = refresh;
  refresh();
}
