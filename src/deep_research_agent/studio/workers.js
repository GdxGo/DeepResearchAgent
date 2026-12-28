"use strict";
function workerRatio(b) {
  return b.worker_retries ? b.worker_recovered + " / " + b.worker_retries : "未触发";
}
function workerFixtures() {
  const labels = {
    clean: "正常提交",
    mixed: "混入不可读主档",
    fail: "研究员调用异常",
    duplicate: "重复检索",
    timeout: "检索超时",
    unknown: "持续虚构编号",
    missing: "主档与备份均不可读",
  };
  const { matrix, cases } = benchmark;
  $("#main").innerHTML =
    `<div class="intro">${heading("研究员恢复 · 故障注入", cases.length + " 份资料 × 7 种场景 × 两种策略 · 脚本模型 · 全程离线")}</div>
 <section class="pad"><div class="study-head"><h2>任务完成与拒答</h2>${pill(runs.length + " 次运行")}</div>
 <p>每份资料拆成 3 个研究任务。箭头左侧为原策略，右侧开启研究员恢复。点击回放可检查工作分配、重试和最终回答。</p>
 <div class="scroll"><table id="worker-fixtures"><thead><tr><th>注入条件</th><th>完成任务</th><th>整题拒答</th><th>转交次数</th><th>恢复 / 重试</th><th>首题轨迹</th></tr></thead><tbody>${Object.entries(
   matrix,
 )
   .map(([key, { repair: a, recovery: b }]) => {
     const i = runs.findIndex((x) => x.mode === key && x.arm === "recovery");
     return `<tr><th>${labels[key]}</th><td>${a.completed} → ${b.completed} / ${b.tasks}</td><td>${a.refused} → ${b.refused}</td><td>${b.worker_reassignments}</td><td>${workerRatio(b)}</td><td><button data-worker-case="${esc(key)}" data-run="${i}">查看回放 ↗</button></td></tr>`;
   })
   .join("")}</tbody></table></div></section>
 <section class="pad below"><h2>如何解读</h2><p>重复请求会在调用工具前被拦截。可用证据和不可用编号混杂时，脚本只有在收到具体反馈后才提交正确编号。编号持续无效时，系统应停止重试。主档和备份均不可用时，拒答是正确行为。</p><small>这些预设行为用于验证调度、预算和错误处理。真实模型表现见独立配对实验。</small></section>`;
}
function workerPanel() {
  const { workers: w } = benchmark;
  const { repair: a, recovery: b } = w.groups;
  const stats = [
    ["资料齐全仍拒答", a.false_refusals + " → " + b.false_refusals],
    ["编号被拒次数", a.rejected_ids + " → " + b.rejected_ids],
    ["恢复任务 / 实际重试", workerRatio(b)],
    ["严格通过改善 / 退化", w.improved.length + " / " + w.regressed.length],
  ];
  return `<section class="pad below"><div class="study-head"><h2>研究员协作 · 配对复盘</h2>${pill("严格通过配对检验 p = " + Number(w.exact_p.toPrecision(3)))}</div>
 <div class="study-kpis">${stats.map(([label, n]) => `<div><small>${label}</small><strong>${n}</strong></div>`).join("")}</div>
 <p>两组都启用答案纠错。recovery 另加研究员来源约束、错误反馈和任务转交。原策略完成 ${a.completed}/${a.tasks} 个研究任务，恢复组完成 ${b.completed}/${b.tasks} 个，安排转交 ${b.worker_reassignments} 次。任务数由各次规划决定。回答通过还须满足事实和引用要求。</p>
 <label>筛选　<select id="worker-filter"><option value="all">全部配对</option><option value="changed">严格通过结果变化</option><option value="refused">任一组拒答</option><option value="retry">恢复组发生重试</option><option value="blocked">任一组编号被拒</option></select></label>
 <div class="scroll"><table id="worker-pairs"><thead><tr><th>题目</th><th>原策略</th><th>恢复组</th><th>编号被拒</th><th>完成任务</th><th>恢复 / 重试</th></tr></thead><tbody></tbody></table></div></section>`;
}
function workerFilter() {
  const { rows, pairs } = benchmark;
  function result(row) {
    const tag = pill(
      row.analysis.refused ? "提前拒答" : row.passed ? "通过" : "未通过",
      row.passed ? "ok" : "warn",
    );
    return runs.length ? `<button data-run="${rows.indexOf(row)}">${tag} ↗</button>` : tag;
  }
  function refresh() {
    const key = $("#worker-filter").value;
    $("#worker-pairs tbody").innerHTML =
      pairs
        .map((p) => {
          const [left, right] = benchmark.manifest.profiles.map((arm) =>
            rows.find((row) => row.case === p.case && row.profile === arm),
          );
          const [a, b] = [left.analysis, right.analysis];
          if (
            (key === "changed" && !p.pass_delta) ||
            (key === "blocked" && !a.rejected_ids && !b.rejected_ids) ||
            (key === "retry" && !b.worker_retries) ||
            (key === "refused" && !a.refused && !b.refused)
          )
            return "";
          return `<tr><th>${esc(p.case)}</th><td>${result(left)}</td><td>${result(right)}</td><td>${a.rejected_ids} → ${b.rejected_ids}</td><td>${a.completed}/${a.tasks} → ${b.completed}/${b.tasks}</td><td>${workerRatio(b)}</td></tr>`;
        })
        .join("") || '<tr><td colspan="6">没有符合条件的配对。</td></tr>';
  }
  $("#worker-filter").onchange = refresh;
  refresh();
}
