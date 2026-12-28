"use strict";
function selectivePanel() {
  const { groups, comparisons } = benchmark.selective;
  const arms = Object.keys(groups);
  const labels = {
    top1: "整题取 1 页",
    top2: "整题取 2 页",
    split: "分问优先取 2 页",
    repair: "答案纠错",
    recovery: "研究员恢复",
  };
  const kinds = { full: "全部可答", partial: "部分可答", none: "不可回答", conflict: "同级冲突" };
  const pct = (n) => (n == null ? "—" : Number((n * 100).toFixed(1)) + "%");
  const pts = (n) => Number((n * 100).toFixed(1)) + "";
  const offline = benchmark.policy === "selective-offline";
  const rows = benchmark.rows;
  const title = offline ? "选择性回答 · 检索消融" : "选择性回答 · 判分诊断";
  const intro = offline
    ? "12 道中文合成题 · 3 种检索策略 · 正序与倒序各一轮 · 72 次离线测试"
    : "按两项子问题分别判断是否给出确定答案。";
  const target = offline ? $("#main") : $("#selective");
  target.innerHTML = `<div class="intro">${heading(title, intro)}</div>
  <section class="pad"><div class="study-head"><h2>何时作答，何时保留结论</h2><select aria-label="题型筛选" id="select-kind"><option value="all">全部题型</option>${Object.entries(
    kinds,
  )
    .map(([k, v]) => `<option value="${k}">${v}</option>`)
    .join("")}</select></div>
  <div class="scroll"><table id="selective-stats"><thead><tr><th>策略</th><th>整题通过</th><th>精确率</th><th>召回率</th><th>F1</th><th>误拒答率</th><th>过度作答率</th><th>含无依据断言</th><th>漏答项</th></tr></thead><tbody></tbody></table></div>
  <p>以“证据足以给出确定答案”为正类。漏答计入未作答，误拒答只统计明确拒绝作答的可答项。最后两列分别按整份回答和子问题统计。分母为零时显示 —。</p>
  <small>${offline ? "阅读器使用预标注的原文片段。检索器只看到问题、标题和正文。两轮仅交换文档顺序，不能估计真实模型的生成能力。" : "缺失或格式错误的判分在整题记失败，不进入子项指标。含无依据断言按裁判对整份回答的判断统计。"}</small>
  </section>
  <section class="pad below"><div class="study-head"><h2>整题通过率变化 · 全部题目</h2>${pill("按问题重采样 10,000 次")}</div>
  <div class="study-kpis">${Object.entries(comparisons)
    .map(
      ([k, c]) =>
        `<div><small>${labels[k]} 相对${labels[arms[0]]}</small><strong>${c.delta > 0 ? "+" : ""}${pts(c.delta)} 个百分点</strong><small>95% 区间 [${pts(c.ci[0])}, ${pts(c.ci[1])}]</small></div>`,
    )
    .join("")}
  <div><small>独立问题</small><strong>${Object.values(comparisons)[0].questions} 道</strong><small>每题保留两轮配对</small></div>
  <div><small>两轮通过状态变化</small><strong>${arms.map((k) => groups[k].flips).join(" / ")}</strong><small>按表中策略顺序，单位为题</small></div></div></section>
  <section class="pad below"><div class="study-head"><h2>逐题查看两项决策</h2><label><input type="checkbox" id="select-diff"> 只看策略分歧</label></div>
  <p>作答表示给出确定结论，保留表示明确说明信息不足或冲突。${offline ? "括号内是检索到的材料序号。" : "决策合规不代表事实和引用都正确。"}</p>
  <div class="scroll"><table id="selective-cases"><thead><tr><th>题目</th><th>轮次</th><th>参考决策</th>${arms.map((a) => `<th>${labels[a]}</th>`).join("")}</tr></thead><tbody></tbody></table></div></section>`;
  const action = { answer: "作答", abstain: "保留", omit: "漏答" };
  function refresh() {
    const k = $("#select-kind").value;
    $("#selective-stats tbody").innerHTML = arms
      .map((a) => {
        const m = k === "all" ? groups[a] : groups[a].kinds[k];
        return `<tr><th>${labels[a]}</th><td>${m.passed}/${m.trials}<div class="hold-bar"><div>${Array.from({ length: m.trials }, (_, i) => `<i class="${i < m.passed ? "catalog" : ""}"></i>`).join("")}</div></div></td>${[m.precision, m.recall, m.f1, m.false_refusal, m.overanswer, m.unsupported_rate].map((n) => `<td>${pct(n)}</td>`).join("")}<td>${m.omitted}</td></tr>`;
      })
      .join("");
    $("#selective-cases tbody").innerHTML =
      rows
        .filter((r) => r.profile === arms[0] && (k === "all" || r.kind === k))
        .map((r) => {
          const pair = arms.map((a) =>
            rows.find((x) => x.case === r.case && x.repeat === r.repeat && x.profile === a),
          );
          if (
            $("#select-diff").checked &&
            new Set(pair.map((x) => [x.passed, ...x.decisions].join())).size === 1
          )
            return "";
          return `<tr><th>${esc(r.case)}<br><small>${kinds[r.kind]}</small></th><td>${r.repeat}</td><td>${r.answerable.map((t) => (t ? "作答" : "保留")).join(" · ")}</td>${pair
            .map((x) => {
              const badge = pill(
                x.decisions.length ? x.decisions.map((d) => action[d]).join(" · ") : "判分无效",
                x.passed ? "ok" : "warn",
              );
              const extra = x.selected
                ? ` <small>(${x.selected.map((v) => esc(v.split("-").at(-1))).join(",")})</small>`
                : "";
              return `<td>${runs.length ? `<button data-run="${rows.indexOf(x)}">${badge} ↗</button>` : badge + extra}</td>`;
            })
            .join("")}</tr>`;
        })
        .join("") || '<tr><td colspan="6">这个筛选范围内没有分歧。</td></tr>';
  }
  $("#select-kind").onchange = refresh;
  $("#select-diff").onchange = refresh;
  refresh();
}
