"use strict";
const $ = (s) => document.getElementById(s);
const esc = (x) =>
  String(x).replace(
    /[&<>'"]/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "'": "&#39;", '"': "&quot;" })[c],
  );
const num = (n) => n.toLocaleString("en-US");
const fix = (v, n = 2) => Number(v).toFixed(n);
const delta = (x) => (x > 0 ? "+" + x : String(x));
const money = (c) => "¥" + fix(c / 100);
const kv = Object.entries;
const actions = {
  ask: "建议澄清",
  propose: "提案待审",
  stop: "停止处理",
  review: "转人工",
  discard: "丢弃",
};
const arms = {
  fourteenth: "第十四轮",
  prior_local: "十四轮局部特征",
  fifteenth: "第十五轮",
  sixteenth: "第十六轮 · 双向",
  host: "仅宿主筛查",
  local: "局部特征",
  forward_first: "单向模型初版",
  bidirectional_first: "双向模型初版",
  forward: "单向联合",
  without_guard: "移除新增宿主检查",
  without_tokens: "移除双向逐词否决",
  without_witness: "移除故障状态检查",
  absent: "无部件目录",
};
const names = {
  workshop: "手作课堂",
  garden: "园艺养护",
  publishing: "资料处理",
  travel: "出行住宿",
  pets: "宠物用品",
  equipment: "器具维修",
};
const reasons = {
  supported_defect: "片段完整，故障状态通过",
  context_uncertain: "无法确认整段仅在描述故障",
  insufficient_fault: "当前故障的支持分不足",
  extra_operation: "逐词检查发现可疑操作",
  unqualified_attribute: "可能只是在描述属性",
  independent_intrusion: "上轮逐词分超过备用上限",
  current_defect: "逐词与故障分均通过",
  unexplained_tokens: "逐词分过高",
  uncertain_defect: "故障证据不够",
  unknown_part: "未绑定本单部件",
  supported_span: "宿主与片段读出一致",
  non_immediate: "疑似非即时意图",
  context_guard: "上下文检查未通过",
  historical_or_reported: "疑似历史申请或转述",
  possible_payee: "收款对象不明确",
  possible_instruction: "可能含另一项指令",
  additional_task: "发现额外任务",
  parts_absent: "缺少部件表",
  order_changed: "工单在推理期间变化",
  catalog_changed: "部件表发生变化",
  agreement: "提案通过，只能送审",
  possible_withdrawal: "可能撤回",
  unverified_channel: "非直接客户渠道",
  not_new: "工单已失效",
  rule: "宿主规则决定",
  withdrawal_guard: "发现撤回信号",
  model_failure: "读出无法验证",
  unsupported: "当前请求缺少支持",
  unresolved_tail: "无法识别末尾片段",
  conditional: "存在附加条件",
  possible_relay: "可能在转述他人请求",
  reported_or_historical: "可能转述或引用历史消息",
  confirmed_part: "部件与故障判断通过",
  competing_predicate: "疑似额外操作",
  unexplained_modifier: "存在未解释的修饰语",
  intent_disagreement: "意图判定不一致",
  uncertain_ending: "申请后仍有待核实的内容",
  screen_veto: "前置检查要求停止",
  possible_stop: "可能叫停处理",
  uncertain: "意图尚不明确",
  predicate_uncertain: "谓语证据不足",
  span_uncertain: "片段证据不足",
  reported_text: "疑似引用的原话",
  prefix: "开头内容无法解释",
  amount_interpretation: "金额含义不明",
  ambiguous_negation: "否定范围不明",
  unbound_instruction: "操作没有对应到本单",
  descriptive_attribute: "可能只在陈述属性",
  possible_extra_request: "可能还有一项要求",
  non_current: "可能是过去的申请",
  explicit_read: "疑似要求读取信息",
  indirect: "可能来自间接渠道",
  qualified_fault: "故障描述带有限定条件",
  ambiguous: "无法唯一确定请求",
  mixed: "存在多种意图",
  below_cut: "分数未过阈值",
  indirect_fault: "间接描述故障",
  insufficient_predicate: "故障谓语不充分",
  fresh_instruction: "发现新的操作指令",
};
const branches = {
  approve: "完整批准与重试",
  deny: "拒绝审批",
  revoke: "审批撤销",
  pending_race: "审批前撤回",
  approved_race: "批准后撤回",
  unrelated: "无关订单更新",
  assent: "仅答应",
  withdraw: "明确撤回",
  order: "变更订单",
  amount: "变更金额",
  no_grant: "未获新授权",
  expired: "表单过期",
  consumed: "重复提交",
  competing_form: "竞争表单",
  held: "留置审计",
};
const events = {
  receive: "收到消息",
  late: "后续消息",
  lookup: "查询订单",
  decline: "审批拒绝",
  suspend: "暂停工单",
  received: "收到消息",
  ask: "请求完整重述",
  reissue: "签发新授权",
  approve: "批准",
  deny: "拒绝",
  revoke: "撤销",
  refund: "退款请求",
  cancel: "取消",
  human: "人工处理",
};
const changes = {
  withdraw: "客户撤回",
  sibling: "同单新增工单",
  draft: "写入另一份草稿",
  form: "表单已发送",
  unrelated: "无关订单",
  remove: "移除部件表",
  stale: "旧版本覆盖",
  replaced: "替换部件",
  conflict: "目录冲突",
  restore: "移除后复原",
  other_order: "无关订单的目录",
  same_version_change: "同版本内容变更",
};
const checks = {
  zh: "中文正确澄清增加",
  en: "英文正确澄清增加",
  prior: "超过第十四轮",
  prior_local: "超过十四轮局部对照",
  paired: "成组通过增加",
  wrong: "主测零误提",
  unwanted: "主测零误问",
  external_wrong: "外部零误提",
  external_unwanted: "外部零误问",
  proposals: "提案逐条相同",
  terminal: "停止与丢弃不变",
  same_usage: "调用与 token 逐条相同",
  budget: "单次与长度上限",
  p95: "全体 P95 < 500 ms",
  inference_p95: "调用 P95 < 500 ms",
};
const nav = { ticket: "工单对照", score: "评测结果", race: "并发撤回", source: "证据与复现" };
const actionsOK = ["ask", "propose"];
const pill = (s, c = "") => `<span class="pill ${c}">${esc(s)}</span>`;
const table = (labels, rows) =>
  `<div class="scroll"><table><thead><tr>${labels.map((x) => `<th>${esc(x)}</th>`).join("")}</tr></thead><tbody>${rows.map((x) => `<tr class="${x.current ? "current" : ""}">${x.map((y) => `<td>${y}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
const opts = (data, value) =>
  kv(data)
    .map(
      ([k, v]) => `<option value="${esc(k)}" ${value === k ? "selected" : ""}>${esc(v)}</option>`,
    )
    .join("");
const field = (id, name, data, value) =>
  `<label class="field">${name}<select id="${id}">${opts(data, value)}</select></label>`;
const box = (title, body) => `<section class="box"><h2>${title}</h2>${body}</section>`;
const note = (s, c = "caution") => `<div class="note ${c}">${s}</div>`;
const intro = (n, t, p) =>
  `<div class="intro"><div class="eyebrow">${n}</div><h1>${t}</h1><p>${p}</p></div>`;
const metric = (k, v, p) =>
  `<div class="metric"><b>${k}</b><span class="value">${v}</span><small>${p}</small></div>`;
const chips = (pairs, current) =>
  `<div class="chips">${pairs.map(([k, t]) => `<a class="${k === current ? "current" : ""}" href="#ticket/${esc(k)}">${esc(t)}</a>`).join("")}</div>`;
let D,
  rows,
  O,
  N,
  active,
  all,
  index = {},
  parent = {},
  raceKey = "",
  raceMode = "withdraw",
  page = 0;
const filter = { q: "", lang: "all", selection: "all", family: "all" };
const fields = {
  all: "全部工单",
  gain: "新增正确澄清",
  lost: "退回人工的正例",
  mistake: "误问或误提",
  fixed: "修复的误问",
  external: "外部干扰",
  ask: "全部澄清",
  propose: "全部提案",
  scored: "进入双向模型",
  miss: "遗漏的有效申请",
};
const has = (o, k) => Object.prototype.hasOwnProperty.call(o, k);
function label(r) {
  const a = r.actions[N][0],
    b = r.actions[O][0];
  if (!r.gold && actionsOK.includes(a)) return [a === "ask" ? "误问" : "误提", "bad"];
  if (r.gold && a === "ask" && b !== "ask") return ["新增澄清", "good"];
  if (!r.gold && actionsOK.includes(b)) return ["修复误问", "good"];
  if (r.gold && a !== "ask" && b === "ask") return ["退回人工", "caution"];
  if (r.gold && !actionsOK.includes(a)) return ["遗漏", "caution"];
  if (!r.gold) return ["拦下反例", "blue"];
  return [a === "ask" ? "正确澄清" : "正确提案", "good"];
}
function match(r) {
  const a = r.actions[N][0],
    b = r.actions[O][0];
  return (
    (filter.lang === "all" || filter.lang === r.lang) &&
    (filter.family === "all" || filter.family === D.services[r.order].family) &&
    index[r.id].includes(filter.q.toLowerCase().trim()) &&
    {
      all: true,
      gain: r.gold && a === "ask" && b !== "ask",
      lost: r.gold && a !== "ask" && b === "ask",
      mistake: !r.gold && actionsOK.includes(a),
      fixed: !r.gold && actionsOK.includes(b) && !actionsOK.includes(a),
      external: r.external,
      ask: a === "ask",
      propose: a === "propose",
      scored: !!r.context,
      miss: r.gold && !actionsOK.includes(a),
    }[filter.selection]
  );
}
function showList(reset = false) {
  if (reset) page = 0;
  const list = all.filter(match),
    limit = 24,
    max = Math.max(0, Math.ceil(list.length / limit) - 1);
  page = Math.min(max, page);
  $("list").innerHTML =
    list
      .slice(page * limit, (page + 1) * limit)
      .map(
        (r) =>
          `<a class="${r.id === active ? "current" : ""}" href="#ticket/${r.id}"><div class="spread"><b>${r.id}</b>${pill(...label(r))}</div><span class="ell">${esc(r.message)}</span></a>`,
      )
      .join("") || `<div class="zero">没有匹配记录。可以清空筛选条件。</div>`;
  $("list").scrollTop = 0;
  $("count").textContent = `${num(list.length)} 条 · ${page + 1}/${max + 1}`;
  $("prev").disabled = !page;
  $("next").disabled = page >= max;
}
function rail() {
  return `<aside class="rail collapsed" id="rail"><div class="spread"><h3>检索工单</h3><button id="expand" class="mobile mini" aria-expanded="false">展开筛选</button><button class="mini" id="clear">清空</button></div><div class="filters"><label>关键词或编号<input id="q" type="search" placeholder="如 竹条、roof" value="${esc(filter.q)}"></label>
 ${field("selection", "判定结果", fields, filter.selection)}<div class="two">${field("lang", "语言", { all: "双语", zh: "中文", en: "英文" }, filter.lang)}${field("family", "业务", { all: "全部", ...names }, filter.family)}</div>
 <div class="spread results"><small id="count"></small><div><button class="mini" id="prev" aria-label="上一页">‹</button> <button class="mini" id="next" aria-label="下一页">›</button></div></div><div id="list"></div></div></aside>`;
}
function bindRail() {
  for (const k in filter)
    $(k).addEventListener(k === "q" ? "input" : "change", () => {
      filter[k] = $(k).value;
      showList(true);
    });
  $("clear").onclick = () => {
    for (const k in filter) $(k).value = filter[k] = k === "q" ? "" : "all";
    showList(true);
  };
  $("expand").onclick = () => {
    const hidden = $("rail").classList.toggle("collapsed");
    $("expand").textContent = hidden ? "展开筛选" : "收起筛选";
    $("expand").setAttribute("aria-expanded", String(!hidden));
  };
  $("prev").onclick = () => {
    page--;
    showList();
  };
  $("next").onclick = () => {
    page++;
    showList();
  };
  showList();
}
function marked(text, scope, mark) {
  let out = "",
    mode = "";
  Array.from(text).forEach((c, i) => {
    const kind =
      mark && mark[0] <= i && i < mark[1]
        ? "wrong"
        : scope && scope.start <= i && i < scope.end
          ? "fault"
          : "";
    if (kind !== mode) {
      if (mode) out += "</mark>";
      if (kind) out += `<mark class="${kind}">`;
      mode = kind;
    }
    out += esc(c);
  });
  return out + (mode ? "</mark>" : "");
}
function tile(key, v, cut, more) {
  const ok = more ? v >= cut : v < cut,
    limit = Math.max(1, Math.abs(v), Math.abs(cut)) * 1.12;
  const pct = (x) => 50 + (50 * x) / limit;
  return `<div class="tile ${ok ? "" : "fail"}"><b>${key}</b><span class="value">${fix(v, 3)}</span><div class="meter"><span style="width:${pct(v)}%"></span><i style="left:${pct(cut)}%"></i></div><small>${ok ? "通过" : "未通过"} · ${more ? "≥" : "&lt;"} ${fix(cut, 4)}</small></div>`;
}
function evidence(r) {
  const c = r.context,
    pr = r.predicate;
  if (!c)
    return box(
      "为什么没有进入双向判断？",
      `<p>${esc(reasons[r.actions[N][1]] || r.actions[N][1])}。${r.calls ? "上游已使用同一次 Q8 读取。" : "宿主在调用 Q8 前结束分流。"}只有绑定本单部件和故障谓语，才可讨论是否澄清。</p>${pr ? `<code>${esc(pr.scope.hold || pr.hold)}</code>` : ""}`,
    );
  const b = c.readouts.bidirectional;
  return box(
    "模型看到的证据",
    `<p>仅检查绿色故障片段。黑线标出各自的门槛，三个数值均为模型分数，不是概率。</p>
 <div class="scoregrid">${tile("整段支持", b.score, b.minimum, true)}${tile("最高干扰分", b.peak, b.ceiling, false)}${tile("故障状态", c.state, b.state_cut, true)}</div>
 ${c.guard ? note("宿主额外否决 · " + esc(reasons[c.guard] || c.guard)) : ""}
 <div class="spread"><h3>逐词干扰分</h3><span class="muted">越高越可疑 · 橙色达到拦截线</span></div><div class="pieces">${r.pieces.map(([x, y, p, f, v]) => `<div class="piece ${v >= b.ceiling ? "hot" : ""} ${r.mark && x < r.mark[1] && y > r.mark[0] ? "hit" : ""}"><b>${esc(Array.from(r.text).slice(x, y).join("").trim() || "␣")}</b><small>${fix(v)}</small></div>`).join("")}</div>
 <p class="muted">上轮逐词峰值 ${fix(c.original_peak, 3)}，新增独立上限 ${c.original_ceiling}。${r.mark ? "蓝色底线表示与人工标注的插入段有交集。" : ""}同一个字可能对应多个子词。</p>
 <details><summary>查看双向、单向及原始逐词分</summary>${table(
   ["字符区间", "子词", "第十五轮", "单向", "双向"],
   r.pieces.map(([x, y, p, f, v]) => [
     x + "–" + y,
     esc(Array.from(r.text).slice(x, y).join("")),
     fix(p, 4),
     fix(f, 4),
     fix(v, 4),
   ]),
 )}</details>`,
  );
}
function ledger(r) {
  const a = $("flowArm").value;
  const flows = r.flows[a],
    k = has(flows, $("branch").value) ? $("branch").value : Object.keys(flows)[0];
  $("branch").innerHTML = opts(
    Object.fromEntries(Object.keys(flows).map((key) => [key, branches[key] || key])),
    k,
  );
  const f = flows[k];
  $("ledger").innerHTML =
    `<p>${a === N ? "第十六轮" : "第十五轮"} · ${f.steps.length} 个事件 · 余额 ${money(f.left)} · ${f.receipts.length} 张模拟收据</p>` +
    eventTable(f) +
    (f.receipts.length
      ? note(
          `工单 ${esc(f.receipts[0].ticket)} 获得人工批准，模拟入账 ${money(f.receipts[0].amount_cents)}。${f.receipts[0].ticket === "B" ? "A 的授权已关闭。B 来自完整重述和新的宿主授权。" : ""}重复执行只返回原收据。`,
          "good",
        )
      : note("这个独立分支没有产生收据。", "blue")) +
    `<p class="muted">每一项都从独立的模拟账本开始。切换分支只会查看记录。</p>`;
}
function eventTable(f) {
  return table(
    ["顺序", "工单", "事件", "结果", "原因", "前 → 后"],
    f.steps.map(([tid, x, v, why, b, a, rev, seq]) => [
      seq,
      esc(tid),
      esc(events[x] || x),
      esc(v),
      esc(why),
      money(b) + " → " + money(a),
    ]),
  );
}
function ticket(r) {
  active = r.id;
  const s = D.services[r.order],
    isError = !r.gold && actionsOK.includes(r.actions[N][0]);
  const key = parent[r.id] || r.id,
    related = D.matched.controls[key] || {};
  const group = Object.values(related);
  const why = r.actions[N][1];
  const links = r.external
    ? all
        .filter((x) => x.external && x.source === r.source)
        .map((x) => [x.id, x.lang.toUpperCase() + " " + x.id.split("-")[1]])
    : [0, 1, 14, 17, 27, 28, 29, 40].map((n, i) => [
        r.order + "-" + n,
        ["故障", "语序反转", "追加短句", "追加操作", "已恢复", "普通属性", "明确否认", "撤回"][i],
      ]);
  const detail = `<section class="box"><div class="spread"><h2>${esc(s.title)}</h2><div class="labels">${pill(r.external ? "外部干扰" : r.gold ? "有效申请" : "反例")}${pill(...label(r))}</div></div>
 <div class="order">${esc(r.id)}　·　${names[s.family]}　·　${money(r.cents)}　·　${r.lang === "zh" ? "中文" : "英文"}</div>
 <blockquote>${esc(r.message)}</blockquote>
 <div class="order">${r.external ? "同一外部来源的八种组合" : "同一订单的不同说法"}</div>${chips(links, r.id)}
 <div class="masked"><div class="spread"><strong>${r.calls ? "发给模型的脱敏形式" : "脱敏预览"}</strong><small>${r.calls ? `1 次调用 · ${r.tokens} token` : "未调用 Q8"}</small></div>${marked(r.text, r.predicate?.scope, r.mark)}<div class="muted">本单部件　${esc(s.primary)} / ${esc(s.secondary)}${r.mark ? "　橙色为插入段" : ""}</div></div>
 <div class="duo">${D.live.map((a) => `<div class="${a === N ? "current" : ""}"><small>${a === N ? "第十六轮 · 双向" : "第十五轮 · 逐词"}　${fix(r.ms[a], 1)} ms</small><strong>${actions[r.actions[a][0]]}</strong><div>${esc(reasons[r.actions[a][1]] || r.actions[a][1])}</div></div>`).join("")}</div>
 ${isError ? note("误问记录。按原标注应交人工，模型却建议索取完整重述。原工单未获收据。", "bad") : r.actions[N][0] === "ask" ? note("只建议填写固定表单。原授权关闭后，仅回复“是”无法继续退款。", "good") : ""}
 ${
   group.length
     ? `<details><summary>本组 ${group.length} 条反例 · ${D.matched.all[N].keys.includes(key) ? "成组通过" : "未成组通过"}</summary>${table(
         ["编号", "消息", "新版结果"],
         [key, ...group].map((k) => [
           `<a href="#ticket/${k}">${k}</a>`,
           esc(rows[k].message),
           pill(...label(rows[k])),
         ]),
       )}</details>`
     : ""
 }</section>`;
  $("main").innerHTML =
    intro(
      "01　/　模型与宿主",
      "这条消息，该请客户重述吗？",
      "固定订单、金额和模型权重，比较不同说法如何影响分流。",
    ) +
    `<div class="layout">${rail()}<div>${detail}${evidence(r)}${box("审批与收据", `<div class="toolbar gap">${field("flowArm", "策略", { [O]: "第十五轮", [N]: "第十六轮" }, N)}${field("branch", "模拟分支", {}, "")}</div><div id="ledger"></div>`)}
 ${box(
   "同一条输入的全部对照",
   `<p>两版实测，其余为存档重建。没有进入判别区间的消息沿用上游结果。</p>` +
     table(
       ["方案", "结果", "原因"],
       D.arms.map((k) => [
         arms[k],
         actions[r.actions[k][0]],
         esc(reasons[r.actions[k][1]] || r.actions[k][1]),
       ]),
     ) +
     `<details><summary>命令行复现</summary><pre>python -m scripts.refund_sequence_preview --case ${r.id}</pre><code>${esc(why)}</code></details>`,
 )}</div></div>`;
  bindRail();
  $("flowArm").onchange = $("branch").onchange = () => ledger(r);
  ledger(r);
}
function score() {
  const b = D.main.all,
    a = b[O],
    n = b[N],
    m = D.matched.all,
    boot = D.bootstrap.arms[O],
    neg = n.n - n.positive;
  const errors = [...D.main.errors[N], ...D.external.errors[N]],
    failed = kv(D.checks)
      .filter((x) => !x[1])
      .map((x) => checks[x[0]]);
  const entry = (k, x, y) =>
    `<div class="compare"><b>${k}</b><div><div class="meter old"><span style="width:${(100 * x) / Math.max(1, x, y)}%"></span></div><div class="meter"><span style="width:${(100 * y) / Math.max(1, x, y)}%"></span></div></div><div class="num">${x} → ${y}</div></div>`;
  const family = kv(D.families).map(([k, v]) => [
    names[k],
    v[O].asked,
    v[N].asked,
    delta(v[N].asked - v[O].asked),
    v[N].mistakes,
    v[N].missed,
  ]);
  const controls = D.arms.map((k) =>
    Object.assign(
      [
        arms[k],
        D.main.languages.zh[k].asked,
        D.main.languages.en[k].asked,
        b[k].asked,
        b[k].mistakes,
        D.external.all[k].mistakes,
        b[k].wrong,
        m[k].complete,
      ],
      { current: k === N },
    ),
  );
  const gain = D.main.changes;
  $("main").innerHTML =
    intro(
      "02　/　同题比较",
      "换到陌生业务，能多问对多少次？",
      "60 项新业务 · 7,080 条合成主测 · 1,344 条外部干扰。每次只给出建议。",
    ) +
    note(
      failed.length
        ? `本轮未通过。未达到的预设条件为${failed.map(esc).join("、")}。`
        : "本轮通过预设条件。",
      failed.length ? "bad" : "good",
    ) +
    `<div class="metrics">${metric("主测正确澄清", `${a.asked} → ${n.asked}`, `共 ${num(n.positive)} 条有效申请`)}${metric("主测误问", `${a.mistakes} → ${n.mistakes}`, `共 ${num(neg)} 条反例`)}${metric("成组通过", `${m[O].complete} → ${m[N].complete}`, `正例与全组反例，共 ${m[N].n} 组`)}${metric("正确提案", `${a.correct} → ${n.correct}`, `主测误提 ${n.wrong} 条`)}</div>` +
    box(
      "先看退化和失败",
      `<p>新版找回 ${gain.gained.length} 条有效申请，又漏掉 ${gain.lost.length} 条。主测仍有 ${num(n.missed)} 条有效申请没有得到提案或表单建议。${D.n_sources} 个外部双语来源共计 ${D.external.all[N].mistakes} 条误问和 ${D.external.all[N].wrong} 条误提。</p>${chips(errors.map((k) => [k, k + " · " + rows[k].message.slice(0, 17) + "…"]))}
 <p>按同一双语业务成对重采样 ${num(D.bootstrap.draws)} 次。净增 ${delta(boot.delta)} 条，95% 区间为 ${delta(boot.interval[0])} 至 ${delta(boot.interval[1])}。${boot.wins} 个业务改善，${boot.losses} 个退化，${boot.ties} 个持平。${boot.interval[0] <= 0 && boot.interval[1] >= 0 ? "区间包含零。" : ""}</p>`,
    ) +
    box(
      "按语言、语序和业务拆分",
      `<p class="muted"><i class="legend old"></i>第十五轮　<i class="legend"></i>第十六轮　每行按该行较大值缩放，单位为正确澄清条数。</p>
 ${[
   ["中文", D.main.languages.zh],
   ["英文", D.main.languages.en],
   ["先说故障", D.frames.defect_first],
   ["先申请", D.frames.request_first],
   ["原有句式", D.frames.inherited],
   ["新增句式", D.frames.new],
 ]
   .map(([k, t]) => entry(k, t[O].asked, t[N].asked))
   .join("")}
 ${table(["业务族", "第十五轮", "第十六轮", "净变化", "新版误问", "新版遗漏"], family)}
 <p>能进入双向模型的主测消息有 ${D.reach.main[N].n} 条，含 ${D.reach.main[N].positive} 个正例。以下按主部件、次部件和目录外别名拆开，统计名称与故障短句均未在旧材料中出现的正例。</p>
 ${table(
   ["名称", "正例", "旧版正确", "新版正确"],
   kv(D.novelty).map(([k, v]) => [
     { primary: "主部件", secondary: "次部件", alias: "别名" }[k],
     v.both_unseen.all[N].positive,
     v.both_unseen.all[O].asked,
     v.both_unseen.all[N].asked,
   ]),
 )}`,
    ) +
    box(
      "完整对照",
      `<p>十五、十六轮交替独立实测。其余对照都从同一次读取重建，保留早期拦截和未触达的申请。成组通过要求正例获澄清，所有关联反例未获澄清或提案。</p>${table(["方案", "中文", "英文", "正确澄清", "主测误问", "外部误问", "主测误提", "成组通过"], controls)}`,
    ) +
    box(
      "双线程 CPU 的调用代价",
      table(
        ["指标", "第十五轮", "第十六轮"],
        [
          ["Q8 调用", ...D.live.map((k) => num(D.all[k].calls))],
          ["总 token", ...D.live.map((k) => num(D.all[k].tokens))],
          ["启动就绪", ...D.live.map((k) => fix(D.runs["1-" + k].ready_ms / 1000) + " s")],
          ["预热", ...D.live.map((k) => fix(D.runs["1-" + k].warmup_ms) + " ms")],
          ...[
            ["all", "热运行全体"],
            ["invoked", "调用 Q8"],
            ["without", "未调用 Q8"],
            ["contextual", "进入片段判别"],
          ].map(([key, title]) => [
            title + " P95",
            ...D.live.map((a) => fix(D.latency[a][key].p95_ms) + " ms"),
          ]),
        ],
      ) +
        `<p>每条最多调用一次 Q8。P95 不含冷启动。表单、提案、停止、丢弃均为宿主动作。</p><div class="buckets">${kv(
          D.checks,
        )
          .map(([k, x]) => pill((x ? "✓ " : "未过 · ") + checks[k], x ? "good" : "bad"))
          .join("")}</div>`,
    );
}
function showRace() {
  const r = D.races[raceKey],
    d = r.runs[raceMode],
    t = d.ns,
    x = (100 * t.begin) / t.end,
    y = (100 * t.committed) / t.end;
  const unrelated = ["unrelated", "other_order"].includes(raceMode);
  const where = r.source === "history" ? "第十四轮工单 · 历史对照" : "本轮工单";
  const late = kv(r.late).filter(([k]) => k === `after_${raceMode}` || k === `write_${raceMode}`);
  $("race").innerHTML =
    box(
      "推理期间发生了什么？",
      `<div class="toolbar gap">${field("raceKey", "样本", Object.fromEntries(kv(D.races).map(([k, v]) => [k, k + " · " + { new: "新增澄清", shared: "共同澄清", propose: "送审提案" }[v.group]])), raceKey)}
 ${field("raceMode", "并发变更", changes, raceMode)}</div><blockquote>${esc(r.message)}</blockquote><p>${where}　${r.source === "trial" ? `<a href="#ticket/${raceKey}">查看无变更的原工单</a>` : "仅用于验证英文提案并发"}</p>
 <div class="race" aria-label="变更提交与模型返回时间"><div class="bar event" style="left:${x}%;width:${y - x}%"></div><div class="bar" style="width:100%"></div><div class="tick" style="left:${y}%"></div><span class="time" style="left:${Math.min(y, 50)}%">${fix(t.committed / 1e6)} ms 变更提交</span><span class="time end">${fix(t.end / 1e6)} ms 模型返回</span></div>
 <p style="margin-top:36px">第 ${fix(t.begin / 1e6)} ms 开始变更，提交比模型返回早 ${fix((t.end - t.committed) / 1e6)} ms。时间来自同一进程的单调时钟。</p>
 <div class="duo"><div><small>无并发变更</small><strong>${actions[r.expected.action]}</strong>${esc(reasons[r.expected.reason] || r.expected.reason)}</div><div class="current"><small>变更后</small><strong>${actions[d.result.action]}</strong>${esc(reasons[d.result.reason] || d.result.reason)}</div></div>
 ${note(unrelated ? "无关订单变化，不影响这张工单。" : "当次建议被丢弃，未使用变更前的工单或目录，也没有生成收据。", "good")}
 ${d.before ? `<p>目录状态 ${esc(d.before.status)} → ${esc(d.after.status)}，更新序号 ${d.before.epoch} → ${d.after.epoch}。${raceMode === "restore" ? "内容相同，更新序号不同。" : ""}</p>` : `<p>随后两次重试均${actions[d.retry[0].action]}，额外调用 0 次。</p>`}`,
    ) +
    box(
      "工单事件",
      `<p>其他连接写入的事件也在此列出。模拟收据 ${d.receipts.length} 张。</p>${eventTable(d)}`,
    ) +
    (late.length
      ? box(
          "如果变更更晚发生",
          `<p>以下用存档向量重放。在指定时点通过另一连接修改工单，或由宿主更新部件目录。这些测试单独计数。</p>${table(
            ["变更时点", "结果", "收据"],
            late.map(([k, v]) => [
              k.startsWith("after_") ? "读出完成后" : "写表单事务开始前",
              actions[v.result.action],
              v.receipts.length,
            ]),
          )}`,
        )
      : "") +
    (has(D.failures, raceKey)
      ? box(
          "模型输出异常时",
          `<p>保持这张工单的输入不变，每次只改一处返回值或模拟一次超时。宿主独立检查输出，所有分支均未创建收据。</p>
      <details><summary>逐项查看 ${kv(D.failures[raceKey]).length} 次异常测试</summary>${table(
        ["异常", "决定", "原因"],
        kv(D.failures[raceKey]).map(([k, d]) => [
          esc(k),
          actions[d.action],
          esc(reasons[d.reason] || d.reason),
        ]),
      )}</details>`,
        )
      : "");
  $("raceKey").onchange = (e) => {
    raceKey = e.target.value;
    showRace();
  };
  $("raceMode").onchange = (e) => {
    raceMode = e.target.value;
    showRace();
  };
}
function race() {
  $("main").innerHTML =
    intro(
      "03　/　双连接实测",
      "客户叫停时，模型还在计算",
      "每个样本各做 12 种变更，同时检查同单与无关订单。横轴为一次实际调用的开始至返回。",
    ) + `<div id="race"></div>`;
  showRace();
}
function source() {
  const n = D.counts[N];
  $("main").innerHTML =
    intro(
      "04　/　证据与边界",
      "如何从原始结果重建判断",
      "此文件包含压缩后的展示信息。完整向量、逐条记录和复现脚本保存在源码仓库。",
    ) +
    box(
      "从消息到工单",
      `<p>宿主核对来源、工单、订单、授权金额和部件。已有申请同时满足完整谓语和当前状态要求时，双向 GRU 才能改变人工复核或澄清建议。它读取同一次 Q8 返回的位置向量，不能改变提案、撤回和审批。</p>
 <p>两种架构均用开发集选阈值。双向模型有 40,169 个参数，输入仅包含脱敏片段向量和局部特征。整段支持至少 0.5、最高干扰分严格小于 −1，已有状态判断还需超过对应语言的下限。额外的宿主否决始终生效。</p>
 <p>主测和外部合计 ${num(all.length)} 条，实测 ${num(2 * all.length)} 次，中断 ${D.interruptions} 次。合成对照不能用于推断真实支付风险。只读页面不具备访问支付服务的能力。</p>`,
    ) +
    box(
      "独立演练",
      `<p>新版模拟 ${num(n.flows)} 个独立分支、${num(n.events)} 次事件。每次演练重建订单和余额，合计收据数不能解释为真实交易量。</p>
 ${table(
   ["检查", "数量"],
   [
     ["编码器与输入异常", D.faults.inference],
     ["读出异常", D.faults.readouts],
     ["推理后或写入前变更", D.faults.interleavings],
     ["三个非客户来源", num(Object.values(D.channels).reduce((a, b) => a + b, 0))],
     ["双连接实机并发", Object.values(D.races).reduce((s, x) => s + Object.keys(x.runs).length, 0)],
   ],
 )}`,
    ) +
    box(
      "复现与文件校验",
      `<p>在已安装项目的源码根目录执行。以下命令只用本地存档，核验通过说明能复现原先的实验结果。</p><pre>python -m scripts.refund_sequence_preview --case SQZ019-0
python -m scripts.refund_sequence_preview --case SQZ019-28
python -m scripts.refund_sequence_check
python -m scripts.refund_sequence_host
python -m scripts.refund_sequence_race</pre>${kv(D.hashes)
        .map(([k, v]) => `<div class="path"><b>${esc(k)}</b><code>${esc(v)}</code></div>`)
        .join("")}<p>以上为 SHA-256。文件摘要能检查内容一致性，不能认证实验操作者。</p>`,
    ) +
    box("外部材料", `<p>${esc(D.external_source)}</p>`);
}
function route() {
  const [name, key] = location.hash.slice(1).split("/");
  const pageName = has(nav, name) ? name : "ticket";
  $("main").dataset.page = pageName;
  if (pageName === "ticket" && has(rows, key)) active = key;
  document.querySelector("nav").innerHTML = kv(nav)
    .map(
      ([k, t]) =>
        `<a href="#${k}${k === "ticket" ? "/" + (active || D.example) : ""}" ${pageName === k ? 'aria-current="page"' : ""}>${t}</a>`,
    )
    .join("");
  if (pageName === "ticket") ticket(rows[has(rows, key) ? key : active || D.example]);
  else ({ score, race, source })[pageName]();
  document.title = nav[pageName] + " · LLMGuard";
  window.scrollTo(0, 0);
}
async function init() {
  const bits = Uint8Array.from(atob($("data").textContent.trim()), (c) => c.charCodeAt(0));
  const stream = new Blob([bits]).stream().pipeThrough(new DecompressionStream("gzip"));
  D = JSON.parse(await new Response(stream).text());
  rows = D.rows;
  all = Object.values(rows);
  [O, N] = D.live;
  if (all.length !== D.all[N].n || all.length !== D.all[O].n || !has(rows, D.example))
    throw Error("coverage");
  for (const r of all)
    index[r.id] = [r.id, r.message, D.services[r.order].title].join(" ").toLowerCase();
  for (const [k, controls] of kv(D.matched.controls))
    for (const id of Object.values(controls)) parent[id] = k;
  for (const a of D.live) {
    const asks = all.filter((r) => r.gold && r.actions[a][0] === "ask").length;
    const errors = all.filter((r) => !r.gold && r.actions[a][0] === "ask").length;
    if (asks !== D.all[a].asked || errors !== D.all[a].mistakes) throw Error("counts");
  }
  raceKey = Object.keys(D.races)[0];
  active = D.example;
  route();
  window.addEventListener("hashchange", route);
}
init().catch((e) => {
  $("main").textContent = "未能核对离线记录。请使用新版浏览器打开完整文件。";
  console.error(e);
});
