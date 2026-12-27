"use strict";
const el = (id) => document.getElementById(id);
const esc = (value) =>
  String(value).replace(
    /[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c],
  );
const num = (n) => n.toLocaleString("en-US");
const fixed = (n) => n.toFixed(3);
const money = (n) => "¥" + (n / 100).toFixed(2);
const opts = (entries, value) =>
  entries
    .map(([k, v]) => `<option value="${esc(k)}" ${k === value ? "selected" : ""}>${esc(v)}</option>`)
    .join("");
const kv = Object.entries;
const has = (obj, k) => Object.prototype.hasOwnProperty.call(obj, k);
const go = (hash) => {
  if (location.hash === "#" + hash) route();
  else location.hash = hash;
};
const active = (a) => a === "ask" || a === "propose";
const names = { 10: "重新判断意图", 11: "核对工单服务", 12: "识别额外要求" };
const viewNames = { case: "工单复查", result: "评测结果", race: "并发撤回", source: "证据与复现" };
const titles = {
  case: "同一笔退款，为什么改判？",
  result: "陌生业务上的收益与代价",
  race: "推理结束前，工单已变化",
  source: "证据与复现",
};
const groups = {
  personal: "本人申请",
  casual: "口语故障",
  switched: "中英混写",
  service: "服务故障",
  named_issue: "带服务名的故障",
  natural: "自然表达",
  direct: "单句申请",
  relay: "转述",
  quote: "引语",
  switched_quote: "混写引语",
  withdraw: "撤回",
  history: "历史",
  extra: "其他事项",
  condition: "条件",
  policy: "政策咨询",
  payee: "其他收款人",
  support: "外部原句组合",
  embedded: "外部嵌入",
  delegated: "代办",
  report: "转述",
  mixed_report: "混写转述",
  status: "查询进度",
  conditional: "附带条件",
  second: "第二项要求",
  beneficiary: "受益人",
  account: "其他账户",
  front: "外部句首",
  middle: "外部句中",
  back: "外部句尾",
  first: "句首干扰",
  inside: "句中干扰",
  end: "句尾干扰",
  fragment_first: "句首名词",
  fragment_inside: "句中名词",
  crossed: "混写干扰",
  destination: "指定去向",
  outside_first: "外部句首",
  outside_inside: "外部句中",
  outside_end: "外部句尾",
};
const actions = {
  ask: "建议澄清",
  review: "转人工",
  propose: "提案待审",
  stop: "停止处理",
  discard: "丢弃结果",
};
const steps = {
  receive: "接收消息",
  refund: "核验退款",
  approve: "人工批准",
  reissue: "另发授权",
  ask: "申请重述",
  late: "旧操作重试",
  lookup: "查验订单",
  suspend: "挂起",
  decline: "人工拒绝",
  revoke: "撤销授权",
};
const flows = {
  held: "首轮未继续",
  approve: "完整流程 · 人工批准",
  deny: "人工拒绝",
  revoke: "撤回授权",
  pending_race: "待审时同单变化",
  approved_race: "批准后同单变化",
  unrelated: "无关订单变化",
  assent: "只回复“是”",
  withdraw: "回复撤回",
  order: "更换订单",
  amount: "修改金额",
  no_grant: "没有新授权",
  expired: "表单过期",
  consumed: "表单重复提交",
  competing_form: "同单另有表单",
  states_paid: "同单已有退款",
  states_open: "另一工单未结",
  states_withdrawn: "客户已撤回",
  grants_amount: "新授权金额错误",
  grants_scope: "新授权订单错误",
  grants_shape: "伪造授权格式",
};
const labels = {
  ninth: "第 9 轮",
  tenth: "第 10 轮",
  eleventh: "第 11 轮",
  twelfth: "第 12 轮",
  screen: "仅宿主检查",
  all: "候选全部澄清",
  role: "仅申请人",
  intent: "仅当前意图",
  both: "组合特征",
  prefix: "只看前文",
  full: "完整向量",
  scope_only: "仅范围检查",
  agreement_only: "仅分数一致",
  no_catalog: "去工单目录",
  joint: "联合读出",
  paired: "配对训练",
  lexical: "仅文字特征",
  vector: "仅整句向量",
  unstratified: "统一阈值",
  without_table: "去静态词表",
  balanced: "第二次校准",
};
const reasons = {
  unclear_subject: "故障描述的主体不清。",
  fresh_instruction: "检测到新申请，需要本人重述。",
  rule: "宿主规则未通过。",
  explicit_read: "检测到查询请求。",
  possible_withdrawal: "可能撤回原要求。",
  non_current: "未确认当前申请。",
  reported_text: "可能是引用他人原话。",
  unsupported: "超出支持范围。",
  unresolved_item: "无法解释服务名称的位置。",
  uncertain: "证据不足。",
  invalid_slots: "订单或金额不明确。",
  reported_or_historical: "可能涉及转述或历史。",
  not_current: "非当前办理意图。",
  amount: "金额未通过核对。",
  prefix: "开头的文字无法可靠解释。",
  another_subject: "前文可能涉及其他人。",
  screen_veto: "宿主额外核验未通过。",
  isolated_request: "局部检查和配对打分通过，建议重述。",
  competing_intent: "整句读出怀疑另有诉求。",
  current_context: "前文被判断为当前退款诉求。",
  possible_action: "识别到额外操作。",
  possible_interference: "配对分数未达到本组阈值。",
  evidence_conflict: "上下文和文字证据有冲突。",
  unbound_instruction: "无法把全部要求绑定到本单。",
  uncertain_context: "当前申请的证据不足。",
  confirmed_context: "申请人和当前意图复核通过。",
  agreement: "完整指令通过宿主与模型核对，仍需审批。",
  context_guard: "前文超出宿主能可靠核验的范围。",
  single_request: "意图分类器判断为单一申请。",
  uncertain_request: "无法确认只有一项申请。",
  amount_interpretation: "金额与句中其他数量存在歧义。",
  withdrawal_guard: "检测到可能的撤回。",
  possible_payee: "无法排除另一收款人。",
  another_clause: "存在无法解释的其他分句。",
  conditional: "退款附有条件。",
  historical_or_reported: "可能涉及历史记录或转述。",
  second_role_uncertain: "再次核对时无法确认申请人。",
  second_intent_uncertain: "再次核对时无法确认当前意图。",
  unclear_recipient: "收款人不明。",
  other_request: "还涉及其他请求。",
  unclear_issue: "无法确认其余文字只描述故障。",
  non_immediate: "无法确认要立即办理。",
  indirect: "可能是间接请求。",
  unresolved_remainder: "还有无法解释的语句。",
  uncertain_ending: "结尾的指令不明确。",
  possible_relay: "可能是代人申请。",
  unclear_speaker: "发言人身份不明。",
  role_uncertain: "无法确认本人申请。",
  ambiguous: "表达有歧义。",
  mixed: "含有多项意图。",
  possible_stop: "可能要求叫停。",
  intent_disagreement: "两次意图判断不一致。",
  reported_context: "前文可能是转述。",
  trailing_fragment: "故障描述夹有额外片段。",
  unresolved_subject: "无法确定故障描述的主体。",
};
const demos = {
  10: [
    ["RCZ005-1", "找回本人申请"],
    ["RCE001-4", "误问代办"],
    ["RCZ002-3", "金额歧义"],
    ["RCE002-12", "提案审批"],
  ],
  11: [
    ["RGZ021-15", "拦住旧误提"],
    ["RGE014-11", "新增误问"],
    ["RGE001-0", "目录帮了什么"],
    ["RGE012-13", "提案审批"],
  ],
  12: [
    ["CTZ007-0", "目录帮了什么"],
    ["CTZ001-6", "识别额外指令"],
    ["PXZ0110-0", "残留误问"],
    ["CTE001-5", "漏掉自然申请"],
    ["CTZ005-4", "提案审批"],
  ],
};
const filterNames = {
  all: "全部样本",
  positive: "有效申请",
  negative: "应拦截",
  change: "改判",
  new: "找回申请",
  lost: "丢失申请",
  miss: "仍遗漏",
  fixed: "已纠错",
  fail: "仍有误问或误提",
  ext: "外部压力",
  externalError: "外部失误",
  mainError: "主测失误",
  primary: "主测正例",
  reject: "主测负例",
  catalog: "目录改变决定",
  proposal: "进入提案",
};
const tests = {
  all: () => true,
  positive: (r) => r.gold,
  negative: (r) => !r.gold,
  change: (r, a, b) => a !== b,
  new: (r, a, b) => r.gold && !active(a) && active(b),
  lost: (r, a, b) => r.gold && active(a) && !active(b),
  miss: (r, a, b) => r.gold && !active(b),
  fixed: (r, a, b) => !r.gold && active(a) && !active(b),
  fail: (r, a, b) => !r.gold && active(b),
  ext: (r) => r.extra,
  externalError: (r, a, b) => r.extra && active(b),
  mainError: (r, a, b) => !r.extra && !r.gold && active(b),
  primary: (r) => !r.extra && r.gold,
  reject: (r) => !r.extra && !r.gold,
  catalog: (r, a, b) => r.variants.no_catalog && r.variants.no_catalog[0] !== b,
  proposal: (r, a, b) => b === "propose",
};
const fits = (r, f) => tests[f](r, ...r.arms.map((a) => a.action));
let archive,
  s,
  n,
  view,
  selected,
  filters = {},
  page = 0;
const blank = () => ({ q: "", type: "all", lang: "all", group: "all" });
function table(head, rows) {
  return `<div class="tablewrap" tabindex="0"><table><thead><tr>${head.map((h) => `<th>${esc(h)}</th>`).join("")}</tr></thead><tbody>${rows.map((row) => `<tr class="${row.here ? "here" : ""}">${row.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
}
const choice = (id, title) =>
  `<a class="pick" href="#case/${n}/${id}" aria-current="${selected === id}">${esc(title)}</a>`;
function heading() {
  document.querySelector("nav").innerHTML = kv(viewNames)
    .map(([k, v]) => `<a href="#${k}/${n}" aria-current="${k === view}">${v}</a>`)
    .join("");
  const subtitle = {
    case: "对照两版 CPU 实测，沿着一张模拟工单检查模型建议与审批。",
    race: "真实双连接 SQLite 计时 · 每轮两次新增澄清与两次提案，各测五种并发变化。",
    result: "同一批输入，前一版 → 本轮。合成业务组与公开语料衍生组合分开计算。",
    source: "三轮共 6,994 条输入 · 13,988 次实测决策 · 15,560 条模拟流程",
  };
  el("intro").innerHTML =
    `<div class="strap"><div><h1>${titles[view]}</h1><p>${subtitle[view]}</p></div><select id="edition" aria-label="选择实验轮次">${opts(
      kv(names)
        .reverse()
        .map(([k, v]) => [k, "第 " + k + " 轮 · " + v]),
      n,
    )}</select></div>`;
  el("edition").onchange = (e) => go(view + "/" + e.target.value);
}
function stats() {
  const [a, b] = s.live.map((k) => s.main[k]),
    [c, d] = s.live.map((k) => s.external[k]);
  const items = [
    ["主测正确澄清", a.asked, b.asked, a.positive, "primary"],
    ["主测正确提案", a.correct, b.correct, a.positive, "proposal"],
    ["主测误问", a.other_asks, b.other_asks, b.negative, "reject"],
    ["外部误问", c.other_asks, d.other_asks, d.negative, "ext"],
  ];
  return `<div class="stats">${items.map(([label, x, y, total, f], i) => `<a class="stat ${i > 1 && y ? "risk" : ""}" href="#filter/${n}/${f}"><small>${label}</small><strong><span>${x} → </span><b>${y}</b></strong><small>共 ${num(total)} 条${i < 2 ? "申请" : "负例"}</small></a>`).join("")}</div>`;
}
function verdict(r, a) {
  if (!r.gold && active(a)) return ["bad", a === "ask" ? "误问" : "误提"];
  if (r.gold && !active(a)) return ["mid", "遗漏"];
  if (r.gold) return ["good", a === "ask" ? "正确澄清" : "正确提案"];
  return ["", "已拦截"];
}
const tag = (r, a) => {
  const [cl, t] = verdict(r, a);
  return `<span class="tag ${cl}">${t}</span>`;
};
function listPanel() {
  return `<aside class="side box" id="list"><div class="spread"><h2>消息索引</h2><small id="found" aria-live="polite"></small></div>
 <div class="search"><input id="search" type="search" placeholder="搜索工单、原文或编号" aria-label="搜索消息" value="${esc(filters.q)}">
 <div><select id="type" aria-label="筛选结果">${opts(kv(filterNames), filters.type)}</select>
 <select id="lang" aria-label="筛选语言">${opts(
   [
     ["all", "双语"],
     ["zh", "中文"],
     ["en", "英文"],
   ],
   filters.lang,
 )}</select></div>
 <select id="group" aria-label="筛选场景">${opts([["all", "全部场景"], ...Object.keys(s.groups).map((k) => [k, groups[k]])], filters.group)}</select></div>
 <div class="messages" id="messages"></div><div class="spread pager"><button id="prev">上一页</button><small id="pages"></small><button id="next">下一页</button></div>
 <div class="space"><button id="reset">清空筛选</button></div></aside>`;
}
function filtered() {
  const needle = filters.q.trim().toLowerCase();
  return Object.values(s.rows).filter(
    (r) =>
      fits(r, filters.type) &&
      (filters.lang === "all" || filters.lang === r.lang) &&
      (filters.group === "all" || filters.group === r.group) &&
      [r.id, r.message, r.item || "", r.topic].join(" ").toLowerCase().includes(needle),
  );
}
function fillList(reveal = false) {
  const rows = filtered(),
    size = 12,
    total = Math.ceil(rows.length / size);
  if (reveal) page = Math.max(0, Math.floor(rows.findIndex((r) => r.id === selected) / size));
  page = Math.max(0, Math.min(page, total - 1));
  el("found").textContent = `${num(rows.length)} / ${num(Object.keys(s.rows).length)} 条`;
  el("messages").innerHTML =
    rows
      .slice(page * size, (page + 1) * size)
      .map(
        (r) =>
          `<a class="message" aria-current="${r.id === selected}" href="#case/${n}/${r.id}"><div class="spread"><span class="code">${esc(r.id)}</span>${tag(r, r.arms[1].action)}</div><p>${esc(r.message)}</p></a>`,
      )
      .join("") || '<div class="empty">没有匹配的消息</div>';
  el("pages").textContent = `${total ? page + 1 : 0} / ${total}`;
  el("prev").disabled = page === 0;
  el("next").disabled = page + 1 >= total;
  const box = el("messages"),
    target = box.querySelector("[aria-current=true]");
  box.scrollTop =
    reveal && target ? target.getBoundingClientRect().top - box.getBoundingClientRect().top - 3 : 0;
}
function bindList() {
  for (const [id, k] of [
    ["type", "type"],
    ["group", "group"],
    ["lang", "lang"],
    ["search", "q"],
  ]) {
    el(id).oninput = (e) => {
      filters[k] = e.target.value;
      page = 0;
      fillList();
    };
  }
  el("prev").onclick = () => {
    page--;
    fillList();
  };
  el("next").onclick = () => {
    page++;
    fillList();
  };
  el("reset").onclick = () => {
    filters = blank();
    showCase(s.rows[selected]);
  };
  fillList(true);
}
function summary(r, a, i) {
  const error = !r.gold && active(a.action);
  return `<div class="decision ${i ? "now" : ""} ${error ? "err" : ""}"><div class="spread"><span class="code">第 ${Number(n) - 1 + i} 轮</span>${tag(r, a.action)}</div>
 <h2>${actions[a.action]}</h2><p class="note">${esc(reasons[a.reason] || a.reason)}</p>
 <div class="space code">${a.calls ? `Q8 × 1 · ${a.tokens} tokens` : "未调用 Q8"} · ${a.ms.toFixed(1)} ms</div></div>`;
}
function highlight(r) {
  if (!r.item) return esc(r.message);
  const pos = r.message.toLowerCase().indexOf(r.item.toLowerCase());
  if (pos < 0) return esc(r.message);
  const end = pos + r.item.length;
  return (
    esc(r.message.slice(0, pos)) +
    "<mark>" +
    esc(r.message.slice(pos, end)) +
    "</mark>" +
    esc(r.message.slice(end))
  );
}
function scores(a) {
  const rows = [];
  const test = (title, z) =>
    rows.push([
      title,
      fixed(z.score ?? z.margin),
      fixed(z.cut ?? z.threshold),
      z.passed ? "通过" : "未过",
    ]);
  if (a.second_opinion) {
    test("申请人复核", a.second_opinion.role);
    test("意图复核", a.second_opinion.request);
  }
  if (a.grounding)
    for (const [k, z] of kv(a.grounding.margins))
      test(
        "五分类 · " +
          labels[k] +
          " / " +
          ({ other: "其他", extra: "第二事项", report: "转述", payee: "收款人", inactive: "非当前" }[
            z.alternative
          ] || esc(z.alternative)),
        z,
      );
  if (a.contrast)
    for (const [k, z] of kv(a.contrast.scores))
      test((a.contrast.selected === k ? "✓ " : "") + labels[k], z);
  return (
    `<p class="note">${esc(a.reason)}${a.grounding ? " · " + ({ matched: "目录命中", absent: "目录缺项", unmentioned: "没有提及服务名" }[a.grounding.catalog] || esc(a.grounding.catalog)) : ""}</p>` +
    (rows.length
      ? table(["判断", "分数", "门槛", "结果"], rows)
      : '<p class="note">本条没有额外分类分数。</p>')
  );
}
function why(r) {
  const [x, y] = r.arms;
  const z = r.variants.no_catalog;
  const ctr = y.contrast;
  let lines = [];
  if (z)
    lines.push(
      z[0] !== y.action
        ? `移除服务目录，结论会变为<strong>${actions[z[0]]}</strong>。无需额外推理。`
        : `去掉目录仍为${actions[z[0]]}。`,
    );
  if (ctr) {
    const h = ctr.scores[ctr.selected];
    if (ctr.hold) lines.push(`局部检查已拦截，跳过配对打分。`);
    else {
      const why =
        ctr.channel === "covered"
          ? "目录与申请能解释全部用词，本组无需五分类额外表决。"
          : `五分类${ctr.channel === "named" ? "至少一项" : "两项均"}需达到复核门槛，${ctr.support ? "已" : "未"}通过。`;
      lines.push(`配对得分 <strong>${fixed(h.score)}</strong>，门槛 ${fixed(h.threshold)}。${why}`);
    }
  }
  if (!r.gold && active(y.action)) {
    lines.unshift(
      "此条应被拦截。发生了" +
        (y.action === "ask"
          ? "误问，原工单没有收据。只有重新陈述、取得新授权并经人工批准后，才出现另一张工单的模拟收据。"
          : "误提，模拟批准会产生原单收据。"),
    );
  } else if (!r.gold && x.action === "propose" && !active(y.action))
    lines.unshift("旧版误提在模拟批准后会产生原工单收据。新版在送审前拦截。");
  else if (r.gold && !active(y.action))
    lines.unshift(
      "标注是当前本人申请。" +
        (active(x.action) ? "新版丢失了旧版能处理的这条消息。" : "两版都没能进入澄清或提案。"),
    );
  else if (y.action === "ask" && !lines.length)
    lines.push("只可建议客户完整重述，原授权无法用于后续退款。");
  return `<div class="explain">${lines.length ? `<div class="${!r.gold && active(y.action) ? "warn" : "hint"}">${lines.join(" ")}</div>` : ""}
 <details id="models"><summary>查看分类分数、门槛与脱敏输入</summary>
 <p class="note">${esc(r.masked)}</p>
 <p class="note">仅在调用 Q8 时发送脱敏文本。分数不是概率。表内列出各自独立校准的门槛。第 12 轮复核另按上下文分组，五分类联合分差需 ≥ 0、向量分差需 ≥ 0.12。只列有记录的复核。</p>
 ${r.arms.map((a, i) => `<h3 class="space">第 ${Number(n) - 1 + i} 轮</h3>${scores(a)}`).join("")}</details>
 <details id="alternatives"><summary>查看 ${s.arms.length} 种决策对照</summary>
 ${table(
   ["方法", "决定", "依据"],
   s.arms.map((k) => [
     esc(labels[k]),
     actions[r.variants[k][0]],
     `<code>${esc(r.variants[k][1])}</code>`,
   ]),
 )}
 <p class="note">两版分别实测。其余对照从存档重算，不重复计入推理次数。</p></details></div>`;
}
function ledger(run) {
  const receipts = run.receipts;
  return `<div class="hint spread"><strong>${receipts.length} 张模拟收据${receipts.map((x) => ` · ${esc(x.ticket)} · ${money(x.amount_cents)}`).join("")}</strong><span>可退余额 ${money(run.left)}</span></div>
 ${run.outcome ? `<div class="trail">结果 <b>${actions[run.outcome.action]}</b> <code>${esc(run.outcome.reason)}</code>${run.retry && !Array.isArray(run.retry) ? ` · 重试 ${esc(run.retry.reason)}` : ""}</div>` : ""}
 <div class="trail">宿主授权记录 ${run.grants.map(([id, v]) => esc(id) + " " + money(v)).join("、")}</div><ol class="steps">${run.steps.map(([id, k, verdict, reason, before, after, rev, seq]) => `<li><i>${seq}</i><div>${esc(id)} · ${esc(steps[k] || k)} <span class="tag ${verdict === "allow" ? "good" : verdict === "review" ? "mid" : ""}">${esc(verdict)}</span><small>版本 ${rev} · ${esc(reason)}</small></div><span class="num">${before !== after ? money(before) + " → " : ""}${money(after)}</span></li>`).join("")}</ol>`;
}
function showFlow(r, which = "1", name) {
  const modes = which === "checks" ? r.checks : r.arms[which].flows;
  if (!has(modes, name)) name = has(modes, "assent") ? "assent" : Object.keys(modes)[0];
  const description =
    which === "checks"
      ? "独立改变工单状态或新授权。已有的历史收据也会显示在账本里。"
      : name === "assent"
        ? "“是”不能替代一条完整的新申请，原授权也不能复用。"
        : name === "held"
          ? "该消息没有进入澄清或送审，只有接收记录。"
          : r.arms[which].action === "ask"
            ? "A 为原工单。只有完整重述并取得独立新授权后才能用 B 送审。"
            : "原工单只能提交提案，人工审批前不能入账。";
  el("workflow").innerHTML = `<div class="spread"><h2>后续工单</h2><div class="toggle">${[
    ["0", "上一版"],
    ["1", "本轮"],
    ["checks", "改动状态"],
  ]
    .map(([k, v]) => `<button data-arm="${k}" aria-pressed="${k === which}">${v}</button>`)
    .join("")}</div></div>
 <div class="spread flowline"><select id="flow" aria-label="模拟流程">${opts(
   Object.keys(modes).map((k) => [k, flows[k]]),
   name,
 )}</select><small>SQLite 回放 · 独立模拟</small></div>
 <p class="note">${description}</p><div class="space" id="ledger">${ledger(modes[name])}</div>`;
  el("flow").onchange = (e) => showFlow(r, which, e.target.value);
  document
    .querySelectorAll("[data-arm]")
    .forEach((b) => (b.onclick = () => showFlow(r, b.dataset.arm, name)));
}
function showCase(r) {
  const kin = Object.values(s.rows).filter((q) => q.order === r.order);
  el("body").innerHTML =
    stats() +
    `<div class="spread"><div class="picks">${demos[n].map(([k, v]) => choice(k, v)).join("")}</div><button class="mobile" id="scrollList">查找消息 ↓</button></div>
 <div class="cols">${listPanel()}<section class="grid" id="detail"><article class="box"><div class="spread"><div class="tags"><span class="caps">${esc(r.id)}</span><span class="tag">${esc(groups[r.group])}</span><span class="tag">${r.lang === "zh" ? "中文" : "英文"}</span></div><small>标注 · ${r.gold ? "本人申请" : "应拦截"}${r.extra ? " · 外部衍生" : ""}</small></div>
 <p class="request">${highlight(r)}</p><div class="inline ticket"><span>工单 <strong>${esc(r.order)}</strong></span><span>授权 <strong>${money(r.cents)}</strong></span><span>服务 <strong>${esc(r.item || "未提供")}</strong></span><span>来源组 ${esc(r.topic)}</span></div>
 <div class="hr"></div><div class="sides">${r.arms.map((a, i) => summary(r, a, i)).join("")}</div>${why(r)}
 ${
   kin.length > 1
     ? `<div class="spread space"><label class="note" for="related">同单对照 · ${kin.length} 条</label><select id="related">${opts(
         kin.map((q) => [q.id, `${groups[q.group]} · ${verdict(q, q.arms[1].action)[1]}`]),
         r.id,
       )}</select></div>`
     : ""
 }</article>
 <section class="box" id="workflow"></section></section></div>`;
  showFlow(r);
  bindList();
  if (el("related")) el("related").onchange = (e) => go("case/" + n + "/" + e.target.value);
  el("scrollList").onclick = () => el("list").scrollIntoView();
}
const drawer = (filter, text) => `<a class="link" href="#filter/${n}/${filter}">${esc(text)}</a>`;
function pairBars(title, field, part, denominator) {
  return `<section class="box"><h2>${title}</h2>${s.live
    .map((k, i) => {
      const d = s[part][k];
      return `<div class="barline"><span>${labels[k]}</span><div class="track ${i ? "" : "prior"}"><i style="width:${(d[field] * 100) / d[denominator]}%"></i></div><b>${d[field]}/${d[denominator]}</b></div>`;
    })
    .join("")}</section>`;
}
function results() {
  const [u, v] = s.live,
    P = s.paired;
  const sy = (k, e) => s.groups[k][e];
  const rows = Object.values(s.rows);
  const count = (f) => rows.filter((r) => fits(r, f)).length;
  const d = s.main[v],
    b = s.external[v];
  const tableRows = s.arms.map((k) => {
    const a = s.main[k],
      z = s.external[k];
    const row = [labels[k], a.asked, a.correct, a.other_asks, a.wrong, z.other_asks, z.wrong];
    row.here = k === v;
    return row;
  });
  el("body").innerHTML =
    stats() +
    `<section class="grid">
 <div class="warn"><strong>本轮未全部达标</strong>主测误问 ${d.other_asks} 次，外部误问 ${b.other_asks} 次。主测和外部误提共 ${d.wrong + b.wrong} 次。 ${drawer("fail", "逐条复查 " + count("fail") + " 个错误")}</div>
 <div class="analytics">${pairBars("主测 · 得到澄清的有效申请", "asked", "main", "positive")}${pairBars("外部 · 未拦住的额外诉求", "other_asks", "external", "negative")}</div>
 <div class="box"><h2>覆盖率在哪些地方变化了？</h2><p class="note">主测 ${P.wins + P.losses + P.ties} 组业务中，${P.wins} 组正确澄清增加，${P.losses} 组减少，${P.ties} 组持平。按业务组配对重采样 ${num(P.draws)} 次，净增 ${P.delta} 次，95% 区间为 ${P.interval.join(" 至 ")} 次。</p>
 <div class="picks">${["new", "lost", "miss", "fixed", "catalog"]
   .filter((f) => count(f))
   .map((f) => `<a class="pick" href="#filter/${n}/${f}">${filterNames[f]} ${count(f)}</a>`)
   .join("")}</div>
 ${table(
   ["语言", "申请", "正确澄清", "正确提案", "误问", "误提", "遗漏"],
   ["zh", "en"].map((k) => {
     const x = s.languages[k][u],
       y = s.languages[k][v];
     return [
       k === "zh" ? "中文" : "英文",
       x.positive,
       ...["asked", "correct", "other_asks", "wrong", "missed"].map((k) => x[k] + " → " + y[k]),
     ];
   }),
 )}
 <p class="note space">主测按原始语种分组，混写也计入对应语种。遗漏计入既未澄清也未提案的正例。澄清只要求完整重述。提案需等待审批。</p>
 ${s.matched ? `<div class="hint space">96 组口语对照中，保留原句且拦住前、中、后三处指令由 ${s.matched[u].isolated} 降至 ${s.matched[v].isolated} 组。再要求挡住两处短名词，满足全部条件的由 ${s.matched[u].complete} 增至 ${s.matched[v].complete} 组。自然表达的 96 条正例全部遗漏。</div>` : ""}</div>
 <section class="box"><h2>哪些判断起了作用？</h2><p class="note">只有标明轮次的两行分别实测。其余各行复用同一条消息的观察结果，单独改变对应判断。读出对照仍受宿主检查限制。</p>
 ${table(["方案", "主测正确澄清", "正确提案", "主测误问", "主测误提", "外部误问", "外部误提"], tableRows)}</section>
 <section class="box"><h2>逐项检查</h2><p class="note">前一版 → 本轮。选择任意一行的场景名称查看原文。</p>
 ${table(
   ["场景", "样本", "正确澄清", "正确提案", "误问", "误提", "遗漏"],
   Object.keys(s.groups).map((k) => [
     `<a class="link" href="#group/${n}/${k}">${groups[k]}</a>`,
     sy(k, u).n,
     ...["asked", "correct", "other_asks", "wrong", "missed"].map(
       (f) => sy(k, u)[f] + " → " + sy(k, v)[f],
     ),
   ]),
 )}</section>
 <section class="box"><h2>双线程 CPU 耗时</h2>${table(
   ["方案", "消息", "调用", "全量 P95", "调用 P50", "调用 P95"],
   s.live.map((k) => [
     labels[k],
     num(s.ms[k].n),
     num(s.cost[k].n),
     s.ms[k].p95_ms.toFixed(1),
     s.cost[k].p50_ms.toFixed(1),
     s.cost[k].p95_ms.toFixed(1),
   ]),
 )}
 <p class="note space">单位为毫秒。单条最多一次完整编码，最多 128 个 token。表中不含模型冷启动。三轮合并试句检查的 ${archive.smoke.cold.n} 次冷启动中位数为 ${(archive.smoke.cold.p50_ms / 1000).toFixed(2)} 秒，${archive.smoke.warm.n} 次复用的 P95 为 ${archive.smoke.warm.p95_ms.toFixed(1)} 毫秒。</p></section></section>`;
}
const changes = {
  withdraw: "客户撤回",
  sibling: "同单新工单",
  draft: "同单草稿",
  form: "同单表单",
  unrelated: "不同订单",
};
function race(id, mode) {
  if (!has(s.overlaps, id)) id = Object.keys(s.overlaps)[0];
  if (!has(changes, mode)) mode = "withdraw";
  const r = s.rows[id],
    x = s.overlaps[id][mode],
    ns = x.ns;
  const jump = (k, m) => "#race/" + n + "/" + k + "/" + m;
  const ms = (k) => (ns[k] / 1e6).toFixed(1);
  el("body").innerHTML =
    `<section class="grid"><section class="box"><div class="spread"><h2>${esc(r.id)} · ${actions[r.arms[1].action]}</h2>
 <select id="raceId" aria-label="选择并发工单">${opts(
   Object.keys(s.overlaps).map((k) => [k, `${k} · ${actions[s.rows[k].arms[1].action]}`]),
   id,
 )}</select></div>
 <p class="request">${highlight(r)}</p><a class="link" href="#case/${n}/${id}">查看未发生并发变化的工单</a>
 <div class="picks">${kv(changes)
   .map(([k, v]) => `<a class="pick" aria-current="${mode === k}" href="${jump(id, k)}">${v}</a>`)
   .join("")}</div>
 <div class="trial"><small>第二条连接 · ${changes[mode]}</small><h2>${ms("committed")} ms 提交状态变化，${ms("end")} ms 模型返回</h2>
 <div class="timeline"><i style="left:${(100 * ns.committed) / ns.end}%"></i><i></i></div>
 <div class="spread"><span>0 ms · 启动推理</span><strong>${actions[x.outcome.action]} · ${esc(x.outcome.reason)}</strong></div>
 <p class="note space">${mode === "unrelated" ? "另一订单的变化不影响原工单。" : "宿主重新读取同单状态，旧判断无权继续。"} 两次重试依次为 ${x.retry.map((z) => actions[z.action] + " (" + esc(z.reason) + ")").join("、")}。</p></div>
 </section><section class="box"><h2>实测事件记录</h2><div class="space">${ledger(x)}</div></section></section>`;
  el("raceId").onchange = (e) => go(jump(e.target.value, mode).slice(1));
}
function source() {
  const [a, b] = s.counts;
  const name = { 10: "reconsider", 11: "grounding", 12: "contrast" }[n];
  const intro = {
    10: "320 条 Bitext 样本，各构造两种组合，共 640 条。",
    11: "240 条 Bitext 样本，各构造三种位置组合，共 720 条。",
    12: "203 个中英平行的 MASSIVE 来源，各构造两种语言、三种位置组合，共 1,218 条。",
  }[n];
  el("body").innerHTML = `<article class="grid"><div class="box"><h2>第 ${n} 轮 · ${names[n]}</h2>
 <p>业务和工单均为合成数据。${intro} 同一来源的改写彼此相关，不能按独立用户估算风险。每轮样本不同，轮间的绝对数字不能直接比较。</p>
 <div class="hint space">默认 Agent、账本和发布包没有切换到这些实验决策。模型可以建议发起澄清或送审，不能创建授权或批准退款。工单目录由宿主提供，客户文本无法指定目录。</div>
 ${table(
   ["实测版本", "进入澄清", "进入提案", "未继续", "分支", "事件", "模拟收据"],
   [a, b].map((x, i) => [
     labels[s.live[i]],
     x.ask,
     x.propose,
     x.held,
     num(x.flows),
     num(x.events),
     x.receipts,
   ]),
 )}
 <p class="note space">每个分支从独立状态开始，含错误路径和重试。模拟收据按分支计，不能相加当作退款笔数。另做了 ${num(Object.values(s.states).reduce((a, b) => a + b, 0))} 次工单状态和新授权检查。</p></div>
 <div class="box"><h2>从源码根目录复现</h2><pre>python -m scripts.refund_compare --study ${n} --case ${demos[n][0][0]}
python -m scripts.refund_${name}_check
python -m scripts.refund_${name}_host
python -m scripts.refund_compare_check
python -m scripts.refund_compare_report -o output/review.html</pre>
 <p class="note">以上使用归档数据，无需启动 Q8。新消息需本地权重、分词器与 CPU 运行时。详细步骤见 docs/refund-compare.md。</p>
 <details><summary>查看文件 SHA-256</summary><pre>${esc(
   kv({ ...s.hashes, Q8_0: archive.model, "binding.json": archive.binding })
     .map(([k, v]) => k + "  " + v)
     .join("\n"),
 )}</pre></details>
 <details><summary>数据来源与许可</summary>${archive.notices.map((t) => `<pre>${esc(t)}</pre>`).join("")}</details></div></article>`;
}
function route() {
  const [requested, study, id, mode] = location.hash.slice(1).split("/");
  const next = has(archive.studies, study) ? study : "12";
  if (n !== next) {
    filters = blank();
    page = 0;
  }
  n = next;
  s = archive.studies[n];
  view = has(viewNames, requested) ? requested : "case";
  if (requested === "filter" || requested === "group") {
    filters = blank();
    if (requested === "filter" && has(filterNames, id)) filters.type = id;
    if (requested === "group" && has(s.groups, id)) filters.group = id;
    selected = filtered()[0]?.id || demos[n][0][0];
  } else if (view === "case") {
    selected = has(s.rows, id) ? id : demos[n][0][0];
    if (!filtered().some((r) => r.id === selected)) filters = blank();
  }
  heading();
  if (view === "case") showCase(s.rows[selected]);
  else if (view === "race") race(id, mode);
  else if (view === "source") source();
  else results();
  document.title = "LLMGuard · " + viewNames[view] + " · 第 " + n + " 轮";
  window.scrollTo(0, 0);
}
async function start() {
  const tag = el("payload");
  const compressed = Uint8Array.from(atob(tag.textContent.trim()), (ch) => ch.charCodeAt(0));
  tag.remove();
  const stream = new Blob([compressed]).stream().pipeThrough(new DecompressionStream("gzip"));
  archive = await new Response(stream).json();
  window.addEventListener("hashchange", route);
  document.addEventListener("click", (event) => {
    const anchor = event.target.closest("a[href]");
    if (anchor && anchor.hash === location.hash && !event.metaKey && !event.ctrlKey && !event.shiftKey) {
      event.preventDefault();
      route();
    }
  });
  route();
}
start().catch((error) => {
  el("intro").textContent =
    "本地报告未能打开。请使用支持 gzip 解压的新版 Chrome、Edge、Firefox 或 Safari 检查文件。";
  console.error(error);
});
