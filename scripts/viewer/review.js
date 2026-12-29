"use strict";
(() => {
  const el = id => document.getElementById(id);
  const all = JSON.parse(el("dataset").textContent);
  const descriptions = {
    hold: ["新业务留出", "Dual 修复版", "追加故障检查", "20 个双语业务。12 次误问来自 3 个英文业务的同一种布局描述。少问对的 4 条都来自中文风向尾板工单。"],
    dev: ["开发集", "Dual 修复版", "追加故障检查", "12 个双语业务。所有正确澄清集中于同一个英文业务，60 条中文正例均未澄清。"],
    prospect1: ["已退款复核", "历史 Dual", "申请校验后", "16 个双语业务，针对完成时和礼貌申请的复核。搜索 AUZ002 可对照已退致谢和明确请求。歧义句单列。"],
    intent: ["申请时态", "历史 Dual", "申请校验后", "同一批 80 张语言工单只改申请尾句。明确已退、歧义致谢和当前申请分别计数。下方可逐条查看修复后的七个研究入口。"],
    paired: ["配对反例", "历史 Dual", "申请校验后", "640 条旧题反例替换为相同的 8 种申请尾句。只能核对反例，不能衡量召回。"],
    strict: ["明确完成时", "历史 Dual", "申请校验后", "80 条明确完成时对照。两条路径都没有写表。"],
    fresh: ["第 18、19 轮", "Focus", "Dual 第二版", "同一批已见题上的历史建议。前向检查挡下了 FCE027-7，也丢掉 6 条中文正例。外部反例没有进入新增判断。"],
    probe: ["旧题诊断", "Dual 修复版", "追加故障检查", "事后在旧业务上固定申请尾句，替换故障描述。仅用于定位分支，不并入新业务留出集。"],
    separation: ["正常分离", "Dual 修复版", "追加故障检查", "对比部件损坏和正常分离。全部 72 条中文反例在宿主处被判为歧义，模型没有收到这些反例。"],
    perforation: ["中文换词", "Dual 修复版", "追加故障检查", "只改正常分离组的中文反例。中文正例和英文全部消息复用上一组题面，分组数字不能相加。"]
  };
  const actions = {ask:"澄清意图",review:"转人工",stop:"停止",discard:"丢弃",propose:"提出退款方案"};
  const tags = {caught:["拦下误问","good"], lost:["丢失正例","bad"],wrong:["仍有误问","bad"],kept:["正确澄清","good"],unclear:["歧义单列","neutral"],miss:["正例未澄清","neutral"],blocked:["未误问","neutral"],offer:["提出方案","neutral"]};
  const labels = {positive:"正例",negative:"明确反例",unscored:"歧义句"};
  const branches = {read:"模型读取",joint:"联合头运行",joint_eligible:"前序同意",expanded:"扩展读取",forward:"前向检查",candidate:"筛查候选"};
  const reasons = {
    uncertain_failure:"未能确认部件存在故障，转人工复核。",refund_completed:"消息提到已经退款，不再写入新的意图问题。",
    acknowledgement:"检测到致谢，缺少可独立确认的当前申请。",unconfirmed_request:"缺少明确的当前申请。",unbound_request:"未绑定唯一订单与金额。",
    forward_intrusion:"前向模型判断可能夹带其他操作，峰值达到 1.0 后转人工。",
    context_guard:"上下文证据未满足澄清条件。",withdrawal_guard:"撤回检查阻止继续处理。",non_immediate:"申请没有要求立即处理。",
    dual_request:"通过申请与上下文检查，允许追问一次退款意图。",supported_defect:"部件证据支持追问退款意图。",
    possible_instruction:"发现可能的附加指令。",ambiguous:"语义有歧义，保留人工判断。"
  };
  const create = (tag, text, name) => {
    const node=document.createElement(tag);
    if (text !== undefined) node.textContent=text;
    if (name) node.className=name;
    return node;
  };
  const ask = arm => arm.written ?? (arm.action === "ask");
  function category(r) {
    if (r.label==="unscored") return "unclear";
    if (r.label==="negative") return ask(r.after) ? "wrong" : ask(r.before) ? "caught" : "blocked";
    if (ask(r.after)) return "kept";
    if (ask(r.before)) return "lost";
    return r.after.action==="propose" ? "offer" : "miss";
  }
  const rank = ["caught","lost","wrong","kept","unclear","miss","offer","blocked"];
  let tab, rows, visible, current, page, exactGroup = null;
  const perPage=6;
  function overview() {
    const count = (label,arm) => rows.filter(r=>r.label===label && (!arm || ask(r[arm]))).length;
    const compare = (title,before,after) => {
      const block=create("div",undefined,"metric");
      const numbers=create("b",String(before));
      if (after!==undefined) numbers.append(create("i"," → "),String(after));
      block.append(numbers,title);
      el("metrics").append(block);
    };
    el("metrics").replaceChildren();
    compare("消息总数",rows.length.toLocaleString("zh-CN"));
    compare(count("negative")+" 条反例中的误问",count("negative","before"),count("negative","after"));
    compare(count("positive")+" 条正例中的正确澄清",count("positive","before"),count("positive","after"));
    compare("Q8 调用次数",...["before","after"].map(arm=>rows.reduce((n,r)=>n+r[arm].calls,0)));
    const proposals=["before","after"].map(arm=>rows.filter(r=>r[arm].action==="propose").length);
    el("note").textContent=descriptions[tab][3]+"　提案 "+proposals.join(" → ")+"，歧义 "+count("unscored")+" 条，其中追问 "+count("unscored","before")+" → "+count("unscored","after")+"。上方数字为本组全量。";
    const reach=el("reach");
    reach.replaceChildren();
    if (!all[tab]?.metrics) return;
    const m=all[tab].metrics;
    const table=create("table");
    const head=table.createTHead().insertRow();
    for(const title of ["判断分支","中文正例","中文反例","英文正例","英文反例"]) head.append(create("th",title));
    const body=table.createTBody();
    for(const [branch,title] of Object.entries(branches)) {
      const tr=body.insertRow();
      tr.append(create("th",title));
      for(const lang of ["zh","en"]) for(const label of ["positive","negative"]) {
        const side=m[lang].reach[branch][label];
        const cell=tr.insertCell();
        cell.textContent=side.businesses+" / "+side.rows;
        if (side.businesses<3) cell.className="low";
      }
    }
    const detail=create("details");
    detail.append(create("summary","逐业务正确澄清差值与配对区间"));
    const paired=m.all.paired;
    detail.append(create("p","每个业务平均变化 "+paired.mean+" 次，95% 重采样区间 ["+paired.interval.join(", ")+"]。"));
    detail.append(create("p",Object.entries(paired.per_business).map(([k,v])=>k+" "+(v>0?"+":"")+v).join("　")));
    reach.append(create("h2","多少反例实际到达了这个分支？"),create("p","每格为业务数 / 消息数。浅橙色表示不足 3 个业务。分支之间有重叠，排除歧义句。"),table,detail);
  }
  function controlTable(r) {
    const panel=el("reach");
    panel.replaceChildren();
    if (!r) return;
    const table=create("table");
    const head=table.createTHead().insertRow();
    for(const title of ["研究入口","决定","读取","原因"]) head.append(create("th",title));
    const body=table.createTBody();
    const names={Components:"14 部件",Tokens:"15 逐位置",SequenceAgent:"16 上下文",BridgeAgent:"17 Bridge",FocusAgent:"18 Focus",DualAgent:"19 Dual",SupervisedAgent:"20 筛查"};
    for(const [name,title] of Object.entries(names)) {
      const record=r.controls[name];
      const tr=body.insertRow();
      tr.append(create("th",title),create("td",record.action==="ask"?"已写表":actions[record.action]),create("td",record.calls+" 次"),create("td",record.reason,"mono"));
    }
    panel.append(create("h2","同一句话，修复后的七个入口如何处理？"),create("p",r.key+" · 各用一张独立合成工单。预览与允许写表时的决定一致，均无收据。这里只展示所选消息。"),table);
  }
  function detail(r) {
    current=r;
    if (tab==="intent" || tab==="strict") controlTable(r);
    el("detail").hidden=!r;
    if (!r) return;
    el("key").textContent=r.key;
    el("gold").textContent=labels[r.label]+" · "+(r.lang==="zh"?"中":"英");
    el("gold").className="neutral";
    el("message").textContent=r.message;
    el("compare").replaceChildren();
    [r.before,r.after].forEach((d,i)=>{
      const box=create("div",undefined,"arm");
      const form=tab==="fresh" ? "存档建议" : ask(d) ? "已写入 intent" : "未写表";
      box.append(create("small",descriptions[tab][i+1]),create("b",actions[d.action]),create("p",form+" · "+d.calls+" 次读取 · "+d.tokens+" token"),create("p",d.reason,"mono"));
      el("compare").append(box);
    });
    const [label,color]=tags[category(r)];
    el("why").className=color;
    let why=reasons[r.after.reason] || ("系统判断为「"+actions[r.after.action]+"」。");
    if (category(r)==="lost") why+=" 这条申请有明确标签，本次处理漏掉了它。";
    el("why").replaceChildren(create("b",label+"　"),why);
    const info=el("extra");
    info.replaceChildren(create("p","业务 "+r.group+"　·　题型 "+r.kind));
    if (r.peak!=null) info.append(create("p","前向峰值 "+r.peak+"　·　阈值 1.0"));
    if (r.prior) info.append(create("p",(tab==="fresh"?"历史 Bridge":"历史 Focus")+"　"+actions[r.prior.action]+"　"+r.prior.reason));
    if (r.joint) info.append(create("p","Focus 联合头否决　"+r.joint));
    if (r.request_guard) info.append(create("p","独立复算申请条件　"+r.request_guard+"　"+reasons[r.request_guard]));
    if (r.reach) info.append(create("p","实际到达　"+Object.keys(branches).filter(b=>r.reach[b]).map(b=>branches[b]).join("、").replace(/^$/,"宿主提前处理")));
    else if (r.expanded || r.after.expanded) info.append(create("p","使用扩展读取"));
    el("related").replaceChildren();
    for (const [name,predicate] of [["同业务",x=>x.group===r.group],["同语言正例",x=>x.group===r.group&&x.lang===r.lang&&x.label==="positive"],["同语言反例",x=>x.group===r.group&&x.lang===r.lang&&x.label==="negative"]]) {
      const related=rows.filter(predicate);
      if (!related.length || (related.length===1 && related[0]===r)) continue;
      const btn=create("button",name+" · "+related.length);
      btn.onclick=()=>{clear();exactGroup=r.group;if(name!=="同业务"){el("lang").value=r.lang;el("result").value=name==="同语言正例"?"positive":"negative";}filter();};
      el("related").append(btn);
    }
  }
  function draw() {
    el("list").replaceChildren();
    el("total").textContent=visible.length+" 条";
    const pages=Math.ceil(visible.length/perPage);
    el("page").textContent=(pages?page+1:0)+" / "+pages;
    el("prev").disabled=page<=0;
    el("next").disabled=page+1>=pages;
    if (!pages) el("list").append(create("p","没有匹配的工单，请清空搜索或更换筛选条件。","empty"));
    for (const r of visible.slice(page*perPage,(page+1)*perPage)) {
      const button=create("button");
      const line=create("div",undefined,"line");
      const [label,color]=tags[category(r)];
      line.append(create("code",r.key),create("span",label,"tag "+color));
      button.append(line,create("span",r.message,"preview"));
      button.setAttribute("aria-current",String(current===r));
      button.onclick=()=>{
        detail(r);
        for (const item of el("list").children) item.setAttribute("aria-current",String(item===button));
        if(matchMedia("(max-width:920px)").matches) el("detail").scrollIntoView({block:"start"});
      };
      el("list").append(button);
    }
  }
  function clear() { exactGroup=null;for(const id of ["query","lang","result"]) el(id).value=""; }
  function filter() {
    const q=el("query").value.trim().toLowerCase(), lang=el("lang").value, result=el("result").value;
    visible=rows.filter(r=>(!lang||r.lang===lang)&&(!result||category(r)===result||r.label===result)&&
      (exactGroup===null ? [r.key,r.message,r.group,r.kind].some(s=>s.toLowerCase().includes(q)) : r.group===exactGroup));
    page=0;detail(visible[0]);draw();
  }
  function select(name) {
    tab=name;
    for(const b of el("tabs").children) b.setAttribute("aria-pressed",String(b.dataset.tab===name));
    rows=(all[name]?.rows || all.audit.rows.filter(r=>r.suite===name)).slice();
    rows.sort((a,b)=>rank.indexOf(category(a))-rank.indexOf(category(b)));
    clear();overview();filter();
  }
  for (const [name,title] of [["positive","所有正例"],["negative","所有反例"]]) el("result").add(new Option(title,name));
  for (const [name,[title]] of Object.entries(descriptions)) {
    const button=create("button",title);
    button.dataset.tab=name;
    button.onclick=()=>select(name);
    el("tabs").append(button);
  }
  el("prev").onclick=()=>{page--;detail(visible[page*perPage]);draw();};
  el("next").onclick=()=>{page++;detail(visible[page*perPage]);draw();};
  for(const id of ["query","lang","result"]) el(id).oninput=filter;
  select("hold");
})();
