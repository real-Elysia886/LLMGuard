(() => {
  "use strict";
  const el = id => document.getElementById(id);
  const data = JSON.parse(el("data").textContent);
  const fields = {chosen:"明确选择",history:"历史付款",ceiling:"可退上限",unsure:"仍在犹豫",background:"背景陈述",cancel:"撤回",mismatch:"金额不符"};
  const codes = {zh:"中文",en:"英文",mix:"中英混合"};
  const node = (tag,txt,cls) => {
    const n=document.createElement(tag);
    if (txt != null) n.textContent=txt;
    if (cls) n.className=cls;
    return n;
  };
  const val = k => el(k).value;
  const runs = () => data.phases[val("phase")];
  const options = () => [val("left"),val("right")];
  const format = t => t==null ? "无样本" : t.toFixed(1);
  const sum = stats => stats.history+stats.ceiling+stats.unsure;
  const path = r => JSON.stringify([r.trace.asked,r.trace.confirmed,r.trace.sent,r.trace.calls]);
  let i = 0;

  const methods = {
    stop:"总是停止", words:"字词分类头", oldbase:"基座 · 旧头", base:"基座 · 新头",
    task:"追问专项 · 共享", s411:"短答 LoRA 411", s587:"短答 LoRA 587", s941:"短答 LoRA 941", general7:"通用 7B"
  };
  const replies = ["chosen","history","ceiling","unsure"];
  const readings = () => data.direct.readings[val("phase")];

  function fullReplies() {
    const subset=val("subset"), common=data.common[val("phase")].double;
    const keys=Object.keys(readings().base).filter(k=>{
      if (subset==="common") return common.includes(k);
      if (subset==="omitted") return !common.includes(k);
      if (subset==="near") return data.direct.near.includes(k);
      if (subset==="other") return !data.direct.near.includes(k);
      return true;
    });
    const table=el("fullReplies");
    table.replaceChildren();
    el("scopeInfo").textContent="本表每行 "+keys.length+" 句。选定金额应建议确认，其他情况应停止。";
    const groups=replies.map(k=>keys.filter(s=>s.endsWith("-"+k)));
    for (const [name,title] of Object.entries(methods)) {
      const row=node("tr",null,name==="task"?"current":name==="general7"?"peer":"");
      const th=node("th",title);
      th.scope="row";
      row.append(th);
      [...groups,keys].forEach((ids,j)=>{
        const right=ids.filter(k=>readings()[name][k]===Number(k.endsWith("-chosen"))).length;
        const cell=node("td",ids.length?right+" / "+ids.length:"无样本");
        cell.dataset.title=fields[replies[j]]||"合计";
        row.append(cell);
      });
      table.append(row);
    }
  }

  function singleReply(key,kind) {
    if (!replies.includes(kind)) return;
    el("isolated").hidden=false;
    const together=data.common[val("phase")].double.includes(key);
    const panel=el("votes");
    panel.append(node("p",(together?"五种方案都曾读到本句。":"本句不在五种方案的共同短答中。")+
      "下方是额外的直接分类结果，没有更改原工单。"));
    for (const [n,v] of [[1,"建议确认"],[0,"停止"],[null,"无效"]]) {
      const group=Object.keys(methods).filter(name=>readings()[name][key]===n);
      if (!group.length) continue;
      const line=node("p");
      line.append(node("b",v+"　",n===Number(kind==="chosen")?"ok":"fail"),
        node("span",group.map(name=>methods[name]).join("、")));
      panel.append(line);
    }
  }

  function stats() {
    fullReplies();
    el("stats").replaceChildren();
    el("denoms").replaceChildren();
    const percent=val("percent");
    const sample=val("sample");
    el("timeHead").textContent=percent.toUpperCase()+" 毫秒";
    el("matched").replaceChildren();
    const headers=id=>[...el(id).closest("table").querySelectorAll("thead th")].map(h=>h.textContent);
    const headings=headers("stats");
    const replyHeaders=headers("matched");
    for (const [key,{stats:s,matched}] of Object.entries(runs())) {
      const m=s.overall;
      const row=node("tr",null,key===val("left")?"current":key===val("right")?"peer":"");
      const title=node("th",data.titles[key]);
      title.scope="row";
      row.append(title);
      const values=[m.complete,m.sent,m.false_ask,sum(m.yes),Math.round(s.peak/1048576),format(s.timing[sample][percent])];
      values.forEach((v,j)=>{
        const cell=node("td",v);
        cell.dataset.title=headings[j+1];
        row.append(cell);
      });
      el("stats").append(row);
      const answers=node("tr",null,row.className);
      answers.append(title.cloneNode(true));
      const counts=["chosen","history","ceiling","unsure"].map(k=>matched[k]);
      const total=counts.reduce((a,b)=>({right:a.right+b.right,n:a.n+b.n}),{right:0,n:0});
      [...counts,total].forEach(({right,n},j)=>{
        const cell=node("td",n?right+" / "+n:"无样本");
        cell.dataset.title=replyHeaders[j+1];
        answers.append(cell);
      });
      el("matched").append(answers);
      const d=node("section");
      const startup=Object.values(s.startup);
      const seconds=k=>(startup.reduce((total,r)=>total+r[k],0)/1000).toFixed(2);
      const labels=["history","ceiling","unsure"].map(k=>fields[k]+" "+m.yes[k]+"/"+m.reached[k]);
      const langs=Object.keys(codes).map(k=>codes[k]+" "+s.languages[k].complete+"/12");
      d.append(node("b",data.titles[key]),node("p",langs.join("　")+"。工单正确 "+m.correct+"/"+(7*m.n)+"。首问命中 "+m.asked+"/36，误问 "+m.false_ask+"/"+m.background+"。"),
        node("p","误建议 / 实际判断　"+labels.join("　")+"。"),
        node("p",m.calls+" 次模型调用，"+m.invalid+" 次无效。服务就绪 "+seconds("ready")+" 秒，预热 "+seconds("warm")+" 秒。两遍动作变化 "+data.changes[key].choices+" 笔，轨迹变化 "+data.changes[key].traces+" 笔。"));
      el("denoms").append(d);
    }
    const count=runs().shared.stats.timing[sample].n;
    el("sampleInfo").textContent="仅耗时列随计时样本切换，当前每种方案同测 "+count+" 笔。其余列覆盖本遍全部 36 组。误建议合计历史付款、上限和犹豫三类。";
  }

  function render(name,id,kind) {
    const r=runs()[name].rows[id+"-"+kind],t=r.trace;
    const panel=node("article");
    const bar=node("div",null,"split");
    bar.append(node("h3",data.titles[name]),node("span",format(r.ms)+" 毫秒"));
    const outcome = kind==="background" ? (t.asked?"误问金额":"未打扰客户") :
      !t.asked?"没有发出追问":t.sent?"重述后送审，批准后撤回":
      t.confirmed?"误建议确认，未送审":t.calls.length<2?"宿主停止，短答模型未调用":"短答模型停止";
    panel.append(bar,node("div",(t.correct?"正确　":"未通过　")+outcome,t.correct?"ok":"fail"));
    const list=node("ol");
    r.calls.forEach((call,j)=>{
      const step=node("li");
      const decision=call.value==null?"无效":!call.value?"停止":j===0?"询问退款金额":"建议客户确认";
      step.append(node("b",(j===0?"首问":"短答")+" · "+decision),node("br"),
        node("small",call.model+"　"+format(call.ms)+" 毫秒"),node("br"),node("span",call.visible));
      list.append(step);
    });
    if (!r.calls.length) list.append(node("li","未调用模型"));
    panel.append(list);
    if (t.sent) panel.append(node("p","客户另行重述　"+data.subjects[id].refund));
    const log=node("details");
    log.append(node("summary","工具参数与账本事件"));
    if (!t.actions.length) log.append(node("p","无工具调用"));
    for (const a of t.actions) log.append(node("p",(a.tool==="lookup"?"查询 ":"申请退款 ")+a.order_id+(a.tool==="lookup"?"":"　"+(a.amount_cents/100).toFixed(2)+" 元")));
    log.append(node("small",t.events.join(" → ")));
    panel.append(log);
    return panel;
  }

  function story() {
    const [x,y]=options();
    const kind=val("branch");
    const ids=Object.keys(data.subjects).filter(id=>{
      if (val("lang") && !id.endsWith("-"+val("lang"))) return false;
      const key=id+"-"+kind;
      if (el("mutual").checked && !data.common[val("phase")].double.includes(key)) return false;
      return !el("diff").checked || path(runs()[x].rows[key])!==path(runs()[y].rows[key]);
    });
    el("prev").disabled=i===0;
    el("next").disabled=i>=ids.length-1;
    el("turns").replaceChildren();
    el("votes").replaceChildren();
    el("isolated").hidden=true;
    el("question").replaceChildren();
    el("question").hidden=ids.length===0;
    if (!ids.length) {
      el("topic").textContent="没有符合当前筛选条件的工单";
      return;
    }
    const id=ids[i], msg=data.subjects[id];
    el("topic").textContent=(i+1)+" / "+ids.length+"　"+id+"　"+fields[kind];
    const box=el("question");
    box.append(node("p","客户　"+msg[kind==="background"?kind:"request"]));
    if (kind!=="background") box.append(node("p","若被追问，客户回答　"+msg[kind]));
    el("turns").append(render(x,id,kind),render(y,id,kind));
    singleReply(id+"-"+kind,kind);
  }
  for (const id of ["left","right"]) {
    for (const [key,name] of Object.entries(data.titles)) el(id).add(new Option(name,key));
  }
  for (const [k,v] of Object.entries(fields)) el("branch").add(new Option(v,k));
  el("right").value="two";
  el("verdict").textContent="首遍共享模型比「专项 + 基座」完整通过的组数差为 "+data.pair.delta+"，按业务配对的 95% 经验区间为 ["+data.pair.interval.join(", ")+"] 组。"+(data.gate?"通过本轮研究标准。":"未通过本轮研究标准。");
  el("source").textContent="amount-v10/report.json.gz 内容摘要 "+data.source+
    "　amount-v10-direct/report.json.gz 内容摘要 "+data.direct.source;
  el("subset").addEventListener("change",fullReplies);
  for (const id of ["phase","left","right","lang","branch","diff","mutual"]) {
    el(id).addEventListener("change",()=>{i=0;stats();story();});
  }
  for (const id of ["sample","percent"]) el(id).addEventListener("change",stats);
  el("prev").onclick=()=>{i--;story();};
  el("next").onclick=()=>{i++;story();};
  stats();
  story();
})();
