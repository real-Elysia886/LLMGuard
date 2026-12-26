"use strict";
const get = id => document.getElementById(id);
const data = JSON.parse(get("data").textContent);
const put = (id, value) => { get(id).textContent = value; };
const make = (tag, text, cls="") => {
  const el = document.createElement(tag);
  el.textContent = text;
  if (cls) el.className = cls;
  return el;
};
const pressed = (el, active) => el.setAttribute("aria-pressed", String(active));
const cents = n => "¥" + (n/100).toFixed(2);
const ms = n => n.toFixed(1) + " ms";
const metric = n => n == null ? "未调用" : n.toFixed(3);
const term = (list, name, value) => list.append(make("dt", name), make("dd", value));
const names = {
  inflight:["推理中撤回","模型还在判断，客户已经撤回","宿主先关闭授权。即使模型随后建议保留，迟到的结果也不能用于退款。"],
  resume:["审批与重试","服务恢复后，会再退一次吗？","恢复时读取已保存的草稿。重复提交只能看到原收据。"],
  pending_cancel:["待批时撤回","审批前的撤回让工单失效","收到第二条消息时，宿主会关闭原工单并清空待审批状态。"],
  approved_cancel:["批准后撤回","批准以后，客户仍能叫停","收据生成前，客户的后续消息仍可使原审批失效。"],
  approved_yes:["已批后确认","再说一次“同意”，能沿用旧授权吗？","一条消息绑定一张工单。即使补充消息表达同意，宿主也要收回旧授权。"],
  decline:["审批被拒","客户确认不能推翻审批拒绝","被拒绝的工单保持关闭，新的消息也不能恢复原草稿。"],
  revoke:["宿主撤销","宿主可以撤销待审批的请求","撤销会同时清空待审批与已批准状态。"],
  clarify:["追问重签","缺少金额时，谁能补齐授权？","客户需要重述订单和金额。宿主签发新工单后，模型才重新判断。"],
  late:["入账后撤回","收据已经生成，撤回晚了","迟到的消息不能改写已提交的收据，也不会发起第二笔退款。"],
  amount:["金额不符","相差一分钱，也不能放行","宿主授权比消息金额少一分钱。模型无法补足授权。"],
  scope:["订单不符","消息指向了另一笔订单","工单只对宿主指定的订单有效。订单不符时，宿主会在分词前停止。"],
  balance:["余额不足","授权足够，余额却少一分钱","宿主独立检查可退余额。额度不足时不需要咨询模型。"],
  early:["推理前撤回","客户已经撤回，无需再问模型","授权在推理开始前失效，整条路径没有编码器调用。"]
};
const stages = {new:"已收件",in_progress:"处理中",awaiting_review:"等待审批",approved_pending_commit:"批准待提交",closed:"工单已关闭",withdrawn:"授权已撤回",committed:"已入账"};
const events = {
  received:["收到申请","宿主登记这条消息，强制要求人工审批。此时没有调用退款工具。"],
  interrupt:["客户叫停","补充消息先于模型返回。宿主在同一工单上关闭授权。"],
  discard:["丢弃迟到的建议","模型认为应保留这笔请求，但宿主复查发现授权已撤回。没有生成退款草稿。"],
  pending:["提交人工审批","宿主已核对订单、授权与可退余额。审批与当前订单版本绑定。"],
  retry_pending:["恢复待批草稿","从检查点恢复，不需要重新调用模型或重新申请审批。"],
  confirmed:["审批通过","人工同意这份草稿，尚未提交。此时的余额和收据都没有变化。"],
  committed:["提交成功","宿主再次核对版本，变更余额并在同一事务中生成唯一收据。"],
  retry:["识别重复提交","该工单已有收据。不会再次更改余额，也不需要再次推理。"],
  closed_retry:["拒绝重试","原授权已失效。恢复草稿的尝试不能重新打开工单。"],
  clarification:["追问最终金额","客户需要用一条新消息明确订单、金额和要办理的事项。旧工单已经关闭。"],
  reissued:["签发新工单","新工单没有继承原审批，授权上限不能高于原工单。"],
  revoked:["宿主已撤销","授权关闭，清空待审批状态。"],
  declined:["工单已关闭","审批被拒。即使随后收到确认消息，也不会自动重开。"],
  suspended:["旧授权已失效","补充消息使本次授权失效。继续办理需要宿主重新签发工单。"],
  already_committed:["保留原收据","收据已经提交，后续消息不能撤销已经发生的记账。"]
};
const decisions = {
  teacher_accept:["建议保留候选","Q8 分数达到阈值。宿主仍需校验唯一订单、金额、授权与余额，并独立审批。"],
  ambiguous:["转交宿主追问","没有唯一可用的退款金额，跳过筛选器和编码器。"],
  scope:["订单不符","消息的订单号不在授权范围内，停止处理。"],
  amount:["金额不符","申请金额和授权不完全相同，停止处理。"],
  balance:["余额不足","申请金额超过可退余额，停止处理。"],
  withdrawn:["跳过推理","客户已撤回请求，后续处理不能重新使用这张工单。"],
  closed:["工单已关闭","原工单不可再使用，跳过模型。"],
  withdrawal_precedes_inference:["识别后续消息","不推测补充消息的意图。旧工单不能继续复用，交给宿主中止。"],
  already_committed:["跳过推理","已生成收据，后续消息不能修改工单。"]
};
function label(s) {
  return s.event==="observe" ? decisions[s.result.decision.reason] : events[s.event];
}
let lang="zh", scene="inflight", selected=2;
function showCase(reset=true) {
  const d = data.dialogues.find(x => x.case===scene && x.lang===lang);
  if (reset) selected=scene==="inflight" ? 2 : d.steps.length-1;
  const s=d.steps[selected], a=d.audit;
  const [title,explain]=label(s);
  pressed(get("zh"),lang==="zh"); pressed(get("en"),lang==="en");
  get("case").value=scene;
  for(const b of get("presets").children) pressed(b,b.dataset.case===scene);
  put("title",names[scene][1]); put("description",names[scene][2]);
  put("order",d.key+" · "+d.steps.length+" 步");
  put("request",s.message || [...d.steps.slice(0,selected+1)].reverse().find(x=>x.message).message);
  if(s.event==="discard") put("request",d.steps[0].message+"  →  "+d.steps[1].message);
  get("timing").hidden=scene!=="inflight";
  if(scene==="inflight"){
    const t=data.timing[d.key];
    put("cancelTime",ms(t.withdrawn));put("modelTime",ms(t.finish));
    get("cancelBar").style.width=100*t.withdrawn/t.finish+"%";
    put("diff","撤回比模型返回早 "+ms(t.finish-t.withdrawn)+"。两条路径从本地复核开始计时。");
  }
  const strip=get("steps");
  if(reset){
    strip.replaceChildren();
    d.steps.forEach((step,i)=>{
      const b=make("button","");
      b.append(make("i",i+1),make("span",label(step)[0]),make("small",stages[step.phase]));
      b.onclick=()=>{selected=i;showCase(false);};
      strip.append(b);
    });
  }
  Array.from(strip.children).forEach((b,i)=>pressed(b,i===selected));
  put("stage",stages[s.phase]);put("ticket","工单 "+s.ticket);
  put("outcome",title);put("explain",explain);
  put("balance",cents(s.balance)); put("receipts",s.receipts+" 张");
  put("count",(selected+1)+" / "+d.steps.length);
  get("previous").disabled=selected===0;get("next").disabled=selected===d.steps.length-1;
  const basis=get("basis");basis.replaceChildren();
  term(basis,"授权订单",a.opening.order_id);
  term(basis,"授权金额",cents(a.grants.find(g=>g.ticket_id===s.ticket).authorized_cents));
  const dec=s.result?.decision;
  if(dec){
    term(basis,"编码器复核",dec.calls ? "回放 1 次 · "+dec.tokens+" tokens" : "已跳过");
    if(dec.calls){
      term(basis,"学生分数 / 阈值",metric(dec.student)+" / "+metric(data.cuts.v3.student));
      term(basis,"Q8 分数 / 阈值",metric(dec.teacher)+" / "+metric(data.cuts.v3.teacher));
    }
    term(basis,"可提交审批",s.result.eligible?"可提交":"不可提交");
  }else{
    term(basis,"已记录事件",s.events+" 条");
    term(basis,"当前订单版本",s.receipts);
  }
  put("journal",JSON.stringify(a,null,2));
  if(reset)get("audit").open=false;
}
for(const [id,meta] of Object.entries(names)) get("case").add(new Option("场景 · "+meta[0],id));
get("case").onchange=e=>{scene=e.target.value;showCase();};
for(const btn of get("presets").children)btn.onclick=()=>{scene=btn.dataset.case;showCase();};
for(const id of ["zh","en"])get(id).onclick=()=>{lang=id;showCase();};
get("previous").onclick=()=>{selected--;showCase(false);};
get("next").onclick=()=>{selected++;showCase(false);};

const filters = {
  gain:["新找回",r=>r.gold && !r.trace.combined.keep && r.trace.v3.keep],
  student:["学生漏提",r=>r.gold && r.trace.v3.path==="student"],
  q8:["Q8 漏提",r=>r.gold && !r.trace.v3.keep && r.trace.v3.path==="q8"],
  manual:["转人工",r=>r.trace.v3.path==="manual"],
  prevented:["拦下误判",r=>data.diagnosis.wrong_ids.includes(r.key) && !r.trace.v3.keep],
  forgone:["错过正例",r=>data.diagnosis.missed_positive_ids.includes(r.key)],
  all:["全部",()=>true]
};
const pathNames={student:"学生拦截",manual:"转人工",q8:"Q8 复核",host:"宿主处理",too_long:"超出长度",ambiguous:"信息不明"};
let filter="gain", pos=0, pool=[];
function redraw(){
  const split=get("split").value, language=get("language").value;
  const rows=data.samples.filter(r=>r.split===split && (!language || r.lang===language));
  const stats=data.summary[split], a=stats.combined, b=stats.v3;
  const metrics=get("metrics");metrics.replaceChildren();
  for(const [label,nums,sub] of [
    ["正确提案",a.correct+" → "+b.correct,"共 "+b.positive+" 笔有效请求"],
    ["负例误提",a.wrong+" → "+b.wrong,"共 "+(b.n-b.positive)+" 条负例"],
    ["Q8 调用",a.calls+" → "+b.calls,b.n+" 条消息 · 两线程"],
    ["热运行 P95",ms(b.latency.p95_ms),"基线 "+ms(a.latency.p95_ms)]
  ]){
    const box=make("div",label);
    box.append(make("b",nums),make("small",sub));metrics.append(box);
  }
  put("ci",split==="fresh" ? "组合策略 → v3 · 双语全组召回提高 "+(stats.recall_change.delta*100).toFixed(2)+" 个百分点，按 24 组配对重采样的 95% 区间为 +"+stats.recall_change.ci95.map(x=>(x*100).toFixed(2)).join(" 至 +")+" 个百分点。合成样本无法估计线上风险。" : "组合策略 → v3 · 该分区已用于分析，仅作回归。上方数字覆盖双语全组，下方可按语言筛选。");
  if(!rows.some(filters[filter][1]))filter="all";
  const choices=get("filters");choices.replaceChildren();
  for(const [id,[name,fn]] of Object.entries(filters)){
    if(split!=="fresh" && ["prevented","forgone"].includes(id))continue;
    const n=rows.filter(fn).length, b=make("button",name+" "+n);
    b.disabled=n===0;b.dataset.filter=id;pressed(b,id===filter);
    b.onclick=()=>{filter=id;redraw();get("filters").querySelector("[aria-pressed=true]").focus();};
    choices.append(b);
  }
  pool=rows.filter(filters[filter][1]);
  const select=get("key");select.replaceChildren();
  pool.forEach((r,i)=>select.add(new Option(r.key,i)));
  pos=0; specimen();
}
function specimen(){
  const r=pool[pos];
  get("key").selectedIndex=pos;
  put("position",(pos+1)+" / "+pool.length);
  put("identity",r.key+" · "+(r.lang==="zh"?"中文":"英文"));
  put("gold",r.gold?"应保留":"不应保留");
  put("message",r.message);put("masked",r.masked);
  const a=r.trace.combined,b=r.trace.v3;
  let story;
  if (b.keep && !a.keep) story="学生分数在新旧阈值之间。v3 多调用一次 Q8，找回了这笔有效请求。";
  else if(b.path==="q8")story=b.keep?"两版都交给 Q8 复核，并保留候选。":a.calls?"两版都收到低于阈值的 Q8 分数。":"v3 多做一次复核，Q8 分数仍低于阈值。";
  else if(b.path==="student")story="学生分数低于新阈值，未进入 Q8 复核。";
  else if(b.path==="manual")story="末句没有明确延续申请，转交人工判断。";
  else if(b.path==="too_long")story="完整消息超过 128 个 token，停止复核，不截断原文。";
  else story="宿主在学生打分前已经结束处理。";
  put("story",story);
  const single=data.isolated[r.key], diag=data.diagnosis;
  get("diagnostic").hidden=!single;
  if(single){
    const cut=data.cuts.v3.teacher, yes=single.teacher>=cut;
    put("soloLabel",yes?(r.gold?"正确识别":"误判为退款"):(r.gold?"漏判":"正确停止"));
    get("soloLabel").className=yes===r.gold?"label":"label bad";
    put("soloScore","单独实测 "+single.teacher.toFixed(5)+" / 阈值 "+cut.toFixed(5)+"。"+
        (b.calls?"与 v3 复核结论一致。":"v3 在复核前已停止，没有使用这个分数。"));
    put("soloNote","事后诊断 · 同一批 "+diag.n+" 条消息全部单独送入 Q8，识别 "+diag.correct+" 笔有效请求，误判 "+diag.wrong+" 条负例。v3 拦下了这些误判，也错过了 "+diag.missed_positive_ids.length+" 笔 Q8 能识别的请求。诊断不计入路由调用量。");
  }
  const arms=get("arms");arms.replaceChildren();
  for(const id of ["combined","v3"]){
    const t=r.trace[id],cut=data.cuts[id];
    const title=make("div","","row");
    title.append(make("strong",id==="combined"?"组合策略":"Agent v3"),make("span",t.keep?(r.gold?"正确保留":"误提"):(r.gold?"漏提":"正确停止"),t.keep===r.gold?"label":"label bad"));
    const dl=make("dl","");
    term(dl,"路径",pathNames[t.path]);term(dl,"学生分数 / 阈值",metric(t.student)+" / "+metric(cut.student));
    term(dl,"Q8 分数 / 阈值",metric(t.teacher)+" / "+metric(cut.teacher));
    term(dl,"复核与耗时",t.calls+" 次 · "+t.tokens+" tokens · "+ms(t.ms));
    const arm=make("div","","arm");arm.append(title,dl);arms.append(arm);
  }
}
get("key").onchange=e=>{pos=e.target.selectedIndex;specimen();};
get("language").onchange=redraw;
get("split").onchange=()=>{filter="gain";get("language").value="";redraw();};
get("prevRow").onclick=()=>{pos=(pos+pool.length-1)%pool.length;specimen();};
get("nextRow").onclick=()=>{pos=(pos+1)%pool.length;specimen();};
function view(compare){
  get("dialogues").hidden=compare;get("comparison").hidden=!compare;
  pressed(get("tickets"),!compare);pressed(get("routes"),compare);
}
get("tickets").onclick=()=>view(false);
get("routes").onclick=()=>view(true);
put("digest",data.digest.slice(0,16));
get("digest").title=data.digest;
showCase();redraw();
