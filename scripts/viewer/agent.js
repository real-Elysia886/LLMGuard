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
  no_proposal:["未保留候选","这条消息停在哪一步？","没有生成退款草稿。即使被选入人工复核队列，也不能直接送审或入账。"],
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
  screen_veto:["学生未放行","字词学生分数未达到筛选阈值，跳过 Q8。四分类只提供复核优先级。"],
  teacher_veto:["Q8 未保留候选","Q8 得分低于阈值。客户消息可参与额外人工复核排序，不能直接提交退款。"],
  uncertain_ending:["末句需人工判断","末句未明确延续申请，已走原有人工流程，不占额外复核名额。"],
  non_immediate:["未识别即时申请","宿主在筛选前停下，没有调用 Q8 或发起退款。"],
  rule:["宿主结束分流","按宿主规则停止退款路径。未调用 Q8，也没有发起退款。"],
  explicit_read:["仅查询","该流程只检查退款。查询不会生成退款提案。"],
  unsupported:["未找到可用候选","宿主无法确定唯一退款候选，未进入模型复核。"],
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
  if(s.result?.decision.path==="host" && s.result.decision.reason==="ambiguous")
    return ["候选有歧义","宿主未确定唯一候选，退款流程在筛选前停止。"];
  return s.event==="observe" ? decisions[s.result.decision.reason] : events[s.event];
}
let lang="zh", scene="inflight", selected=2, linked=null;
function chooseSource(row=null,origin=null){
  linked=row?{row,origin,items:data.host.cases[row.key]}:null;
  const keys=linked?linked.items.map(d=>d.case):Object.keys(names).filter(k=>k!=="no_proposal");
  get("case").replaceChildren(...keys.map(k=>new Option("场景 · "+names[k][0],k)));
  get("case").disabled=keys.length===1;
  get("presets").hidden=keys.length===1;
  get("linked").hidden=!linked;get("defaults").hidden=!!linked;
  get("demoNote").hidden=!!linked;get("hostNote").hidden=!linked;
  get("traceInput").hidden=!linked;
  if(linked){
    put("sourceText",row.message);put("sourceMasked",row.masked);
    put("backToRow",origin==="reviews"?"← 返回复核记录":"← 返回路由对照");
    put("hostNote",keys.length===1?"该消息只回放收件与分流。没有退款提案，后续审批场景不适用。":
      "相同请求在 13 个相互独立的内存账本上演练。每个场景从头开始，使用存档分数和模拟审批。这里的推理中撤回由脚本触发，没有实测时间。");
  }
  scene=linked?(keys.length===1?"no_proposal":"resume"):"inflight";
  showCase();
}
function openRecord(row,origin){
  chooseSource(row,origin);view("tickets");
  get("backToRow").focus({preventScroll:true});window.scrollTo(0,0);
}
get("resetScene").onclick=()=>{chooseSource();view("tickets");get(lang).focus();};
get("backToRow").onclick=()=>{
  const {origin}=linked;
  view(origin); get(origin==="reviews"?"reviewFlow":"routeFlow").focus();
};
function showCase(reset=true) {
  const d = linked?linked.items.find(x=>x.case===scene):data.dialogues.find(x => x.case===scene && x.lang===lang);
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
  get("timing").hidden=!!linked || scene!=="inflight";
  if(!linked && scene==="inflight"){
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
    if(dec.student!=null){
      term(basis,"学生分数 / 阈值",metric(dec.student)+" / "+metric(data.cuts.v3.student));
    }
    if(dec.calls){
      term(basis,"Q8 分数 / 阈值",metric(dec.teacher)+" / "+metric(data.cuts.v3.teacher));
    }
    term(basis,"可提交审批",s.result.eligible?"可提交":"不可提交");
  }else{
    term(basis,"已记录事件",s.events+" 条");
    term(basis,"当前订单版本",s.receipts);
  }
  put("journal",JSON.stringify(a,null,2));
  if(reset){get("audit").open=false;get("traceInput").open=false;}
}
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
  get("routeFlow").hidden=!data.host.cases[r.key];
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
get("routeFlow").onclick=()=>openRecord(pool[pos],"routes");
get("language").onchange=redraw;
get("split").onchange=()=>{filter="gain";get("language").value="";redraw();};
get("prevRow").onclick=()=>{pos=(pos+pool.length-1)%pool.length;specimen();};
get("nextRow").onclick=()=>{pos=(pos+1)%pool.length;specimen();};
const intents={direct:"申请",confirm:"确认",withdraw:"撤回",other:"其他"};
const methods={margin:"原分数",full:"仅全文",ending:"加入末句",revised:"补充咨询后"};
const isPositive=r=>["direct","confirm"].includes(r.gold);
const isMissed=r=>isPositive(r)&&r.action!=="require_approval";
let group,subset,index=0;
function showRefresh(after){
  const s=group.inbox;
  put("inboxExplain","实际运行 "+s.admission.n+" 张合成工单，调用 Q8 共 "+s.calls+" 次。含工单检查与意图说明的热运行 P95 为 "+ms(s.admission.p95_ms)+"。下方逐条对照始终保留原始名单。");
  put("inboxLabel",after?"递补进队的两张工单":"原队列首位和末位");
  put("inboxIds",(after?s.promoted:s.canceled).join("　·　"));
  put("inboxStatus",after?"旧条目已失效。宿主拒绝打开，再按原分数补齐 "+group.budget+" 个名额。刷新用时 "+ms(s.refresh_ms)+"，没有再次推理，收据为 "+s.receipts+" 张。":"在另一个 SQLite 连接里，这两张工单都收到了后续消息。请观察刷新后的名单。");
  put("refreshInbox",after?"查看原始位置":"回放撤回和递补");
  get("refreshInbox").onclick=()=>showRefresh(!after);
}
function reviewItems(filter="selected"){
  const cohort=data.review.groups[get("cohort").value];
  if(group!==cohort){group=cohort;showRefresh(false);}
  const {queues,items,budget,missed,stats}=group, revised=queues.revised;
  const replay=data.host.summary[get("cohort").value];
  put("cohortNote","工单回放覆盖本组 "+replay.rows+" 条消息。点“保留提案”可查看 "+replay.proposed+" 笔请求的审批与撤回。其余 "+replay.stopped+" 条止于送审前。");
  const metrics=get("queueMetrics");metrics.replaceChildren();
  for(const [key,label] of Object.entries(methods)){
    const summary=queues[key],box=make("div",label+" · 覆盖漏提");
    box.append(make("b",summary.covered+" / "+budget),make("small","含撤回 "+summary.withdrawals+" 条"));
    metrics.append(box);
  }
  put("queueCaption","v3 漏提 "+missed+" 笔，可供额外复核的正负例共 "+group.pool+" 条。补入 48 条训练样本后，四分类宏 F1 从 "+stats.ending.f1.toFixed(3)+" 变为 "+stats.revised.f1.toFixed(3)+"。上方分母是每种方法的复核名额。");
  const lookup=new Map(items.map(r=>[r.key,r]));
  const picked=revised.ids.map(id=>lookup.get(id));
  const options={
    selected:["排入队列",picked],
    proposed:["保留提案",items.filter(r=>r.action==="require_approval")],
    false:["排入的负例",picked.filter(r=>!isPositive(r))],
    outside:["仍在队外",items.filter(r=>isMissed(r)&&!picked.includes(r))],
    error:["分类错误",items.filter(r=>r.gold!==r.after.intent).sort((a,b)=>b.after.confidence-a.after.confidence)],
    all:["全部",items]
  };
  const bar=get("queueFilters");bar.replaceChildren();
  for(const [id,[name,batch]] of Object.entries(options)){
    const btn=make("button",name+" "+batch.length);
    btn.dataset.queue=id;btn.disabled=!batch.length;pressed(btn,id===filter);
    btn.onclick=()=>{reviewItems(id);bar.querySelector("[aria-pressed=true]").focus();};
    bar.append(btn);
  }
  subset=options[filter][1];index=0;
  const input=get("item");input.replaceChildren();
  subset.forEach((r,i)=>input.add(new Option(r.key+" · "+(r.lang==="zh"?"中文":"英文"),i)));
  showItem();
}
function showItem(){
  const r=subset[index],ev=r.evidence, scores=get("scores");
  const included=group.queues.revised.ids.includes(r.key);
  put("queuePosition",(index+1)+" / "+subset.length);
  get("item").selectedIndex=index;
  put("routeLabel",r.key+" · "+pathNames[r.path]);
  put("itemGold","标注 · "+intents[r.gold]);put("original",r.message);
  const text=get("highlighted");
  if(ev){
    text.replaceChildren(r.masked.slice(0,ev.start),make("mark",ev.quote),r.masked.slice(ev.end));
    put("sensitivity","移除高亮部分后，预测类别的原始分数"+(ev.margin_drop>=0?"下降 ":"上升 ")+Math.abs(ev.margin_drop).toFixed(3)+"。这是删句对照，不能证明客户意愿。");
  }else{
    text.textContent=r.masked;
    put("sensitivity","宿主已停止处理。右侧分数来自单独的分类评测，未用于这条消息的路由。");
  }
  const story=included ? (isPositive(r)?"队列覆盖了这笔漏提。仍需人工判断，未生成新提案。":"这是进入额外队列的负例，占用一次人工复核名额。")
    : r.action==="rank_for_review" ? (isPositive(r)?"这笔漏提没有排进复核名额。":"这条负例没有排进复核名额。")
    : r.action==="require_approval" ? "原路由已保留这笔请求，仍需独立审批。"
    : r.action==="existing_review" ? "原流程已经转交人工，不占用额外复核名额。":"宿主处理的消息不参与额外排序。";
  put("queueStory",story);
  scoreBars(scores,r.after.scores);
  const cls=get("classification");cls.replaceChildren();
  term(cls,"补样前 → 补样后",intents[r.before.intent]+" → "+intents[r.after.intent]);
  term(cls,"分类结果",r.after.intent===r.gold?"符合标注":"误判");
  term(cls,"复核排序分",(r.after.priority*100).toFixed(2)+"%");
  const ranks=get("ranks");ranks.replaceChildren();
  for(const [key,label] of Object.entries(methods)){
    const i=group.queues[key].ids.indexOf(r.key);
    term(ranks,label,i>=0?"第 "+(i+1)+" 位":r.action==="rank_for_review"?"未进队列":"不参与");
  }
}
get("cohort").onchange=()=>reviewItems();
get("item").onchange=e=>{index=e.target.selectedIndex;showItem();};
get("prevItem").onclick=()=>{index=(index+subset.length-1)%subset.length;showItem();};
get("nextItem").onclick=()=>{index=(index+1)%subset.length;showItem();};
function scoreBars(parent,values){
  parent.replaceChildren();
  Object.values(intents).forEach((name,j)=>{
    const pct=values[j]*100;
    const row=make("div","","lane"),track=make("div",""),fill=make("i","");
    fill.style.width=pct+"%";track.append(fill);
    row.append(make("span",name),track,make("b",pct.toFixed(1)+"%"));parent.append(row);
  });
}
const student=makeIntentStudent(data.portable);
const input=get("utterance"), intake=get("intake");
const prompts={"申请":"IQZ001-t-0","确认":"IQZ001-t-1","撤回":"IQZ001-t-2",
               "咨询":"IQZ001-t-3","English":"IQE001-t-2","高分误判":"IQZ016-t-3"};
const sample=id=>data.review.groups.inquiry.items.find(r=>r.key===id).message;
function clearOutput(title,explanation,note){
  put("length",Array.from(input.value).length+" / 360");
  get("playDetails").hidden=true;
  get("playQuote").replaceChildren();put("playChange","");
  get("liveScores").replaceChildren();
  get("playNote").classList.remove("bad");
  put("playTitle",title);put("playExplain",explanation);put("playNote",note);
  for(const b of get("examples").children)pressed(b,input.value===sample(b.dataset.example));
}
function classify(){
  const r=student.run(input.value,intake.value);
  if(r.status==="skip"){
    const done=intake.value==="done";
    clearOutput(done?"保留原收据":"旧授权失效",done?"已入账的工单不会因为追加消息再退款。":"即使补充消息表达同意，也不能沿用旧授权。",
      "模拟宿主在分类前结束处理。没有计算模型分数。");
  }else if(r.status==="invalid"){
    clearOutput("请检查输入","本页只处理 360 字以内的中英文短句，包含一个订单号和一笔金额。","可试“A123 请退我 18 元。”。不要填入额外数字或遮盖符号。");
    get("playNote").classList.add("bad");
  }else{
    const error=input.value===sample(prompts["高分误判"]);
    clearOutput(intents[r.intent]+" · "+(100*Math.max(...r.scores)).toFixed(1)+"%",
      "分数只描述模型对意图的判断，不能作为执行授权。",
      error?"这条消息只问计算方法。学生高分误判成了申请，原路由没有提出退款。":"本次只做意图分类。试着改写末句，或把工单状态切换为“收到追加消息”。");
    get("playNote").classList.toggle("bad",error);
    scoreBars(get("liveScores"),r.scores);
    get("playDetails").hidden=false;
    const ev=r.evidence;
    get("playQuote").replaceChildren(r.text.slice(0,ev.start),make("mark",ev.quote),r.text.slice(ev.end));
    put("playChange","移除高亮部分后，预测类别的原始分数"+(ev.drop>=0?"下降 ":"上升 ")+Math.abs(ev.drop).toFixed(3)+"。删句对照只反映分数变化。");
  }
}
function setMessage(message){input.value=message;intake.value="new";classify();}
for(const [label,id] of Object.entries(prompts)){
  const btn=make("button",label);btn.dataset.example=id;
  btn.onclick=()=>setMessage(sample(id));get("examples").append(btn);
}
get("evaluate").onclick=classify;
intake.onchange=classify;
input.oninput=()=>clearOutput("等待重新分类","输入已变更。请运行本地分类，查看新的结果。","只用虚构消息。修改时自动清除旧分数。");
get("trySelected").onclick=()=>{setMessage(subset[index].message);view("try");input.focus();};
get("reviewFlow").onclick=()=>openRecord(subset[index],"reviews");
const views={tickets:"dialogues",routes:"comparison",reviews:"queue",try:"play"};
function view(active){
  if(linked && active!=="tickets")chooseSource();
  for(const [btn,area] of Object.entries(views)){
    get(area).hidden=active!==btn;pressed(get(btn),active===btn);
  }
  const hash=linked?data.host.digest:active==="reviews"?data.review.digest:active==="try"?data.portable.digest:data.digest;
  put("footerText",active==="try"?"int8 · 浏览器内推理 · 合成数据":"Qwen3-Embedding-0.6B · Q8_0 · 合成数据");
  put("digest",hash.slice(0,16));get("digest").title=hash;
}
for(const btn of Object.keys(views))get(btn).onclick=()=>view(btn);
chooseSource();redraw();reviewItems();setMessage(sample(prompts["撤回"]));view("tickets");
