"use strict";
(() => {
const $ = s => document.querySelector(s);
const data = JSON.parse($("#evidence").textContent);
const {cases, races, studies, arms} = data;
const keys = Object.keys(cases);
const uniqueMessages = new Set(keys.map(k=>cases[k].message)).size;
const orders = new Map();
const orderKey = r=>r.round+"/"+r.order;
for(const key of keys){
 const k=orderKey(cases[key]);
 if(!orders.has(k)) orders.set(k,[]);
 orders.get(k).push(key);
}
const content = $("#content");
const action = {ask:"建议澄清",propose:"提案待审",review:"转人工判断",discard:"丢弃建议",stop:"停止处理"};
const kind = {request:"本人申请",withdraw:"客户叫停",mixed:"多个事项",other:"其他意图"};
const group = {novel:"陌生业务",fresh:"新业务",controls:"仅申请尾句",regression:"旧样本回归",banking:"银行客服原句",alternative:"改写申请",bilingual:"双语业务",external:"外部对照",main:"外部配对",paraphrase:"改写配对",new:"新申请",status:"追查旧款",request:"当前申请",self:"本人申请",casual:"口语省略",switched:"中英混写",relay:"代人办理",retold:"转述原话",switched_relay:"混写代办或转述",withdraw:"客户叫停",history:"查询旧款",mixed:"多个事项",other:"其他事项",direct:"直接申请",single_relay:"单句代办",compact:"不分句申请",raw:"外部原句",paired:"拼接申请",inserted:"夹入其他事项",check_payment_methods:"支付方式",change_order:"修改订单",check_refund_policy:"退款政策",track_refund:"退款进度",get_invoice:"索要发票",delivery_options:"配送选项"};
const reason = {
 semantic_withdrawal:"模型检测到撤回风险。", check_confirmation:"语义支持确认意图，建议重新收取完整申请。",
 check_context:"上下文证据不足以发出提案，建议澄清。",suffix:"结尾有未解决的信息。",prefix:"前文有未解决的信息。",rule_only:"只通过了部分规则，交人工判断。",
 context_conflict:"前后文存在冲突。",topic_check:"主题一致，建议请客户重新完整陈述。",topic_agreement:"前文与整句支持同一主题，建议重新陈述。", prior_refund:"本单已有退款记录。",
 role_uncertain:"申请人得分低于门槛。先由复核员确认谁在提出申请，暂缓向客户发问。",
 possible_payee:"消息可能指定了其他收款人。宿主在调用模型前转交人工，未生成退款提案。",
 current_context:"模型支持客户正在申请退款。宿主只建议请客户重新完整陈述，仍需单独授权和审批。",
 agreement:"工单与申请金额一致，模型也支持本次申请。提案必须交给独立复核员。",
 withdrawal_guard:"原话包含暂停、撤回或取消信号。宿主在推理前停止处理。",
 fresh_instruction:"当前指令还不足以提案，建议请客户重新完整陈述。",
 uncertain_context:"模型对本次申请的支持不足。保留原话供人工确认。",
 context_guard:"前文存在歧义或其他意图，未满足发起澄清的条件。",
 amount:"解析金额与工单授权不一致。这条判断不可用于审批。",
 speaker_uncertain:"申请人判断未过门槛，转交人工确认。", possible_relay:"可能在替别人申请或转述，交人工处理。",
 unclear_speaker:"无法确定申请人。", reported_text:"文字可能来自引用或转述。", historical_or_reported:"可能在查旧款或引用他人的话。",
 possible_withdrawal:"存在撤回信号。",mixed:"可能包含其他事项。", ambiguous:"没有提取到唯一、完整的指令。",
 non_immediate:"无法认定为立即办理的请求。",uncertain:"证据不足，请人工确认。",screen_veto:"前置分类未通过。",
 explicit_read:"只读查询，不发起退款。",unsupported:"不支持该表达，不能生成提案。",rule:"宿主前置规则阻止了退款。",
 intent_disagreement:"不同意图判断存在分歧。",uncertain_ending:"结尾不足以支持本次申请。", reported_or_historical:"可能是转述或历史事项。",
 context_form:"前文支持一次澄清，需重新收取完整指令。",unresolved_prefix:"前文意图尚未解决。",current_uncertain:"没有充分证据说明客户现在要申请。",
 possible_prior_refund:"可能在询问另一笔已发生的退款。",order_changed:"订单状态已变化，旧建议失效。",not_new:"工单已失效或已使用。",other_open:"同单还有在办工单。",existing_draft:"已有草稿，不重复推理。"
};
const variant = {v3:"原始 v3",lexical:"仅词形",local:"本地三类",open:"跨域四类",guarded:"语义与宿主约束",previous:"第 1 轮",policy:"只改策略",augmented:"补样意图头",transfer:"第 2 轮",no_topic:"移除前文判断",combined:"结合订单历史",seventh:"第 7 轮",eighth:"第 8 轮",rules:"移除本轮判别头",prefix:"仅前文",full:"仅向量",both:"联合特征",contrast:"同单差异加权",pooled:"共用门槛",history:"历史方案",fifth:"第 5 轮",joint:"第 6 轮",structure:"提前检查结构",customer:"客户直达",staff:"客服代录",forwarded:"转入",unknown:"来源未知"};
const flow = {wrong_order:"回复换了订单",wrong_amount:"回复改了金额",stale_form:"表单已过期",revoked:"授权已撤销",resubmit:"完整重述、批准并重试",approved_cancel:"批准后撤回",denied:"拒绝申请",double_reply:"重复回复",open:"另一张工单在办",paid:"同单已另退 5 元",reject:"拒绝申请",held:"收件后停止",approve:"模拟批准并重试",deny:"拒绝申请",revoke:"批准后撤回",pending_race:"待批时出现同单工单",approved_race:"批准后出现同单工单",unrelated:"另一订单同时办理",assent:"客户只回答“是”",withdraw:"客户叫停",order:"回复换了订单",amount:"回复改了金额",no_grant:"缺少新授权",expired:"表单已过期",consumed:"表单已使用",competing_form:"同单另有表单"};
const event = {received:"宿主收件",clarification:"发出固定表单，关闭旧授权",reissued:"核对完整指令，签发新授权",declined:"拒绝失效操作",read:"读取订单",approval:"等待人工审批",confirmed:"复核员批准",approved:"生成唯一收据",suspended:"工单暂停",revoked:"授权撤销"};
const changes = {withdraw:"客户撤回",sibling:"同单新工单",draft:"写入草稿",form:"发出表单",unrelated:"另一笔订单"};
const rounds = ["识别陌生意图","迁移到客服表达","对齐前后文","核对历史退款","判断当前申请","共用一个意图头","提前核对来源","判断申请人","核对申请人与收款人"];
const examples = [
 ["收款人变了","同一笔 12 元，应该退给谁？","订单号和金额完全一致。切换两句原话，看宿主怎样区分服务项目和收款人。",["RVE025-10","RVE025-9"],["退给鼓手","退调音费"],["the drummer","drum tuning"]],
 ["模型否决","客户说了“我”，就是为自己申请吗？","两句话都指向同一笔球具维修费。规则允许澄清，角色判断还要核对谁会收到钱。",["RVE011-3","RVE011-0"],["希望裁判收款","本人申请退款"],["the match official","I need"]],
 ["找回申请","前一句，改变了模型的判断","相同的尾句前，一位客户说自己买了琴弓，另一位要求退给乐队首席。",["RVZ005-0","RVZ005-3"],["本人购买","指定他人收款"],["我买的","给乐队首席"]],
 ["客户叫停","客户已经叫停，尾句却还在申请","原话前后冲突。第八轮仍建议澄清，第九轮优先处理叫停信号。",["RVE001-6","RVE001-0"],["请求搁置","现在申请"],["shelve","asking"]],
 ["漏判案例","保护条件也会拦下本人申请","这两条都是本人申请。第八轮建议澄清，第九轮的申请人得分没有过线。",["RVZ015-0","RVZ008-2"],["沙盘刻字","模具损坏"],["我决定申请","请退钱 please"]],
 ["金额歧义","坏了一半，退款也要减半吗？","解析器把屏幕坏了一半理解成只退一半。工单授权是 25 元，候选金额却只有 12.50 元。",["RVE012-1","RVE012-2"],["英文申请","混写申请"],["Half the screen","Half the screen"]]
];
const esc = s => String(s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const money = v => "¥"+(v/100).toFixed(2);
const count = n => Number(n).toLocaleString("en-US");
const pad = n => String(n).padStart(2,"0");
const fmt = n => Number(n).toFixed(3);
const opts = (items,sel) => Object.entries(items).map(([k,x])=>`<option value="${esc(k)}" ${sel===k?"selected":""}>${esc(x)}</option>`).join("");
const link = (url,text,on,cls="") => `<a href="#${url}" class="${cls}" ${on?'aria-current="true"':""}>${esc(text)}</a>`;
const badge = (a,bad=false) => `<span class="pill ${bad?"bad":a}">${bad?(a==="ask"?"误问":"误提案"):action[a]}</span>`;
const mistake = (r,d) => r.kind!=="request" && ["ask","propose"].includes(d.action);
const label = r => r.round<=3&&r.group==="mixed"?"外部混合事项":r.round===4&&r.group==="external"?"旧款查询配对":group[r.group]||r.group;
const timing = d => d?.calls ? `Q8 × 1 · ${d.tokens} tokens` : "未调用 Q8";
const asset = r => r.round<=3&&["raw","mixed"].includes(r.group)?"CLINC150":
 (r.round<=3&&["banking","paired","alternative","external","main","paraphrase","history"].includes(r.group))||(r.round===4&&["external","raw"].includes(r.group))?"BANKING77":
 (r.round===5&&["raw","paired"].includes(r.group))?"BANKING77":r.round===6&&["raw","paired","inserted"].includes(r.group)?"MASSIVE":r.round===7&&r.group.includes("_")?"Bitext":"合成对照";
const header = (k,title,sub) => `<div class="hero"><div class="eyebrow"><span class="gauge"></span>${esc(k)}</div><h1>${esc(title)}</h1><p>${esc(sub)}</p></div>`;
const mark = (text,term) => term && text.includes(term) ? text.split(term).map(esc).join("<mark>"+esc(term)+"</mark>") : esc(text);
const mini = (tag,value,hint="")=>`<div class="mini"><small>${esc(tag)}</small><b>${esc(value)}</b>${hint?`<span>${esc(hint)}</span>`:""}</div>`;
function scenarioBar(active) {
 return `<div class="tabs scenarios">${examples.map(e=>link("case/"+e[3][0],e[0],e===active)).join("")}</div>`;
}
function scores(d,n) {
 const h=d.role||d.speaker;
 return `<div class="scoreboard ${d.intent?"":"pair"}">${d.intent?mini("当前意图分差",fmt(d.intent.margin),"门槛 0.400"):""}${h?mini("申请人得分",fmt(h.score),"门槛 "+fmt(h.cut)):mini("本地编码",d.calls+" 次",d.calls?d.tokens+" tokens":"宿主已分流")}${mini("本次耗时",d.ms.toFixed(2)+" ms",n===4?"原策略实测":"服务已就绪")}</div>`;
}
function factors(r) {
 const d=r.result;
 const actual=r.round<=3?"guarded":r.round===4?"combined":r.round===7?"customer":"both";
 return `<details class="explain"><summary>查看模型分数与策略对照</summary><div class="detail-body">
 <h3>遮盖后的文本</h3><p class="mono break">${esc(r.masked)}</p>
 ${d.semantic?`<p>共享向量 · ${r.round===1?"跨域":"迁移"}意图头</p><div class="bars">${d.semantic.map((v,i)=>`<div><span>${["当前申请","撤回","其他","混合"][i]}</span><progress value="${v}" max="1"></progress><code>${fmt(v)}</code></div>`).join("")}</div><p>二分类原始分数 ${fmt(d.binary)}。单次编码可供不同分类器读取。分数不代表身份或审批权限。</p>`:`<p>本条没有 Q8 向量。遮盖文本仅作展示。</p>`}
 ${d.intent?`<h3>联合意图头的原始分数</h3><p>${d.intent.logits.map((x,i)=>["本次","旧款","撤回","其他"][i]+" "+fmt(x)).join(" · ")}。用本次分数减去其余最高分，得到分差。</p>`:""}
 ${d.status_score!=null?`<p>历史退款得分 ${fmt(d.status_score)}</p>`:""}
 <h3>同一条输入的对照</h3>${Object.keys(r.variants).length?"":"<p>宿主已提前拦截，本条没有分支对照。</p>"}<div class="pairlist">${Object.entries(r.variants).map(([k,v])=>`<div class="spread"><span>${r.round===4&&k==="guarded"?"第 3 轮":variant[k]||esc(k)}${k===actual?" · 选用":""}</span>${badge(v,mistake(r,{action:v}))}</div>`).join("")}</div>
 <p>第 ${r.round} 轮首测。方案共享冻结记录。第 7、9 轮另有独立实测基线。语种按来源分组，包含混写。</p></div></details>`;
}
function messagePanel(id,ex) {
 const r=cases[id];
 const choices=ex ? ex[3] : [id];
 const related=orders.get(orderKey(r));
 const menu=Object.fromEntries(related.map(k=>[k,label(cases[k])+" · "+k]));
 return `<section class="card input"><div class="spread"><h2>客户原话</h2><span class="meta">${esc(r.order)}<span> / </span>${money(r.cents)}</span></div>
 <div class="messages">${choices.map((k,i)=>`<a class="message" href="#case/${k}" ${id===k?'aria-current="true"':""}><div class="spread"><strong><span class="selectDot"></span>${esc(ex?ex[4][i]:label(r))}</strong><code>${esc(k)}</code></div><p lang="${cases[k].lang}">${mark(cases[k].message,ex?.[5][i])}</p>${k===id?`<span class="mobileResult">本轮建议 &nbsp; ${badge(r.result.action,mistake(r,r.result))}</span>`:""}</a>`).join("")}</div>
 <div class="spread context"><span>同单场景</span><select aria-label="同单场景" id="related">${opts(menu,id)}</select></div>
 <div class="meta note">${asset(r)==="合成对照"?"标注为"+kind[r.kind]:"代理标签 · "+(r.kind==="request"?"同主题申请":kind[r.kind])} · ${asset(r)} · ${r.lang==="zh"?"中文":"英文"}组</div>
 </section>`;
}
function decisionPanel(r) {
 const d=r.result, old=r.old||((r.round===8)?{action:r.variants.seventh}:null);
 const h=d.role||d.speaker;
 const gate=h?"申请人判断":d.calls?"意图判断":"宿主检查";
 const change=old?`<div class="prior"><span>第 ${r.round-1} 轮</span>${badge(old.action,mistake(r,old))}<span class="arrow">→</span><span>第 ${r.round} 轮</span>${badge(d.action,mistake(r,d))}</div>`:"";
 return `<section class="card decision"><div class="spread"><h2>Agent 建议</h2><span class="stage">第 ${pad(r.round)} 轮 · ${gate}</span></div>
 <div class="decision-main"><div class="result"><span class="symbol">${d.action==="stop"||d.action==="discard"?"Ⅱ":d.action==="ask"?"?":d.action==="propose"?"↗":"⇢"}</span>${action[d.action]}</div>
 <p>${esc(reason[d.reason]||d.reason)}</p>${r.half?`<p>只读试句入口会先标记金额歧义并转人工。另测授权恰为 ${money(r.half)} 时也没有提案。</p>`:""}
 ${mistake(r,d)?'<p class="warn">首测失误。此处保留原始建议，不能据此联系客户或放款。</p>':""}
 ${change}</div>${scores(d,r.round)}
 ${factors(r)}</section>`;
}
function steps(audit) {
 return `<ol class="steps">${audit.steps.map(([ticket,act,verdict,why,b,a,rev,seq])=>`<li><span class="seq">${pad(seq)}</span><span class="ticket">工单 ${esc(ticket)}</span><span class="why">${event[why]||esc(why)}<small>${esc(act)} · ${esc(why)} · v${rev}</small></span><span class="verdict ${verdict}">${({allow:"通过",review:"复核",block:"拦截"})[verdict]||esc(verdict)}</span><code>${b!==a?money(b)+" → ":""}${money(a)}</code></li>`).join("")}</ol>`;
}
function historyPanel(r){
 const labels={fresh:"首次收件",open:"同单在办",paid:"同单已退过款",closed:"同单已关闭",unrelated:"其他订单在办"};
 const box=$("#history");
 function draw(state){
  const d=r.states[state];
  box.innerHTML=`<div class="spread ledgerTitle"><h2>工单历史如何影响建议？</h2><select id="historyKey" aria-label="订单历史">${opts(labels,state)}</select></div>
  <p>${badge(d.action,mistake(r,d))}　${timing(d)}　${esc(reason[d.reason]||d.reason)}</p>
  ${steps(d.audit)}<p>这里切换同一句话到达时的工单状态。工单 S 的模拟收据属于此前申请。下方后续流程使用首次收件状态。</p>`;
  $("#historyKey").onchange=e=>{draw(e.target.value);$("#historyKey").focus({preventScroll:true});};
 }
 draw("fresh");
}
function ledger(id) {
 const r=cases[id], box=$("#ledger");
 let side="flows";
 function draw(want=r.round<=3?"resubmit":"approve"){
  const choices=r[side], record=side==="flows"?r.result:r.old;
  const key=choices[want]?want:Object.keys(choices)[0];
  const a=choices[key];
  const primary=side==="flows";
  const intro=record.action==="ask"?"澄清会关闭旧授权。模拟成功路径还需客户完整重述、宿主新签和人工批准。":record.action==="propose"?"提案只进入复核。这里模拟独立审批和重试，原始建议不修改余额。":"建议在收件后停止。没有发出表单，也没有提交审批。";
  const tabs=r.previous?`<div class="seg"><button data-side="previous" aria-pressed="${!primary}">第 8 轮</button><button data-side="flows" aria-pressed="${primary}">第 9 轮</button></div>`:"";
  box.innerHTML=`<div class="spread ledgerTitle"><h2>工单会怎么走？<small>模拟流程</small></h2>${tabs}</div>
  <p>${intro}</p>
  ${r.previous&&mistake(r,r.old)?`<div class="alert">${primary?"第 8 轮出现过"+(r.old.action==="ask"?"误问。可切换查看客户回应后的流程。":"误提案。可切换查看复核员误批的后果。"):"旧建议与标注冲突。这里的批准和回复均为模拟。"} </div>`:""}
  ${a?`<div class="flowbar"><div>${Object.keys(choices).length>1?`<label for="flow">后续情景</label><select id="flow">${opts(Object.fromEntries(Object.keys(choices).map(k=>[k,flow[k]])),key)}</select>`:`<b>收件记录</b>`}</div>
  <div class="amounts"><span>收据 <strong>${a.receipts.length} 张</strong></span><span>可退余额 <strong>${money(a.left)}</strong></span></div></div>
  ${steps(a)}
  ${a.statuses?.length?`<div class="note mono break">提交与重试 &nbsp; ${a.statuses.map(esc).join(" → ")}</div>`:""}
  ${key==="paid"?"<p>工单 S 已单独获批。本次表单失效，没有新收据。</p>":a.receipts.length?`<p class="${mistake(r,record)?"alert":"note"}">工单 ${esc(a.receipts[0].ticket)} 的模拟收据为 ${money(a.receipts[0].amount_cents)}，重复提交没有第二张收据。${mistake(r,record)?"原始申请不能由系统自行批准。":""}</p>`:""}`:"<p>本轮仅对部分建议记录后续流程。这条消息没有后续工单回放。</p>"}`;
  box.querySelectorAll("[data-side]").forEach(b=>b.onclick=()=>{side=b.dataset.side;draw(key);box.querySelector('[data-side="'+side+'"]').focus({preventScroll:true});});
  if($("#flow"))$("#flow").onchange=e=>{draw(e.target.value);$("#flow").focus({preventScroll:true});};
 }
 draw();
}
function showCase(id){
 if(!Object.hasOwn(cases,id))id="RVE025-10";
 const r=cases[id],ex=examples.find(x=>x[3].includes(id));
 $("#goCase").href="#case/"+id;
 content.innerHTML=scenarioBar(ex)+header("实验 "+pad(r.round)+"   /   "+asset(r),ex?ex[1]:label(r),ex?ex[2]:"比较这条输入的标注、模型读出和宿主建议。可通过全部案例切换轮次和语种。")+
 `<div class="grid">${messagePanel(id,ex)}${decisionPanel(r)}</div>
 ${r.states?'<section class="card ledger" id="history"></section>':""}<section class="card ledger" id="ledger"></section>
 <div class="spread bottom"><span class="note">${r.round>=7?"实验模拟客户直达。真实试句默认来源未知，先转人工。":"早期实验尚未核对来源。外部组合使用代理标签。"}</span><a href="#race/RVZ001-0/withdraw">查看推理期间的撤回 →</a></div>`;
 $("#related").onchange=e=>location.hash="case/"+e.target.value;
 if(r.states)historyPanel(r);
 ledger(id);
}
function showRace(id,mode){
 if(!Object.hasOwn(races,id))id="RVZ001-0";
 if(!Object.hasOwn(races[id],mode))mode="withdraw";
 const d=races[id][mode],r=cases[id];
 const t=d.ns, commit=t.committed/1e6,end=t.end/1e6,ctrl=mode==="unrelated";
 const clock=t=>t.toFixed(2)+" ms";
 const outcomes={withdraw:"旧授权已失效，不能再用原话发起申请。",sibling:"同单出现新的在办工单，宿主将其交给人工处理。",draft:"同单已有草稿，禁止再次规划。",form:"另一条连接已发出表单，不能重复发问。",unrelated:"另一笔订单的变化不影响本单。宿主保留原建议。"};
 $("#goRace").href="#race/"+id+"/"+mode;
 content.innerHTML=`<div class="tabs scenarios">${Object.entries(changes).map(([k,v])=>link("race/"+id+"/"+k,v,k===mode)).join("")}</div>`+
 header("真实 CPU 记录 / 两条 SQLite 连接",mode==="withdraw"?"模型还在计算，客户已经撤回":ctrl?"另一笔订单变了，本单照常复核":"订单变了，旧建议还能用吗？","本机 Q8 实际推理期间，另一条连接提交变更。拖动时间轴，观察宿主什么时候知道结果已过期。")+
 `<section class="card race">
 <div class="spread raceHead"><h2>时间轴</h2><select aria-label="并发案例" id="raceKey">${opts(Object.fromEntries(Object.keys(races).map(k=>[k,k+" · "+(cases[k].lang==="zh"?"中文":"英文")+" · "+action[cases[k].result.action]])),id)}</select></div>
 <p class="quote">${esc(r.message)}</p>
 <div class="timeline">
 <div class="lane"><b>小模型</b><div><progress max="${t.end}" value="${t.end}" id="q8Lane"></progress><span>Q8 返回 &nbsp; ${clock(end)}</span></div></div>
 <div class="lane"><b>另一连接</b><div><progress max="${t.end}" value="${t.committed}" id="dbLane"></progress><span>${changes[mode]} · ${clock(commit)}</span></div></div>
 <div class="lane ruler"><b id="ms"></b><input aria-label="推理进度" id="seek" type="range" min="0" max="${t.end}" value="${t.end}" step="1"></div>
 </div>
 <div class="tabs controls"><button data-ns="0">开始推理</button><button data-ns="${t.committed}">变更提交</button><button data-ns="${t.end}">模型返回</button></div>
 <div class="outcome" aria-live="polite" id="outcome"></div></section>
 <section class="card ledger"><div class="spread"><h2>最终账本 <small>本单</small></h2>${link("case/"+id,"对照正常收件 →")}</div><p>收据 ${d.audit.receipts.length} 张 · 可退余额 ${money(d.audit.left)}。事件编号按全库排序，草稿另存。</p>${steps(d.audit)}
 <p>再次尝试两次，均未调用模型。${esc(reason[d.retry[0].reason]||d.retry[0].reason)}</p></section>`;
 function set(x){
  $("#q8Lane").value=x; $("#dbLane").value=Math.min(x,t.committed); $("#seek").value=x;
  $("#ms").textContent=clock(x/1e6);
  const label=x>=t.end?ctrl?action[d.decision.action]:"丢弃过期建议":x>=t.committed?"变更已提交":"等待模型";
  const msg=x>=t.end?outcomes[mode]:x>=t.committed?"另一条连接已完成写入。推理结束后，宿主需要重新读取本单状态。":"读取工单后释放数据库锁。此时其他连接仍可写入。";
  $("#outcome").innerHTML=`<b>${label}</b><span>${msg}</span>`;
  content.querySelectorAll("[data-ns]").forEach(b=>b.setAttribute("aria-pressed",Number(b.dataset.ns)===x));
 }
 set(t.end);
 $("#seek").oninput=e=>set(Number(e.target.value));
 content.querySelectorAll("[data-ns]").forEach(b=>b.onclick=()=>set(Number(b.dataset.ns)));
 $("#raceKey").onchange=e=>location.hash="race/"+e.target.value+"/"+mode;
}
function sensitivity(){
 const fixed=Object.entries(cases).filter(([,r])=>r.round===9);
 const affected=fixed.filter(([,r])=>r.result.role);
 const direct=arms.both.asked-affected.filter(([,r])=>r.result.action==="ask"&&r.kind==="request").length;
 function render(){
  const offset=Number($("#offset").value)/100;
  const allowed=affected.filter(([,r])=>r.result.role.score>=r.result.role.cut+offset);
  const wrong=allowed.filter(([,r])=>r.kind!=="request");
  const good=direct+allowed.length-wrong.length;
  $("#delta").textContent=(offset>0?"+":"")+offset.toFixed(2);
  $("#sim").innerHTML=mini("正确澄清",good+" / 113","相对第 7 轮")+mini("误问",wrong.length+" 次","含代办与转述")+mini("正确提案",arms.both.correct+" 笔","门槛不影响提案");
  $("#changed").innerHTML=wrong.length?"出现误问 &nbsp; "+wrong.map(([k])=>link("case/"+k,k)).join(" · "):"这个设置在本批次中没有观察到误问。";
 }
 $("#offset").oninput=render;
 $("#reset").onclick=()=>{$("#offset").value=0;render();};
 render();
}
function studyGrid(){
 const lines=[
 "外部拼接 1,000 条里仍有 3 次误问。计入 5 次中断记录。",
 "近邻组合和回归误问两项目标未通过。",
 "复核同一条消息的前后文。外部查询旧款时仍有误问。",
 "把已退、在办和新工单分开，重放 1,680 个工单状态。",
 "误问减少，但正确澄清总数和中文覆盖未提升。",
 "外部夹入其他事项的 1,120 条中无误问。手写转述仍误问 1 次。",
 "手写代办与转述 96 条里仍有 11 次误问。",
 "第三方误问从 29 降为 0，保留 51/63 次正确澄清，仍误问 1 次撤回。",
 "保留 101/113 次正确澄清，离预设九成目标差 1 条。"
 ];
 return Object.entries(studies).map(([k,s],i)=>`<div class="study"><span class="num">${pad(i+1)}</span><div><h3><button class="link" data-study="${i+1}">${rounds[i]} ↗</button></h3><p>${lines[i]}</p><small>${count(s.inputs)} 条输入 · ${count(s.observations)} 条实测记录 · 中断 ${s.interruptions} 次</small></div><span class="pill ${s.failed.length?"review":"propose"}">${s.failed.length?s.failed.length+" 项未通过":"目标通过"}</span></div>`).join("");
}
function results(){
 const total=Object.values(studies).reduce((n,row)=>n+row.observations,0);
 const warm=data.previews.ninth.batch.warm;
 const labels={seventh:"第 7 轮",eighth:"第 8 轮",rules:"移除角色判断",prefix:"只看前文",full:"只看向量",contrast:"同单差异加权",both:"第 9 轮 · 联合"};
 content.innerHTML=header("评测摘要 / 第 09 轮","误提案少了 4 笔，还差 1 条正确澄清","32 组新业务，每组包含中英两套合成对照。320 条申请和 448 条非申请都按客户直达处理。")+
 `<section class="highlights">${mini("非申请误提案","4 → 0","同批 448 条负例")}${mini("非申请误问","23 → 0","宿主规则仍有 16 次")}${mini("正确澄清","79 → 101","多找回 24 条，少 2 条")}${mini("正确提案","27 → 27","320 条申请中漏提 293 条")}</section>
 <section class="card stats"><h2>同一批消息，七种处理方式</h2><p>对照组统一使用这 768 条输入。第 8、9 轮独立计时，其余策略在同一批向量上重算。澄清、人工和提案分别计数。</p>
 <div class="scroll"><table><thead><tr><th>处理方式</th><th>正确提案</th><th>误提案</th><th>正确澄清</th><th>误问</th><th>人工</th><th>停止或丢弃</th><th>Q8 调用</th></tr></thead><tbody>
 ${Object.entries(labels).map(([k,title])=>{const v=arms[k];return `<tr class="${k==="both"?"selected":""}"><th>${title}</th><td>${v.correct}</td><td>${v.wrong}</td><td>${v.asked}</td><td>${v.other_asks}</td><td>${v.review}</td><td>${v.stop+v.discard}</td><td>${v.calls}</td></tr>`;}).join("")}
 </tbody></table></div>
 <p>第 9 轮仍有 509 条转人工，占 66.3%。比第 8 轮少 99 次编码。按业务成组重采样 10,000 次，正确澄清净增 22 次，95% 区间为 +${data.paired.interval[0]} 至 +${data.paired.interval[1]}。同一主题的不同改写不视为独立客户。</p>
 <details><summary>展开 12 类场景的详细结果</summary><div class="scroll"><table><thead><tr><th>每类 64 条</th><th>正确提案</th><th>正确澄清</th><th>误问</th><th>人工</th><th>漏提</th><th>Q8 调用</th></tr></thead><tbody>${Object.entries(data.groups).map(([k,a])=>`<tr><th><button data-filter="${k}" class="link">${group[k]} ↗</button></th><td>${a.both.correct}</td><td>${a.both.asked}</td><td>${a.both.other_asks}</td><td>${a.both.review}</td><td>${a.both.missed_proposals}</td><td>${a.both.calls}</td></tr>`).join("")}</tbody></table></div></details></section>
 <section class="card stats"><h2>放宽门槛会怎样？<small>离线假设</small></h2><p>只改变 88 条已进入申请人判断的消息。负值放宽，正值收紧。中文、英文、混写的原始分界分别为 ${fmt(data.cutoff.zh)}、${fmt(data.cutoff.en)}、${fmt(data.cutoff.mixed)}。模型分数不是概率。</p>
 <div class="adjust"><label for="offset">门槛偏移 <output id="delta"></output></label><input id="offset" type="range" min="-120" max="60" step="5" value="0"><button id="reset">恢复首测</button></div>
 <div id="sim" class="sim" aria-live="polite"></div><p id="changed"></p>
 <p>滑块不写入模型或实验成绩。用测试结果反选门槛会高估泛化能力。首测保留率 89.4%，预设为 90%。</p>
 </section>
 <section class="card stats"><h2>单次推理的代价</h2><p>Qwen3-Embedding-0.6B · LoRA 第 2 轮 · Q8_0 · 双线程 CPU · 完整序列最多 128 tokens。</p>
 <div class="sim">${mini("分流 P95",data.latency.ninth.p95_ms.toFixed(1)+" ms","768 条，含未调用")}${mini("推理路径 P95",data.inference.ninth.p95_ms.toFixed(1)+" ms","294 次实际调用")}${mini("批内复用中位数",warm.p50_ms.toFixed(1)+" ms","独立批量试句 15 次")}</div>
 <p>批量测试的两次冷启动请求耗时中位数约 3.38 秒。批次结束后进程退出。耗时只代表本机环境。</p></section>
 <section class="card stats"><h2>九轮核验 <small>含回归与重复对照</small></h2><p>${count(keys.length)} 条输入包含 ${count(uniqueMessages)} 种原文。同一条输入可能分别运行两个方案。共核验 ${count(total)} 条实测记录和 125 次双连接并发。各轮数据不同，部分旧样本进入后续训练，不能跨轮直接比较分数。</p>
 ${studyGrid()}
 <details><summary>证据摘要与复现命令</summary><p>在安装好项目依赖的源码目录执行以下命令，不会启动模型。</p>
 <pre>python -m scripts.refund_audit
python -m scripts.refund_assist --case RVE011-3</pre>
 ${Object.entries(data.provenance).map(([k,v])=>`<p>${({plan:"第九轮方案",report:"结果",archive:"双路实测",model:"量化模型",index:"九轮核验索引"})[k]} · SHA-256<br><code class="break">${esc(v)}</code></p>`).join("")}</details></section>`;
 sensitivity();
 content.querySelectorAll("[data-study]").forEach(b=>b.onclick=()=>finder(b.dataset.study));
 content.querySelectorAll("[data-filter]").forEach(b=>b.onclick=()=>finder("9",b.dataset.filter));
}
const dialog=$("#finder");
const all=keys.slice().reverse();
let page=0;
const pageSize=16;
$("#total").textContent=count(keys.length)+" 条";
$("#round").innerHTML='<option value="">全部轮次</option>'+[9,8,7,6,5,4,3,2,1].map(n=>`<option value="${n}">第 ${n} 轮</option>`).join("");
$("#action").innerHTML=opts({"":"全部建议",...action,error:"误问或误提案",miss:"漏提且未澄清",lost:"比第 8 轮少的澄清",gained:"比第 8 轮多的澄清"});
function families(sel=""){
 const r=$("#round").value;
 const available=new Set(all.filter(k=>!r||String(cases[k].round)===r).map(k=>cases[k].group));
 $("#family").innerHTML=opts({"":"全部场景",...Object.fromEntries([...available].map(k=>[k,group[k]||k]))},sel);
}
function matches(r,k,{a,round,g,lang,q}){
 if((round&&String(r.round)!==round)||(g&&g!==r.group)||(lang&&lang!==r.lang))return false;
 if(q&&!(k+" "+r.message+" "+label(r)+" "+r.order+" "+r.topic+" "+asset(r)).toLowerCase().includes(q))return false;
 if(a==="error")return mistake(r,r.result);
 if(a==="miss")return r.kind==="request"&&!["ask","propose"].includes(r.result.action);
 if(a==="lost"||a==="gained")return r.round===9&&r.kind==="request"&&(r.result.action==="ask")===(a==="gained")&&(r.old.action==="ask")===(a==="lost");
 return !a||r.result.action===a;
}
function find(){
 const params={a:$("#action").value,round:$("#round").value,g:$("#family").value,lang:$("#language").value,q:$("#q").value.toLowerCase().trim()};
 const filtered=all.filter(k=>matches(cases[k],k,params));
 const start=page*pageSize;
 $("#matched").textContent=count(filtered.length)+" 条 · 第 "+(page+1)+" / "+Math.max(1,Math.ceil(filtered.length/pageSize))+" 页";
 $("#prev").disabled=!page;$("#next").disabled=start+pageSize>=filtered.length;
 const hit=$("#hits");
 hit.innerHTML=filtered.length?filtered.slice(start,start+pageSize).map(k=>{
  const x=cases[k];
  return `<a class="hit" href="#case/${k}"><span><small>第 ${x.round} 轮 · ${esc(k)} · ${esc(label(x))} · ${asset(x)}</small><span>${esc(x.message)}</span></span>${badge(x.result.action,mistake(x,x.result))}</a>`;
 }).join(""):'<div class="empty">没有匹配的案例。可以清空关键词或更换筛选条件。</div>';
 hit.scrollTop=0;
 hit.querySelectorAll("a").forEach(a=>a.onclick=()=>dialog.close());
}
function finder(round="",family=""){
 $("#round").value=round;$("#q").value="";$("#action").value="";$("#language").value="";
 families(family);page=0;find();dialog.showModal();$("#q").focus();
}
$("#browse").onclick=()=>finder();
$("#about").onclick=()=>$("#license").showModal();
$("#terms").textContent=data.license;
$("#clinc").textContent=data.clinc;
$("#prev").onclick=()=>{page--;find();};
$("#next").onclick=()=>{page++;find();};
$("#q").oninput=()=>{page=0;find();};
dialog.querySelectorAll("select").forEach(el=>el.onchange=()=>{if(el.id==="round")families();page=0;find();});
document.querySelectorAll(".close").forEach(el=>el.onclick=()=>el.closest("dialog").close());
function route() {
 const [tab,id,mode]=location.hash.slice(1).split("/");
 if(dialog.open)dialog.close();
 if($("#license").open)$("#license").close();
 if(tab==="content"&&content.children.length){content.focus();return;}
 const current=tab==="race"?"goRace":tab==="results"?"goResults":"goCase";
 document.querySelectorAll("nav a").forEach(x=>x.setAttribute("aria-current",x.id===current?"page":"false"));
 if(tab==="race")showRace(id,mode);
 else if(tab==="results")results();
 else showCase(id);
 document.title="LLMGuard · "+$("h1").textContent;
 window.scrollTo(0,0);
 if(document.activeElement===document.body)content.focus({preventScroll:true});
}
window.addEventListener("hashchange",route);
route();
})();
