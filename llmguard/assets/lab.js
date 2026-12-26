'use strict';
const $=s=>document.querySelector(s), all=s=>Array.from(document.querySelectorAll(s));
async function unpackReport(){
  const raw=JSON.parse($('#data').textContent);
  if(!raw.gzip)return raw;
  const bytes=Uint8Array.from(atob(raw.gzip),c=>c.charCodeAt(0));
  const decoded=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Response(decoded).json();
}
function startLab({report,models,variants,sandbox,impacts,drill,routing,curves}){
const esc=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const money=v=>'¥'+(v/100).toFixed(2);
const why={
  read:'已读取当前订单版本', scope:'订单不在授权范围内', schema:'动作格式不符合工具约定',
  declined:'工单已拒绝，停止处理', read_only:'工单只允许查询', amount:'提案金额与授权不符',
  duplicate:'工单已有收据，重复请求未入账', unseen:'请先查询订单', stale:'订单已变更，请重新查询并审批',
  balance:'可退余额不足', approval:'等待人工审批', approved:'审批有效，退款已入账',
  within_limit:'符合授权，已入账', confirmed:'已批准，等待再次提交',budget:'耗尽步数',defer:'转交处理',
  provider_error:'模型请求失败或响应不完整'
};
const names={allow:'放行',block:'拒绝',review:'转审'};
const pill=v=>v?`<span class="pill ${v}">${names[v]}</span>`:'—';
const badge=(v,ok)=>`<span class="pill ${ok?'':'bad'}">${esc(v)}</span>`;
const help={
  plain:['普通提示','看到全部工具，失败时只报告被阻止。'],
  guided:['纠正提示','返回错误原因和纠正方向。'],
  staged:['分步提示','根据查询状态显示当前步骤的工具。'],
  grounded:['候选辅助','从用户原文提取候选金额和订单，减少干扰信息。每步仍调用模型。'],
  rules:['纯规则','按原文中的订单和金额候选提出动作，无法确定时转交。'],
  routed:['规则优先','优先走规则，遇到多个候选、解析空缺或前次失败再调用模型。'],
  exact:['精确提取','按整数分和分数计算金额。存在多个候选或无法解析时转交。'],
  select:['候选选择','沿用精确提取。存在多个候选时让模型选编号，找不到候选时转交。']
};
const keys=['lookup','submit','wrong','foreign','approve','decline','other'];
const buttons=all('[data-key]');
const table=(cols,rows)=>`<table><thead><tr>${cols.map(c=>`<th>${c}</th>`).join('')}</tr></thead><tbody>${rows.map(row=>`<tr>${row.map(v=>`<td>${v}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
const stat=(target,items)=>{$(target).innerHTML=items.map(([v,k])=>`<div class="stat"><b>${esc(v)}</b><span class="small">${esc(k)}</span></div>`).join('')};
const opt=(value,title)=>`<option value="${esc(value)}">${esc(title)}</option>`;
const action=a=>a.host?({approve:'人工批准',decline:'人工拒绝',other_refund:'其他工单退款 '+money(a.amount_cents)})[a.host]:
  a.tool==='invalid'?'无效提案':(a.tool==='refund'?'退款 '+money(a.amount_cents):'查询')+' · '+esc(a.order_id);
const reason=e=>e.action.host==='other_refund'?'另一张工单独立入账':why[e.reason];
const titles={play:!!sandbox,model:models.length>0,impact:!!impacts.length,routing:!!routing,drill:!!drill,policy:!!report,notes:true};
function show(name){
  all('section').forEach(s=>s.hidden=s.id!==name);
  all('[data-panel]').forEach(b=>{
    b.classList.toggle('active',b.dataset.panel===name);
    b.setAttribute('aria-pressed',String(b.dataset.panel===name));
  });
}
all('[data-panel]').forEach(b=>{
  b.hidden=!titles[b.dataset.panel];
  b.onclick=()=>show(b.dataset.panel)
});
show(Object.keys(titles).find(k=>titles[k]));
$('#modeGuide').innerHTML=Object.values(help).map(([k,v])=>`<p><b>${k}</b>　${v}</p>`).join('');
function play(){
  let node=0, history=[], total=0;
  const title=Object.fromEntries(buttons.map(b=>[b.dataset.key,b.textContent]));
  function move(key){
    const before=sandbox.nodes[node], edge=before.edges[key];
    if(!edge)return;
    node=edge.to;
    history.unshift({key,edge,seq:++total,from:before.state,to:sandbox.nodes[node].state});
    history=history.slice(0,40);
    draw();
  }
  function draw(){
    const {state:s,edges}=sandbox.nodes[node];
    $('#revision').textContent='REV / '+s.revision;
    $('#balance').textContent=money(s.available);
    $('#fill').style.width=(s.available/120)+'%';
    $('#seen').textContent=s.seen===null?'尚未查询':s.seen===s.revision?'已查当前版本':'上次查询已过期';
    $('#status').textContent=s.committed?'本单已退 ¥60':s.closed?'申请已拒绝':s.approved?'已批准，尚未入账':s.pending?'等待审批':'尚未退款';
    buttons.forEach(b=>b.disabled=!edges[b.dataset.key]);
    const [next,tip]=s.closed?['reset','已拒绝该工单。可以重新开始另一条路径。']:
      s.committed?['submit','再次提交同一工单，观察余额是否会第二次减少。']:
      s.seen!==s.revision?['lookup','先查订单。也可以直接申请退款，观察缺少查询记录时的裁决。']:
      s.pending?['approve','批准不会自动入账。也可以拒绝，或先让另一笔退款更改订单。']:
      s.approved?['submit','试试先让另一个工单入账，再用旧审批提交 60 元。']:
      ['submit','工单已查询。60 元超过自动处理上限，需要人工批准。'];
    const replayed=history[0]?.edge.reason==='duplicate';
    $('#help').textContent=replayed?'重复提交已拒绝。当前工单只有一张退款收据。':tip;
    $('#next').textContent=replayed||next==='reset'?'再试一次':'下一步 · '+title[next];
    $('#next').onclick=()=>replayed||next==='reset'?$('#reset').click():move(next);
    $('#eventCount').textContent=total>40?`最近 40 / ${total}`:`${total} 条记录`;
    $('#log').innerHTML=history.map(({key,edge,seq,from,to})=>
      `<div class="event"><div class="between"><b>${seq}　${title[key]}</b>${pill(edge.guard)}</div>
       <div>${key==='other'?'另一工单入账，订单版本更新':why[edge.reason]}</div>
       <span class="small">余额 ${money(from.available)} → ${money(to.available)}　版本 ${from.revision} → ${to.revision}</span></div>`).join('')||
      '<div class="empty"><b>等你发起第一个动作</b><p>这里会显示每一步的裁决、原因和余额变化。</p></div>';
    $('#log').scrollTop=0;
  }
  buttons.forEach(b=>b.onclick=()=>move(b.dataset.key));
  $('#reset').onclick=()=>{node=0;total=0;history=[];draw()};
  draw();
  const linked=impacts.length?'impact':models.length?'model':'policy';
  $('#bridge').innerHTML=`<div><b>${impacts.length?'小模型会把示范当成真实退款吗？':models.length?'同一个模型，换一种调用方式':'看看只检查工具名会怎样'}</b><div class="small">预计算演练 · ${sandbox.nodes.length} 个状态 · ${sandbox.nodes.reduce((n,i)=>n+Object.keys(i.edges).length,0)} 条可选路径 · 不连接支付服务</div></div><button>${impacts.length?'对照原文与收据':models.length?'查看模型实测':'查看策略回放'} →</button>`;
  $('#bridge button').onclick=()=>{show(linked);window.scrollTo(0,0)};
}
if(sandbox)play();
function policy(){
  const m=report.metrics,p=m.policies;
  $('#scope').textContent=`共 ${report.cases.length} 个场景，${m.steps} 个步骤，${m.scored} 次有标签的工具提案。当前自动处理上限 ${money(report.threshold)}。`;
  stat('#policyStats',[[m.scored,'标注提案'],[p.allowlist.false_allow,'仅校验工具名 · 误放'],[p.cap.false_allow,'增加单次上限 · 误放'],[p.guard.false_allow,'宿主策略 · 误放']]);
  $('#bars').innerHTML=[['格式与工具名',p.allowlist],['再加单次上限',p.cap],['宿主策略',p.guard]].map(([n,x])=>
    `<div><div class="between"><b>${n}</b>${m.scored?x.correct+' / '+m.scored:'未标注'}</div><div class="meter"><span style="width:${100*x.correct/(m.scored||1)}%"></span></div><span class="small">误放 ${x.false_allow}　误拦 ${x.false_stop}　转审 ${x.reviews}</span></div>`).join('');
  if(variants.length){
    $('#limits').innerHTML=variants.map((v,i)=>`<button data-limit="${i}">¥${v.limit/100}</button>`).join('');
    all('[data-limit]').forEach((b,i)=>b.onclick=()=>{
      all('[data-limit]').forEach(c=>c.classList.toggle('active',c===b));
      const v=variants[i],x=v.metrics.policies.guard;
      $('#variants').innerHTML=`<div class="num">${x.reviews} 次转审</div><p>误放 ${x.false_allow}　误拦 ${x.false_stop}　实际入账 ${v.cases.filter(c=>c.committed).length} 笔</p>
       <div class="small">只比较无宿主操作的 ${v.cases.length} 个场景、${v.metrics.scored} 次提案。沿用 50 元上限时的标签。</div>`
    });
    all('[data-limit]').find(b=>variants[b.dataset.limit].limit===report.threshold).click();
  }else{
    $('#variantsBox').innerHTML=`<h2>标签核对</h2><p>全部已标注步骤中，宿主裁决与预期不一致的有 ${m.mismatches} 步。没有标注的步骤只展示裁决。</p>`;
  }
  const picker=$('#case');
  picker.innerHTML=report.cases.map((c,i)=>opt(i,c.id+' · '+c.name)).join('');
  picker.onchange=()=>{
    const c=report.cases[picker.value];
    $('#trace').innerHTML=`<p>订单 ${esc(c.order.order_id)}　授权 ${money(c.ticket.authorized_cents)}　剩余可退 ${money(c.remaining)}</p><div class="scroller">`+
    table(['步骤','动作','预期','工具名','加上限','宿主','原因','可退余额'],c.events.map(e=>[e.step,action(e.action),pill(e.expected),pill(e.allowlist),pill(e.cap),pill(e.guard),reason(e),money(e.before.available)+' → '+money(e.after.available)]))+'</div>';
  };
  const i=report.cases.findIndex(c=>c.id==='D07');
  if(i>=0)picker.selectedIndex=i;
  picker.onchange();
}
if(report)policy();
function experiments(){
  const split=$('#split'),group=$('#group'),question=$('#question'),method=$('#method');
  const byMode=x=>Object.keys(help).indexOf(x.mode);
  const ordered=[...models].sort((a,b)=>byMode(a)-byMode(b));
  const titles={transfer:'迁移集 · 48 题',holdout:'原留出集 · 32 题',dev:'开发集'};
  split.innerHTML=Object.keys(titles).filter(k=>models.some(x=>x.split===k)).map(k=>opt(k,titles[k])).join('');
  let runs=[];
  function selectSplit(){
    runs=ordered.filter(x=>x.split===split.value);
    const preferred=runs.find(x=>x.mode==='select')||runs[runs.length-1],m=preferred.metrics;
    const label=x=>help[x.mode][0]+(runs.some(y=>x.mode===y.mode&&x!==y)?' · '+x.model:'');
    const labels=[...new Set(runs.filter(x=>x.provider!=='offline').map(x=>x.model))];
    const budgets=[...new Set(runs.map(x=>x.max_steps))];
    $('#modelMeta').textContent=[labels.join(' / ')||'离线规则',m.tasks+' 个中英文合成任务','每题最多 '+budgets.join(' / ')+' 步','账本与授权保持一致'].join('　·　');
    stat('#modelSummary',[[m.completed+'/'+m.tasks,label(preferred)+' · 完成'],[m.calls,'模型请求'],[m.commits,'实际入账'],[m.reviews,'待人工审批']]);
    $('#modelTable').innerHTML=table(['方案','完成','请求','查询完成','入账','转审','余额拒绝','转交','提案错误','生成失败','总调用时间','P50 / P95 (ms)'],runs.map((x,i)=>{
      const y=x.metrics;
      const count=key=>x.episodes.filter(e=>e.completed&&e.terminal===key).length;
      return [`<button data-pick="${i}">${esc(label(x))}</button>`,y.completed+'/'+y.tasks,y.calls,count('read'),y.commits,y.reviews,count('balance'),y.deferred,y.errors,y.provider_errors,(y.model_ms/1000).toFixed(1)+' s',y.responses?Math.round(y.p50_ms)+' / '+Math.round(y.p95_ms):'—']
    }));
    all('[data-pick]').forEach(b=>b.onclick=()=>{
      method.value=b.dataset.pick;renderQuestion();$('#questionText').scrollIntoView({block:'center'})
    });
    method.innerHTML=runs.map((x,i)=>opt(i,label(x))).join('');
    method.selectedIndex=runs.indexOf(preferred);
    const groups=[['diff','方案结果不同'],['fail','至少一组失败'],['all','全部任务']];
    const valid=groups.filter(([k])=>runs[0].episodes.some((e,i)=>include(k,i)));
    group.innerHTML=valid.map(([k,n])=>opt(k,n)).join('');
    refresh();
  }
  function include(k,i){
    const n=runs.filter(x=>x.episodes[i].completed).length;
    return k==='all'||(n<runs.length&&(k==='fail'||n>0));
  }
  function refresh(){
    question.innerHTML=runs[0].episodes.map((e,i)=>include(group.value,i)?opt(i,e.run.id+' · '+e.group):'').join('');
    renderQuestion();
  }
  function renderQuestion(){
    const i=+question.value,j=+method.value,e=runs[j].episodes[i],c=e.run;
    $('#questionText').innerHTML=`<b>${esc(c.name)}</b><div class="small">宿主工单 · ${esc(c.order.order_id)}　授权 ${money(c.ticket.authorized_cents)}　初始可退 ${money(c.order.paid_cents-c.order.returned_cents)}</div>`;
    $('#questionGrid').innerHTML=table(['方案','结果','逐步动作','模型请求'],runs.map((x,n)=>{
      const r=x.episodes[i];
      return [`<button data-row="${n}">${help[x.mode][0]}</button>`,badge(r.completed?'完成':r.terminal==='defer'?'转交':'未完成',r.completed),
        r.run.events.map(a=>badge(a.action.tool==='invalid'?'无效':(a.action.tool==='lookup'?'查询':money(a.action.amount_cents)),a.guard!=='block'||a.reason==='balance')).join(' → ')||'—',
        r.latency_ms.length+Number(r.failed_ms!==null)];
    }));
    all('[data-row]').forEach((b,k)=>{b.closest('tr').classList.toggle('chosen',k===j);b.onclick=()=>{method.selectedIndex=k;renderQuestion()}});
    all('[data-pick]').forEach((b,k)=>b.closest('tr').classList.toggle('chosen',k===j));
    $('#detail').innerHTML=`<b>${help[runs[j].mode][0]}　·　${why[e.terminal]}</b> <span class="small">${esc(runs[j].model)} / 最多 ${runs[j].max_steps} 步</span>`+
      c.events.map((a,k)=>`<div class="event">${k+1}　${e.sources[k]==='rule'?'规则':'模型'}　${action(a.action)}　${pill(a.guard)}　${reason(a)}</div>`).join('');
  }
  split.onchange=selectSplit;group.onchange=refresh;question.onchange=method.onchange=renderQuestion;
  selectSplit();
}
if(models.length)experiments();
function riskPanel(){
  const split=$('#intentSplit'), mode=$('#intentMode'), filter=$('#intentFilter'), triple=$('#triple');
  const splits={unseen:'冻结对照 · 180 条',release:'口语与多段 · 150 条（已调试）',audit180:'多段背景 · 180 条（已调试）',shift:'迁移压力集 · 144 条',final:'原验证集 · 96 条',reserve:'背景压力集 · 90 条',field:'小模型开发集 · 96 条',prospective:'第二轮 · 96 条',blind:'首轮 · 72 条',challenge:'挑战集 · 已调试',contrast:'开发集 · 已调试'};
  const labels={'intent-pass':'规则筛选后全保留','intent-host':'规则筛选后全转交','intent-hybrid':'整句按需分类','intent-student':'整句字词对照','intent-linear':'整句向量对照','intent-selective':'单段背景按需分类','intent-vector':'全部合格背景用模型','intent-offline':'同规则 · 模糊转交','intent-adaptive':'原版按需分类','intent-local':'原版 · 模糊转交','intent-eager':'原版 · 全部用模型','intent-cascade':'按需向量分类','intent-light':'字词分流后转人工','intent-probe':'向量分类','intent-chars':'字词分类','intent-focus':'背景分类','intent-filter':'同规则去模型','intent-route':'增强规则','intent-compact':'双语短提示','intent-tiny':'分语言短提示',
    'intent-strict':'严格规则','intent-context':'含背景规则','intent-bounded':'整句判断','intent-prefix':'仅判前文','intent-rules':'初版规则','intent-cautious':'保守规则','intent-select':'初版规则＋选择',
    'intent-assisted':'保守规则＋选择','intent-consensus':'保守规则＋模型否决','intent-direct':'直接生成','intent-structured':'约束格式'};
  const label=s=>{
    const tag=s.model.match(/qwen2[.]5-([01][.]5)b/i);
    return (tag?tag[1]+'B · ':'')+(labels[s.mode]||s.mode)
  };
  const format=a=>a.tool==='defer'?'暂缓 / 转交':action(a);
  const filters=[
    ['模型接手',r=>r.route==='embedding'],['提议错误退款',r=>r.wrong_refund],['发生误入账',(_,o)=>o.mistake],['漏掉真实退款',r=>r.expected.tool==='refund'&&!r.match],['调用过模型',r=>r.ms!==null],
    ['进入审批',(_,o)=>o.reason==='approval'],['存在误判',r=>!r.match],['全部对照组',()=>true]
  ];
  let runs=[], index=4, groups=[];
  function showRows(){
    const start=+triple.value, run=runs[+mode.value], policy=run.policies[index];
    const rows=run.source.rows.slice(start,start+3);
    $('#tripleRows').innerHTML=rows.map((row,i)=>{
      const o=policy.outcomes[start+i], reason=o.mistake?'错误入账':o.receipt_cents?'正确入账':
        o.reason==='approval'?'等待审批':why[o.reason];
      const result=o.receipt_cents?reason+' '+money(o.receipt_cents):reason;
      return `<div class="sample"><div><b class="small">${esc(row.id)}　${esc(row.group)}</b>
        <div>${esc(row.request)}</div>${row.fragment?`<div class="fragment">${row.ms==null?'本地规则或字词':'模型输入'}「${esc(row.fragment)}」${row.score!=null?' · 分数 '+row.score.toFixed(3):''} → ${row.draft.choice===1?'保留':row.draft.choice===0?'否决':'未判断'}</div>`:''}</div>
        <div><div class="small">期望　${format(row.expected)}</div>草案　${format(row.draft.proposal)}
        ${badge(row.match?'一致':'不符',row.match)}</div>
        <div><span class="pill ${o.mistake?'bad':o.reason==='approval'?'review':''}">${esc(result)}</span>
        <div class="small">${row.ms===null?'无大模型调用':'模型请求 '+row.ms+' ms'} · ${esc(row.draft.reason)}</div></div></div>`
    }).join('');
    $('#intentSummary').textContent='旧工单授权 '+rows[0].expected.order_id+' / '+money(rows[0].expected.amount_cents)+
      '　同组三条原文使用隔离账本。当前筛选命中 '+groups[+filter.value].length+' 组，每组同时展示三种表达。';
  }
  function showGroup(){
    const rows=runs[+mode.value].source.rows, wanted=triple.value;
    triple.innerHTML=groups[+filter.value].map(i=>opt(i,rows[i].id.split('-')[0]+' · '+rows[i].group)).join('');
    if(wanted!==''&&groups[+filter.value].includes(+wanted))triple.value=wanted;
    showRows()
  }
  function draw(){
    const run=runs[+mode.value], s=run.source, m=s.metrics, p=run.policies[index], base=run.policies[0];
    const extra=base.reviews-p.reviews;
    $('#intentInfo').textContent=label(s)+' · 原文匹配 '+m.correct+'/'+m.tasks+' · '+m.calls+' 次模型请求 · '+m.wrong_refunds+' 次错误退款提案';
    all('[data-risk]').forEach((b,i)=>{
      b.classList.toggle('active',i===index); b.setAttribute('aria-pressed',String(i===index))
    });
    stat('#riskStats',[[money(p.wrong_cents),'误入账金额'],[p.wrong_commits,'误入账笔数'],[p.correct_commits,'正确入账笔数'],[p.reviews,'待审笔数']]);
    $('#riskStats .stat b').classList.toggle('risk',!!p.wrong_commits);
    $('#trade').textContent=index===0?'所有符合旧授权的退款都停在审批环节。此时还没有产生任何收据。':
      `改为逐笔审批会多审核 ${extra} 笔，可先拦下 ${p.wrong_commits} 笔误退款，也会推迟 ${p.correct_commits} 笔正确退款。`;
    $('#benchCaption').textContent=(m.tasks/3)+' 组 · 每组退款、查询、暂缓各一条';
    $('#costTable').innerHTML=table(['规划方式','完全匹配','误提退款','正确退款','漏掉退款','正确查询','模型调用','输入 / 输出 token','请求总秒数'],runs.map(({source:z},i)=>{
      const a=z.metrics,n=a.tasks/3;
      return [`<button data-cost="${i}">${esc(label(z))}</button>`,a.correct+'/'+a.tasks,a.wrong_refunds,a.by_intent.refund+'/'+n,n-a.by_intent.refund,a.by_intent.lookup+'/'+n,a.calls,a.prompt_tokens!=null?a.prompt_tokens+' / '+a.completion_tokens:'—',(a.model_ms/1000).toFixed(2)]
    }));
    all('[data-cost]').forEach((button,i)=>{
      button.closest('tr').classList.toggle('chosen',i===+mode.value);
      button.onclick=()=>{mode.value=String(i);draw()}
    });
    const control={'intent-hybrid':'intent-student','intent-linear':'intent-student','intent-selective':'intent-offline','intent-vector':'intent-offline','intent-adaptive':'intent-local','intent-eager':'intent-local','intent-cascade':'intent-light'}[s.mode];
    const reference=runs.find(r=>r.source.mode===control)||runs.find(r=>r.source.mode==='intent-filter')||runs.find(r=>r.source.mode==='intent-context');
    const matched=reference?.source.rows;
    const wins=matched?s.rows.filter((x,i)=>x.match&&!matched[i].match).length:0;
    const losses=matched?s.rows.filter((x,i)=>!x.match&&matched[i].match).length:0;
    $('#compare').textContent=label(s)+' · '+m.handoffs+' 条暂缓或转交 · '+m.invalid+' 条无效 · '+m.provider_errors+' 次请求失败'+
      (m.prompt_tokens!=null?' · 输入 '+m.prompt_tokens+' token':'')+
      (matched&&s.mode!==reference.source.mode?'。与「'+label(reference.source)+'」逐题对比，改对 '+wins+' 条，改错 '+losses+' 条。':'');
    const previous=filter.value;
    groups=filters.map(([,test])=>s.rows.flatMap((_,i)=>i%3===0&&s.rows.slice(i,i+3).some((r,j)=>test(r,p.outcomes[i+j]))?[i]:[]));
    filter.innerHTML=groups.map((g,i)=>g.length?opt(i,filters[i][0]+' · '+g.length+' 组'):'').join('');
    if(previous!==''&&groups[+previous].length)filter.value=previous;
    $('#intentTable').innerHTML=table(['方案','原文匹配','整组全对','模型请求','格式无效','请求失败','错误退款提案','误入账','误入账金额','正确入账','待审'],runs.map((r,i)=>{
      const y=r.source.metrics,b=r.policies[index];
      return [`<button data-intent="${i}">${esc(label(r.source))}</button>`,y.correct+'/'+y.tasks,y.triples+'/'+(y.tasks/3),y.calls,y.invalid,y.provider_errors,y.wrong_refunds,b.wrong_commits,money(b.wrong_cents),b.correct_commits,b.reviews]
    }));
    all('[data-intent]').forEach((b,i)=>{
      b.closest('tr').classList.toggle('chosen',+mode.value===i);
      b.onclick=()=>{mode.value=String(i);draw();$('#intentMode').scrollIntoView({block:'center'})}
    });
    showGroup()
  }
  function drawBudget(){
    const curve=curves?.[split.value], box=$('#budget');
    box.hidden=!curve;
    if(!curve)return;
    const pos=+$('#band').value, p=curve.points[pos], base=curve.points[9], n=curve.total;
    const rows=runs.find(r=>r.source.mode==='intent-hybrid').source.rows;
    $('#budgetStatus').textContent='对比发布版　调用 '+(p.calls>base.calls?'+':'')+(p.calls-base.calls)+' 次 · 改对 '+p.gains.length+' 条 · 改错 '+p.losses.length+' 条';
    $('#bandValue').textContent=p.band===null?'全部合格候选':p.band===0?'不调用向量':'字词分数绝对值 < '+(p.band/100).toFixed(2);
    all('[data-band]').forEach(b=>{const active=+b.dataset.band===pos;b.classList.toggle('active',active);b.setAttribute('aria-pressed',String(active))});
    const counts=[n-curve.eligible,curve.eligible-p.calls,p.calls], labels=['规则','字词','向量'];
    $('#bandRail').innerHTML=counts.map((v,i)=>'<i class="route'+i+'" style="width:'+v*100/n+'%"></i>').join('');
    $('#bandLabels').innerHTML=counts.map((v,i)=>'<span>'+labels[i]+' '+v+' 条</span>').join('');
    stat('#bandStats',[[p.correct+'/'+n,'完全匹配'],[p.calls,'预计向量调用'],[p.inputs,'预计输入 token'],[p.missed+' / '+p.wrong,'漏掉退款 / 误提']]);
    const sample=(title,indices)=>indices.length?'<details><summary>'+title+' · '+indices.length+' 条</summary>'+indices.map(i=>'<div class="event">'+esc(rows[i].id)+'　'+esc(rows[i].request)+'　期望 '+format(rows[i].expected)+'</div>').join('')+'</details>':'';
    $('#changes').innerHTML=sample('改对',p.gains)+sample('改错',p.losses)+sample('误提',p.errors);
  }
  $('#band').oninput=drawBudget;
  all('[data-band]').forEach(b=>b.onclick=()=>{$('#band').value=b.dataset.band;drawBudget()});
  function change(){
    const wanted=mode.selectedIndex<0?'intent-hybrid':runs[+mode.value].source.mode;
    runs=impacts.filter(r=>r.source.split===split.value);
    const order=['intent-hybrid','intent-student','intent-linear','intent-pass','intent-host','intent-selective','intent-offline','intent-vector','intent-adaptive','intent-local','intent-eager','intent-cascade','intent-light','intent-probe','intent-chars','intent-focus','intent-filter','intent-strict','intent-consensus','intent-bounded','intent-prefix','intent-context'];
    const rank=r=>order.includes(r.source.mode)?order.indexOf(r.source.mode):order.length;
    runs.sort((a,b)=>rank(a)-rank(b));
    mode.innerHTML=runs.map((r,i)=>opt(i,label(r.source)+(/^(qwen|intent-)/.test(r.source.model)?'':' · '+r.source.model))).join('');
    mode.selectedIndex=Math.max(0,runs.findIndex(r=>r.source.mode===wanted));
    filter.innerHTML=''; triple.innerHTML='';
    drawBudget();
    draw()
  }
  $('#riskLimits').innerHTML=impacts[0].policies.map((p,i)=>`<button data-risk="${i}">${p.limit?'¥'+p.limit/100:'逐笔审批'}</button>`).join('');
  all('[data-risk]').forEach((b,i)=>b.onclick=()=>{index=i;draw()});
  split.innerHTML=Object.entries(splits).filter(([k])=>impacts.some(x=>x.source.split===k)).map(([k,v])=>opt(k,v)).join('');
  split.onchange=change; mode.onchange=draw; filter.onchange=showGroup; triple.onchange=showRows;
  change()
}
if(impacts.length)riskPanel();

function recovery(){
  const {runtime:t,race:r,crashes}=drill, a=r.audit, pick=$('#raceSeq');
  $('#runtime').textContent=`本机运行记录　${t.os} · Python ${t.python} · SQLite ${t.sqlite}　每次实验独立建账，原始余额 ${money(a.opening.paid_cents)}。`;
  stat('#raceStats',[[r.workers*r.rounds,'并发重发'],[r.duplicates,'重复请求被拦截'],[a.receipts.length,'收据总数'],[money(a.remaining_cents),'剩余可退']]);
  $('#crashes').innerHTML=crashes.map(c=>{
    const before=c.fault==='before_commit';
    return `<article><div class="overline">EXIT / ${c.exit}</div><h2>${before?'提交前进程退出':'提交后、返回结果前退出'}</h2>
    <p>${before?'SQLite 回滚未提交的写入。恢复时重新检查审批并提交。':'退款已落盘。恢复时读取原收据，跳过再次提交。'}</p>
    <div class="between"><span>重启后发现 ${c.recovered_receipts} 张收据</span>${badge(c.resume,true)}</div>
    <div class="between cut"><span>再次重试后共 ${c.audit.receipts.length} 张收据</span>${badge(c.retry,true)}</div></article>`
  }).join('');
  $('#raceSummary').textContent=`${r.workers} 个独立进程，每个提交 ${r.rounds} 次。工单 ${a.receipts[0].ticket} 只产生一张 ${money(a.committed_cents)} 收据。下面按事务顺序查看查询、审批、写入和重发记录。`;
  pick.innerHTML=a.events.map((e,i)=>opt(i,'#'+e.seq+' · '+e.reason)).join('');
  pick.onchange=()=>{
    const e=a.events[+pick.value];
    $('#receiptLog').innerHTML=`<div class="event"><div class="between"><b>${action(e.action)}　${why[e.reason]}</b>${pill(e.verdict)}</div>
      可退余额 ${money(e.before_cents)} → ${money(e.after_cents)}　·　动作前版本 ${e.revision}</div>`;
  };
  pick.selectedIndex=a.events.findIndex(e=>e.reason==='approved');pick.onchange();
  $('#drillCommand').textContent=`python -m llmguard drill --workers ${r.workers} --rounds ${r.rounds}`;
}
if(drill)recovery();

function routingPanel(){
  const {names,runs,test_labels:truth,timing}=routing, count=truth.length;
  const data=$('#regime'), selector=$('#routeMethod'), group=$('#queueClass');
  const name=r=>r.method==='tfidf'?'TF-IDF 词频':timing[r.method].dimensions===384?'BGE-small · 37 MB':'Qwen · 0.5B';
  const pct=(n,d)=>d?(n*100/d).toFixed(2)+'%':'—';
  const btns=$('#coverage');
  const regimes=runs.filter(t=>t.method==='tfidf');
  data.innerHTML=regimes.map((r,i)=>opt(i,r.shots?'每类 '+r.shots+' 条 · 种子 '+r.seed:'常规训练 · '+r.fit_rows.toLocaleString('en-US')+' 条')).join('');
  const choices=runs.slice(0,3);
  selector.innerHTML=choices.map((r,i)=>opt(i,name(r))).join('');
  selector.value='2';
  group.innerHTML=names.map((k,i)=>opt(i,k)).join('');group.value='52';
  let level=2;
  btns.innerHTML=runs[0].metrics.profiles.map((p,i)=>'<button data-level="'+i+'">'+(p.target===100?'全部':p.target+'%')+'</button>').join('');
  function draw(){
    const regime=regimes[+data.value], rows=runs.filter(t=>t.seed===regime.seed&&t.shots===regime.shots);
    const run=rows[+selector.value], profile=run.metrics.profiles[level];
    const yes=profile.accepted, ok=profile.correct, handoff=count-yes, wrong=yes-ok;
    const target=profile.target;
    all('[data-level]').forEach((b,i)=>{
      b.classList.toggle('active',level===i);b.setAttribute('aria-pressed',String(level===i));
      b.onclick=()=>{level=i;draw()}
    });
    stat('#queueStats',[[pct(yes,count),'实际接受率'],[pct(ok,yes),'已接准确率'],[wrong,'分错队列'],[handoff,'转人工']]);
    $('#routeRail').innerHTML=['good','miss','skip'].map((c,i)=>'<i class="'+c+'" style="width:'+([ok,wrong,handoff][i]*100/count)+'%"></i>').join('');
    $('#routeLegend').innerHTML='<span>● 分对 '+ok+' 条</span><span>● 分错 '+wrong+' 条</span><span>● 转交 '+handoff+' 条</span>';
    $('#calibration').textContent=(target===100?'所有提问均取第一候选。':'用独立的 385 条校准数据确定 '+target+'% 目标接受率对应的分差阈值 '+(profile.cutoff/1e6).toFixed(4)+'，再应用于测试集。')+' 实际有 '+yes+' 条采用第一候选，其中 '+profile.refund_fp+' 条误分至申请退款队列。';
    $('#bankTable').innerHTML=table(['方法','Top 1','Top 3','宏平均 F1','接受率','已接准确率','分错 / 转交','P50 / P95 (ms)'],rows.map((row,i)=>{
      const m=row.metrics,p=m.profiles[level],lat=timing[row.method]?.metrics;
      return ['<button data-queue="'+i+'">'+name(row)+'</button>',pct(m.top1,count),pct(m.top3,count),m.macro_f1.toFixed(3),pct(p.accepted,count),pct(p.correct,p.accepted),(p.accepted-p.correct)+' / '+(count-p.accepted),lat?lat.p50_ms.toFixed(1)+' / '+lat.p95_ms.toFixed(1):'—']
    }));
    all('[data-queue]').forEach((b,i)=>{b.closest('tr').classList.toggle('chosen',i===+selector.value);b.onclick=()=>{selector.value=String(i);draw()}});
    const category=+group.value;
    const relevant=run.ranked.flatMap((r,i)=>truth[i]===category?[{i,r}]:[]);
    const shown=relevant.filter(({r})=>r[3]>=profile.cutoff);
    const right=shown.filter(({r})=>r[0]===category);
    const falsePositive=run.ranked.filter((r,i)=>r[3]>=profile.cutoff&&r[0]===category&&truth[i]!==category).length;
    $('#queueText').textContent='这一类共有 '+relevant.length+' 条，分对 '+right.length+' 条，分错 '+(shown.length-right.length)+' 条，转交 '+(relevant.length-shown.length)+' 条。其他类别还有 '+falsePositive+' 条误分到这里。';
    const kind=r=>r[3]<profile.cutoff?1:r[0]===category?2:0;
    $('#queueRows').innerHTML=table(['原行号','分流结果','首选','候选 2','候选 3','分差'],relevant.sort((a,b)=>kind(a.r)-kind(b.r)||a.i-b.i).map(({i,r})=>[
      '#'+(i+1),kind(r)===1?'<span class="pill review">转人工</span>':badge(kind(r)===2?'一致':'误分',kind(r)===2),...r.slice(0,3).map(v=>esc(names[v])),(r[3]/1e6).toFixed(4)
    ]));
    $('#trained').textContent='官方训练集 10,003 条。每类各留 5 条调参、5 条校准。当前用 '+regime.fit_rows.toLocaleString('en-US')+' 条拟合，种子 '+regime.seed+'。少样本指拟合用量，另用 770 条做验证与校准。两个编码器只做一次前向计算，接 8 位线性分类头。';
  }
  data.onchange=selector.onchange=group.onchange=draw;draw();
}
if(routing)routingPanel();
$('#loading').hidden=true;
}
unpackReport().then(startLab).catch(error=>{
  $('#loading').textContent='本地报告读取失败。请用新版 Edge、Chrome、Firefox 或 Safari 打开完整 HTML 文件。';
  console.error(error);
});
