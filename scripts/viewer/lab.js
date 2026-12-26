'use strict';
const byId = id => document.getElementById(id);
const db = JSON.parse(byId('payload').textContent);
const names = { q8:'原 Q8', cautious:'保守策略', student:'仅换学生', ending:'仅改末句', combined:'组合策略' };
const paths = { host:'宿主', student:'学生筛选', manual:'转人工', q8:'Q8 复核' };
const intent = ['直接请求','追加确认','撤回','其他意图'];
const colors = {host:'#87a0ab',student:'#2c7561',manual:'#d58b43',q8:'#6f63aa'};
const picked = (a,b) => String(a === b);
const num = x => x.toFixed(3);
const rows = db.rows;
let active = 'combined', current = rows.find(r => r.key==='SNZ001-1');
let missIndex = -1;
const group = () => rows.filter(r => r.split===current.split);
const peers = () => group().filter(r => r.lang===current.lang && r.key.endsWith('-0'));
const setRow = id => { current=rows.find(r => r.key===id); draw(); };
const sum = (s, key) => db.totals[s][key];

function dashboard(){
  const split=current.split;
  const t=sum(split,active), base=sum(split,'cautious');
  byId('count').textContent=names[active]+' · '+t.n+' 条';
  byId('metrics').innerHTML=[
    ['识别退款',t.correct+'<small> / '+t.positive+'</small>'],
    ['错误提议',t.wrong],['Q8 调用', t.calls],
    ['端到端 P95',Math.round(t.latency.p95_ms)+'<small> ms</small>']
  ].map(([k,v])=>'<div><b class="'+(k==='错误提议' && v?'alarm':'')+'">'+v+'</b>'+k+'</div>').join('');
  for(const m of db.modes){
    const s=sum(split,m);
    const btn=byId('row-'+m);
    btn.setAttribute('aria-pressed',picked(m,active));
    btn.innerHTML='<span>'+names[m]+'</span><span>'+(s.correct*100/s.positive).toFixed(1)+'%<span class="track"><i style="width:'+(s.correct*100/s.positive)+'%"></i></span></span>'+
      '<span class="'+(s.wrong?'alarm':'')+'">'+s.wrong+'</span><span>'+s.calls+'</span><span>'+Math.round(s.latency.p95_ms)+' ms</span>';
  }
  const diff=(n,word)=>n===0?word+'不变':word+(n>0?'增加 ':'减少 ')+Math.abs(n);
  const change=(t.correct-base.correct)*100/t.positive;
  byId('comparison').innerHTML=active==='cautious'
    ? '基准策略将退款请求后的含混补充转人工。该分区转人工 '+(t.paths.manual||0)+' 条，其中有效退款计入漏提。'
    : '相较保守策略，<strong>召回率'+(change===0?'不变':(change>0?'提高 ':'降低 ')+Math.abs(change).toFixed(1)+' 个百分点')+'</strong>，'+diff(t.calls-base.calls,'调用次数')+'。'+(t.reviewed?'实际调用 Q8 的请求 P95 为 '+t.reviewed.p95_ms.toFixed(1)+' ms。':'本组未调用 Q8。');
  const missed=group().filter(r=>r.gold&&!r.trace[active].keep);
  document.querySelector('[data-id="miss"]').disabled=!missed.length;
  byId('missN').textContent=missed.length+' 笔漏提';
  byId('loss').replaceChildren();
  for(const [path,name] of Object.entries(paths)){
    const cases=missed.filter(r=>r.trace[active].path===path);
    const n=cases.length;
    if(n){
      const bar=document.createElement('span');
      bar.style.flex=n;bar.style.background=colors[path];bar.title=name+' '+n;
      byId('loss').append(bar);
    }
    const label=byId('loss-'+path);
    label.disabled=!n;
    label.setAttribute('aria-pressed',picked(cases.includes(current),true));
    label.innerHTML='<i style="background:'+colors[path]+'"></i>'+name+' '+n;
    label.onclick=()=>{
      if(!n)return;
      const next=(cases.indexOf(current)+1)%n;
      setRow(cases[next].key);
      if(matchMedia('(max-width:890px)').matches)byId('key').scrollIntoView({block:'center'});
    };
  }
}

function example(){
  const list=peers();
  const index=list.findIndex(r=>r.order===current.order);
  byId('position').textContent='第 '+(index+1)+' / '+list.length+' 组';
  byId('lang').value=current.lang;
  const orders=byId('orders');
  orders.replaceChildren(...list.map(r=>new Option(r.order+'　'+r.message.replace(r.order,'…').trim().slice(0,16)+'…',r.order)));
  orders.value=current.order;
  byId('key').textContent=current.key;
  byId('truth').textContent='标注 · '+(current.gold?'应保留退款':'不应提议');
  const message=byId('text'), body=list[index].message;
  message.textContent='';
  if(current.message.startsWith(body)&&current.message!==body){
    message.append(body);
    const mark=document.createElement('mark');
    mark.textContent=current.message.slice(body.length);message.append(mark);
  }else{message.textContent=current.message;}
  byId('masked').textContent=current.masked;
  document.querySelectorAll('[data-id]').forEach(b=>b.setAttribute('aria-pressed',picked(b.dataset.id,current.key)));
  document.querySelectorAll('[data-s]').forEach(b=>b.setAttribute('aria-pressed',picked(b.dataset.s,current.split)));
  document.querySelectorAll('[data-v]').forEach(b=>b.setAttribute('aria-pressed',picked(b.dataset.v,current.key.slice(-1))));
  for(const mode of db.modes){
    const row=current.trace[mode],ok=current.gold===row.keep;
    const b=byId('case-'+mode);
    b.setAttribute('aria-pressed',picked(mode,active));
    const outcome=ok?(row.keep?'保留':'未提议'):(row.keep?'误提':'漏提');
    b.innerHTML='<span>'+names[mode]+'</span><span>'+paths[row.path]+'</span><span class="'+(ok?'':'alarm')+'">'+outcome+'</span><span>'+row.ms.toFixed(1)+' ms</span>';
  }
  const row=current.trace[active], cuts=db.thresholds[Number(['student','combined'].includes(active))];
  const notes=[];
  if(row.student!==undefined)notes.push('学生分数 '+num(row.student)+(row.student>=cuts.student?' ≥ ':' < ')+num(cuts.student));
  if(row.teacher!==undefined)notes.push('Q8 分数 '+num(row.teacher)+(row.teacher>=cuts.teacher?' ≥ ':' < ')+num(cuts.teacher));
  if(row.path==='manual')notes.push('追加语句需要人工确认');
  if(row.path==='host')notes.push('宿主规则直接处理');
  if(!row.calls)notes.push('未调用 Q8');
  byId('trace').innerHTML='<b>'+names[active]+'</b>　'+notes.join('，')+'。';
}
for(const path of Object.keys(paths)){
  const button=document.createElement('button');
  button.id='loss-'+path;
  byId('legend').append(button);
}
function draw(){ dashboard();example(); }
function choose(mode){ active=mode;missIndex=-1;draw(); }
function move(step){
  const list=peers();
  const index=list.findIndex(r=>r.order===current.order);
  setRow(list[(index+list.length+step)%list.length].order+current.key.slice(-2));
}
byId('matrix').innerHTML='<div><span>选择策略</span><span>召回率</span><span>误提</span><span>调用</span><span>P95</span></div>';
byId('decisions').innerHTML='<div class="decLabels"><span>策略</span><span>决定环节</span><span>结果</span><span>耗时</span></div>';
for(const m of db.modes){
  for(const [parent,prefix] of [['matrix','row-'],['decisions','case-']]){
    const b=document.createElement('button');
    b.id=prefix+m;
    if(parent==='decisions')b.className='decision';
    b.onclick=()=>choose(m);
    byId(parent).append(b);
  }
}
intent.forEach((name,i)=>{
  const b=document.createElement('button');b.dataset.v=i;b.textContent=name;
  b.onclick=()=>setRow(current.order+'-'+i);byId('variants').append(b);
});
byId('lang').onchange=e=>{
  const i=peers().findIndex(r=>r.order===current.order);
  setRow(group().filter(r=>r.lang===e.target.value&&r.key.endsWith(current.key.slice(-2)))[i].key);
};
byId('orders').onchange=e=>setRow(e.target.value+current.key.slice(-2));
byId('prev').onclick=()=>move(-1);
byId('next').onclick=()=>move(1);
document.querySelectorAll('[data-s]').forEach(b=>b.onclick=()=>{
  if(b.dataset.s===current.split)return;
  missIndex=-1;
  setRow(rows.find(r=>r.split===b.dataset.s&&r.lang===current.lang&&r.key.endsWith(current.key.slice(-2))).key);
});
document.querySelectorAll('[data-id]').forEach(b=>b.onclick=()=>{
  if(b.dataset.id!=='miss'){missIndex=-1;active='combined';setRow(b.dataset.id);return;}
  const missed=group().filter(r=>r.gold&&!r.trace[active].keep);
  missIndex=(missIndex+1)%missed.length;setRow(missed[missIndex].key);
});
const delta=(db.ci.delta*100).toFixed(1);
const bounds=db.ci.ci95.map(x=>(x*100).toFixed(1)).join(' 到 ');
const gain=sum('context','combined').correct-sum('context','cautious').correct;
byId('method').textContent='常规测试中组合策略比保守策略多识别 '+gain+' 笔，召回提升 '+delta+' 个百分点。按双语场景重采样的 95% 区间为 '+bounds+' 个百分点。分数不是概率。';
byId('timing').textContent='P95 含筛选、转人工判断和按需编码，不含人工等待和模型冷启动。该次服务启动约 '+(db.ready/1000).toFixed(2)+' 秒，服务进程峰值 '+db.memory+' MiB。';
byId('digest').textContent='SHA-256　'+db.digest.slice(0,14)+'…';
draw();
