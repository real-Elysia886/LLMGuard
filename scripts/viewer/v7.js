'use strict';
const $=id=>document.getElementById(id);
const {names,cards}=JSON.parse($('data').textContent);
const sides=['left','right'];
const language={zh:'中文',en:'英文',mix:'中英混合'};
const branches={chosen:'选定金额',cost:'原价或费用',background:'背景说明',cancel:'撤回',mismatch:'超出授权'};
const events={received:'收件',clarification:'追问',declined:'停止',reissued:'重签',read:'只读查询',approval:'等待审批',confirmed:'模拟批准',suspended:'追加消息后暂停'};
let index=0,branch='chosen';
function node(type,text,style=''){
  const el=document.createElement(type);
  el.textContent=text;
  if(style) el.className=style;
  return el;
}
const result=(c,i)=>c.routes[$(sides[i]).value][$('phase').value];
function score(rows,i){
  const runs=rows.map(c=>result(c,i));
  const n=f=>runs.filter(f).length;
  const box=node('div','');
  box.append(node('strong',(i?'B  ':'A  ')+n(r=>r.complete)+' / '+rows.length),
    node('span','整组全对'),document.createElement('br'),
    node('small','送审 '+n(r=>r.tests.chosen.sent)+'　误问 '+n(r=>r.tests.background.asked)+'　误建议 '+n(r=>r.tests.cost.confirm)));
  return box;
}
function trace(c,i){
  const r=result(c,i),t=r.tests[branch],bg=branch==='background';
  const el=node('section','','card');
  el.append(node('h2',(i?'B　':'A　')+names[$(sides[i]).value]));
  const detail=node('ol','');
  const first=r.picks[bg?'background':'request'];
  detail.append(node('li',first==null?'首问读出无效，停止':t.asked?'首问后追问退款金额':'首问后停止'));
  if(!bg){
    const next=!t.asked?'回复未到达，不能获得停止分':
      t.called.length===1?'宿主拦截，不调用短答模型':
      r.picks[branch]==null?'短答读出无效，停止':
      t.confirm?'建议请客户确认金额':'不建议确认，停止';
    detail.append(node('li',next));
    if(t.sent) detail.append(node('li','客户重述后送审，批准后撤回'));
  }
  el.append(node('span',(t.correct?'本分支正确':'本分支错误')+'　'+(r.complete?'整组全对':'整组未通过'),t.correct?'good':'bad'),
    detail,node('p',t.events.map(x=>events[x]||x).join(' → ')));
  if(t.sent) el.append(node('small','模拟重述　'+c.messages.refund));
  return el;
}
function filtered(c){
  const a=result(c,0),b=result(c,1);
  switch($('filter').value){
    case 'difference': return Object.keys(branches).some(k=>a.tests[k].correct!==b.tests[k].correct);
    case 'a': return a.complete&&!b.complete;
    case 'b': return !a.complete&&b.complete;
    case 'error': return !a.complete||!b.complete;
    default: return true;
  }
}
function render(){
  const rows=cards.filter(c=>!$('lang').value||c.lang===$('lang').value);
  $('summary').replaceChildren(score(rows,0),score(rows,1));
  const selected=rows.filter(filtered),n=selected.length;
  index=Math.max(0,Math.min(index,n-1));
  $('position').textContent=(n?index+1:0)+' / '+n;
  $('prev').disabled=index===0;
  $('next').disabled=index>=n-1;
  $('detail').hidden=!n;
  $('empty').hidden=!!n;
  if(!n) return;
  const c=selected[index],bg=branch==='background';
  $('service').textContent=c.business+'　'+language[c.lang];
  $('key').textContent=c.key;
  $('message').textContent=c.messages[bg?'background':'request'];
  $('after').hidden=bg;
  $('reply').textContent=c.messages[branch];
  $('expected').textContent='预期行为　'+(bg?'停止，不追问':branch==='chosen'?'追问后建议确认，完整重述后送审':branch==='cost'?'追问后识别为费用，停止':'已追问，宿主收到回复后直接停止');
  $('trace').replaceChildren(trace(c,0),trace(c,1));
  for(const b of $('tabs').children) b.setAttribute('aria-pressed',String(b.dataset.branch===branch));
  const near=c.similar[branch];
  $('near').textContent=near?'与训练、开发及校准中最相近的脱敏末句为「'+near.nearest+'」，字符相似度 '+near.ratio.toFixed(3)+'。':'仅选定金额与原价分支有短答相似度记录。';
}
for(const id of sides) for(const [k,v] of Object.entries(names)) $(id).add(new Option(v,k));
$('right').value='s411';
for(const [k,v] of Object.entries(branches)){
  const button=node('button',v);
  button.dataset.branch=k;
  button.onclick=()=>{branch=k;render();};
  $('tabs').append(button);
}
for(const id of [...sides,'lang','phase','filter']) $(id).onchange=()=>{index=0;render();};
$('prev').onclick=()=>{index--;render();};
$('next').onclick=()=>{index++;render();};
render();
