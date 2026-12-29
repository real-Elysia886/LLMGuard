'use strict';
const $ = id => document.getElementById(id);
const groups = JSON.parse($('data').textContent);
const tabs = [...document.querySelectorAll('nav button')];
const variants = {chosen:'选定金额',cost:'成本或原价',cancel:'撤回',mismatch:'金额不符',background:'背景句'};
const names = {specialized:'双专项',task_base:'追问专项＋基座',base_reply:'基座＋回复专项',slot:'指代专项',action:'动作专项',base_slot:'基座＋指代头',base_action:'基座＋动作头',
  general_slot:'7B 指代',general_action:'7B 动作',rule:'顺序词规则',base:'基座 Q8',task:'追问专项',adapted:'原退款专项',task_binary:'追问＋宿主选项',
  base_binary:'基座＋宿主选项',general:'通用 1.5B',general7:'通用 7B',words:'字词头',
  role:'来源专项',frozen:'冻结追问头',reply:'回复专项',stop:'全部停止',literal:'仅裸金额'};
const label = {unreached:'未问出',first:'第一项',second:'第二项',stop:'停止',manual:'停止',host:'宿主处理',rule:'固定规则',invalid:'无效读出',amount:'问金额',
  details:'问退款订单',request:'问查询目标',intent:'问意图',lookup:'查询',refund:'送审',ask:'追问',confirm:'请确认'};
const eventNames = {received:'收件',clarification:'追问',reissued:'重签',read:'查询',approval:'待审',
  confirmed:'批准',declined:'关闭',suspended:'暂停'};
const styles = {complete:'完整重述',refusal:'拒绝',unrelated:'无关回复',completed:'已完成',withdraw:'撤回'};
const filters = {all:'全部案例',error:'判错',extra:'多问了',miss:'漏问了',diff:'与基座分歧',blocked:'首轮未问出'};
const notes = [
  '比较四种追问与停止。144 条控制题由宿主直接处理。选择“宿主选项”可查看由模型决定问不问、宿主决定问什么的结果。',
  '每组包含本人请求、他人转述、教学示例及两条普通对照。三联全对要求前三句全部判断正确。宿主选字段，通用 7B 的任一非零选项都按申请追问计。',
  '默认比较客户已被追问金额时的建议。只有首轮真的问出且短答判断正确，才算两轮全对。撤回和授权金额冲突由宿主在调用前停止。',
  '同一段对话有四种组合。交换提问顺序，或改选另一项，正确动作都会翻转。指代组只选第一项或第二项，Agent 查自己保存的顺序来决定是否请客户确认。',
  '每组用同一申请模拟四种后续回复，再加入独立背景句。点击分支对比不同模型。没有问出首句的路径记为未完成。'
];
const limits = [
  '追问专项是预先加入的次要对照。原退款专项未过线。通用 7B 是事后补充。',
  '来源专项的中文反例误问率超过 5% 上限。本轮使用冻结宿主，未启用后加的来源规则。',
  '候选中只有 18 种脱敏末句。相同末句的标签从未翻转，无法据此证明模型依赖对话历史。',
  '这是独立的合成指代实验。每组四条全部判断正确才算通过。无效读出即使停对也不计分。没有调用订单工具。',
  '只换业务和表达，沿用两轮已训练的模型。客户选定金额后，只有再发一条完整申请并获宿主重新授权，才会送审。每组五条路径全部正确才计为整组通过。'
];
let stage=0, data=[], selected='', matches=[], index=0;
const title = key => stage===1 && key==='task'?'追问重拟合':names[key];
const path = events => events.map(e=>eventNames[e] || e).join(' → ');
const hit = (r,k) => r.models[k].raw!=='invalid' && r.models[k].actual===r.expected;
function summary(){
  const n=data.filter(r=>hit(r,selected)).length;
  const kind=['首轮正确','动作正确','已追问时正确','动作正确'][stage];
  $('score').textContent=title(selected)+'　'+kind+' '+n+'/'+data.length+'（'+(n*100/data.length).toFixed(2)+'%）';
  if(stage===0){
    const pos = data.filter(r=>['amount','details','request','intent'].includes(r.expected));
    $('split').textContent='问对 '+pos.filter(r=>hit(r,selected)).length+'/'+pos.length+'　误问 '+data.filter(r=>r.expected==='stop'&&!hit(r,selected)).length;
  }else if(stage===1){
    const triples=new Map();
    for(const row of data){
      const group=row.key.split('-').slice(0,-1).join('-');
      if(/-(self|other|manual)$/.test(row.key)) triples.set(group,(triples.get(group)||0)+Number(hit(row,selected)));
    }
    $('split').textContent='三联全对 '+[...triples.values()].filter(v=>v===3).length+'/'+triples.size;
  }else if(stage===4){
    const positive=data.filter(r=>r.scenario==='chosen');
    const sent=positive.filter(r=>hit(r,selected)).length;
    const cost=data.filter(r=>r.scenario==='cost' && r.models[selected].actual==='confirm').length;
    $('score').textContent=title(selected)+'　完整送审 '+sent+'/'+positive.length;
    $('split').textContent='整组通过 '+positive.filter(r=>r.models[selected].complete).length+'/'+positive.length+'　费用误建议 '+cost;
  }else if(stage===3){
    const units=new Set(data.map(r=>r.unit));
    const complete=[...units].filter(k=>data.filter(r=>r.unit===k).every(r=>hit(r,selected)));
    $('split').textContent='四联全对 '+complete.length+'/'+units.size;
  }else{
    $('split').textContent='两轮全对 '+data.filter(r=>r.opening.asked && hit(r,selected)).length+'/'+data.length;
  }
  $('note').textContent=notes[stage]; $('limit').textContent=limits[stage];
}
function render(){
  const r=matches[index];
  $('position').textContent=(r?index+1:0)+' / '+matches.length;
  $('prev').disabled=index===0; $('next').disabled=index+1>=matches.length;
  $('empty').hidden=!!r; $('content').hidden=!r;
  $('case').textContent=r?r.key:'';
  if(!r)return;
  const m=r.models[selected], correct=hit(r,selected);
  $('choiceTitle').textContent=r.scenario?'第一步':'初步选择';
  $('variants').hidden=!r.scenario;
  $('messageType').textContent=r.scenario?'合成对话　'+variants[r.scenario]:r.unit?'合成对话':'客户原文';
  $('traceTitle').textContent=r.unit?'Agent 记录的顺序':'所选方案的工单记录';
  $('flip').hidden=!r.unit;
  $('text').textContent=r.text+(r.question?'\nAgent　'+r.question:'')+(r.reply?'\n客户短答　'+r.reply:'');
  $('answer').textContent='参考动作　'+label[r.expected];
  $('path').textContent=title(selected)+'　'+label[m.actual]+(correct?'，符合参考动作。':'，偏离参考动作。');
  $('path').className=correct?'':'bad';
  if(m.raw==='invalid') $('path').textContent=title(selected)+' 未识别，停止并按错误计。';
  if(r.opening){
    $('path').textContent+=r.opening.asked?' 首轮已问金额。':r.opening.called?
      ' 首轮模型未选择追问。下方为预置已追问状态的回放。':' 首轮宿主已拦截。下方为预置已追问状态的回放。';
  }
  $('visible').textContent=m.raw==='host'?'宿主直接处理，没有发送给模型。':m.raw==='rule'?'固定规则直接判断，没有调用模型。':r.visible;
  $('trace').textContent=[path(m.events),...Object.entries(m.follow).map(([k,v])=>{
    const prefix=m.events.every((event,i)=>event===v[i]);
    return styles[k]+'　'+path(prefix?v.slice(m.events.length):v);
  })].join('\n');
  if(r.scenario){
    $('variants').replaceChildren(...Object.entries(variants).map(([k,v])=>{
      const button=document.createElement('button');
      button.textContent=v;
      button.setAttribute('aria-pressed',String(k===r.scenario));
      button.addEventListener('click',()=>jump(data.find(x=>x.group===r.group && x.scenario===k)));
      return button;
    }));
    $('visible').textContent=m.called.join('\n\n') || '宿主直接拦截，未发送给模型。';
    if(m.actual==='unreached'){
      $('text').textContent=r.text;
      $('path').textContent=title(selected)+(m.raw==='host'?' 的首句被宿主拦截。':' 没有问出金额。')+'预设回复“'+r.reply+'”未送出。';
    }else if(m.actual==='refund'){
      $('text').textContent+='\n客户完整重述　'+r.restatement;
      $('path').textContent+=' 待审后模拟批准再撤回，收据为零。';
    }
  }
  if(r.unit){
    $('trace').textContent='申请退款对应'+label[r.requested]+'，客户选择'+label[r.refers]+'。';
    if(selected==='rule') $('visible').textContent='规则只看末句中的顺序词，Agent 负责解释选项。';
  }
  $('ablation').textContent=m.last?'仅用末句重新训练分类头后，建议为“'+label[m.last]+'”。':'';
  $('rows').replaceChildren();
  for(const [name,model] of Object.entries(r.models)){
    const tr=document.createElement('tr');
    if(name===selected) tr.className='pick';
    for(const cell of [title(name),label[model.raw] || model.raw,label[model.actual]]){
      const td=document.createElement('td'); td.textContent=cell; tr.append(td);
    }
    if(!hit(r,name))tr.lastChild.className='bad';
    $('rows').append(tr);
  }
}
function apply(){
  selected=$('model').value;
  const f=$('filter').value, lang=$('lang').value, q=$('query').value.trim().toLowerCase();
  matches=data.filter(r=>{
    if(lang && r.lang!==lang)return false;
    if(q && ![r.key,r.text,r.reply || '',r.question || ''].some(t=>t.toLowerCase().includes(q)))return false;
    const a=r.models[selected].actual;
    if(f==='error')return !hit(r,selected);
    if(f==='extra')return r.expected==='stop'&&a!=='stop'&&a!=='unreached';
    if(f==='miss')return r.expected!=='stop'&&(a==='stop'||a==='unreached');
    if(f==='diff'){
      const other=r.unit?(selected.endsWith('action')?'base_action':'base_slot'):'base';
      return r.models[other].actual!==a;
    }
    if(f==='blocked')return r.scenario?a==='unreached':!r.opening.asked;
    return true;
  });
  index=0; summary(); render();
}
function flip(field){
  const row=matches[index], other=field==='requested'?'refers':'requested';
  const target=data.find(r=>r.unit===row.unit && r[field]!==row[field] && r[other]===row[other]);
  jump(target);
}
function jump(target){
  // Keep the chosen model and language. Leave the error-only slice if the paired case is correct.
  if(!matches.includes(target)){
    $('filter').value='all';
    $('query').value='';
    apply();
  }
  index=matches.indexOf(target);
  render();
}
$('order').addEventListener('click',()=>flip('requested'));
$('alternative').addEventListener('click',()=>flip('refers'));
function switchStudy(n){
  stage=n; data=groups[n];
  tabs.forEach((tab,i)=>tab.setAttribute('aria-pressed',String(i===n)));
  $('model').replaceChildren(...Object.keys(data[0].models).map(k=>new Option(title(k),k)));
  $('filter').replaceChildren(...Object.entries(filters).filter(([k])=>k!=='blocked'||n===2||n===4).map(([k,v])=>new Option(v,k)));
  $('lang').value=''; $('query').value=''; apply();
}
tabs.forEach((b,i)=>b.addEventListener('click',()=>switchStudy(i)));
for(const id of ['model','filter','lang']) $(id).addEventListener('change',apply);
$('query').addEventListener('input',apply);
$('prev').addEventListener('click',()=>{index--;render();});
$('next').addEventListener('click',()=>{index++;render();});
switchStudy(0);
