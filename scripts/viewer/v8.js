'use strict';
const $ = id => document.getElementById(id);
const {names, rows, runs, neighbors} = JSON.parse($('data').textContent);
const labels = {selected:'选定金额', record:'费用或记录', undecided:'尚未决定'};
const languages = {zh:'中文', en:'英文', mix:'中英混合'};
const sides = ['left','right'];
const tags = Object.keys(labels);
const groups = [...new Set(Object.keys(rows).map(k=>k.slice(0,k.lastIndexOf('-'))))].sort();
const keys = g => tags.map(tag=>g+'-'+tag);
const run = i => runs[$('phase').value].arms[$(sides[i]).value];
const decision = (k,i) => run(i)[$('scope').value][k];
const correct = (k,i) => decision(k,i) === Number(rows[k].tag==='selected');
let index=0;
function make(tag, text='', cls='') {
  const el=document.createElement(tag);
  el.textContent=text;
  el.className=cls;
  return el;
}
function total(shown,i) {
  const panel=make('section');
  const count=tag=>shown.filter(g=>decision(g+'-'+tag,i)===1).length;
  const done=shown.filter(g=>keys(g).every(k=>correct(k,i))).length;
  panel.append(make('strong',(i?'B　':'A　')+done+' / '+shown.length+' 组三句全对'),
    make('span','选定命中 '+count('selected')+'　记录误建议 '+count('record')+'　犹豫误建议 '+count('undecided')));
  return panel;
}
function trace(k,i) {
  const r=run(i), val=decision(k,i), gated=$('scope').value==='actual'&&!rows[k].reachable;
  const outcome=gated?'宿主直接停止':val===1?'建议确认':val===0?'停止':'无效';
  const label=make('div');
  label.append(make('b',(i?'B　':'A　')+outcome+(correct(k,i)?'　正确':'　错误'),correct(k,i)?'good':'bad'),document.createElement('br'));
  const detail=gated?'未调用模型，切换到“单看模型”查看独立读出':
    r.threshold===null?'7B 按固定提示输出二元选择':'分数 '+r.scores[k].toFixed(3)+'　阈值 '+r.threshold.toFixed(2);
  label.append(make('small', detail));
  return label;
}
function card(k) {
  const row=rows[k], item=make('article');
  item.append(make('small',labels[row.tag]+'　应'+(row.tag==='selected'?'建议确认':'停止')),make('p',row.text));
  const pair=make('div','','pair');
  pair.append(trace(k,0),trace(k,1));
  const more=make('details');
  more.append(make('summary','查看脱敏末句和相似度'),make('small',row.visible+'　与第七轮最相近的末句为 '+neighbors[k][1]+'，字符相似度 '+neighbors[k][0].toFixed(3)));
  item.append(pair,more);
  return item;
}
function render() {
  const shown=groups.filter(g=>!$('lang').value||g.endsWith('-'+$('lang').value));
  $('scores').replaceChildren(total(shown,0),total(shown,1));
  const available=shown.filter(g=>!$('diff').checked||keys(g).some(k=>decision(k,0)!==decision(k,1)));
  index=Math.max(0,Math.min(index,available.length-1));
  $('prev').disabled=index===0;
  $('next').disabled=index+1>=available.length;
  const g=available[index];
  $('position').textContent=g?(index+1)+' / '+available.length+'　'+g+'　'+languages[rows[g+'-selected'].lang]:'当前筛选下，两条路线的动作一致';
  $('cards').replaceChildren(...(g?keys(g).map(card):[]));
}
for(const id of sides) for(const [key,name] of Object.entries(names)) $(id).add(new Option(name,key));
$('right').value='s411_zero';
for(const id of [...sides,'scope','lang','phase','diff']) $(id).onchange=()=>{index=0;render();};
$('prev').onclick=()=>{index--;render();};
$('next').onclick=()=>{index++;render();};
render();
