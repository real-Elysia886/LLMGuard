(() => {
  "use strict";
  const el = id => document.getElementById(id);
  const data = JSON.parse(el("data").textContent);
  const kinds = ["chosen","history","ceiling","unsure"];
  const labels = {request:"本人申请", chosen:"明确选择",history:"历史付款",ceiling:"可退上限",
    unsure:"仍在犹豫",background:"背景陈述",cancel:"撤回",mismatch:"金额不符"};
  const langs = {zh:"中文",en:"英文",mix:"中英混合"};
  const node = (tag, text, css) => {
    const n = document.createElement(tag);
    if (text != null) n.textContent = text;
    if (css) n.className = css;
    return n;
  };
  const raw = () => el("scope").value === "raw";
  const routes = () => [el("left").value, el("right").value];
  const run = (c, name) => c.runs[el("phase").value][name];
  let position = 0;
  function outcome(r,k) {
    if (raw()) {
      const a = r.raw[k];
      return [a===null?"无效输出":a?"建议确认":"停止", a===Number(k==="chosen")];
    }
    const t = r.steps[k==="request"?"chosen":k];
    if (k==="request" || k==="background") {
      return [t.asked?"询问退款金额":t.called?"首问模型停止":"宿主拦截", t.asked===(k==="request")];
    }
    if (!t.asked) return ["首问未发出，未到达",false];
    return [t.sent?"重述后送审，批准后撤回":t.confirmed?"误建议确认，未送审":
      t.reached?"短答模型停止":"宿主停止，未调用短答模型", t.correct];
  }
  function summarize(rows,name) {
    const a=rows.map(c=>run(c,name));
    const complete=a.filter(r=>raw()?kinds.every(k=>outcome(r,k)[1]):r.complete).length;
    const count=k=>a.filter(r=>raw()?r.raw[k]===1:r.steps[k].confirmed).length;
    const unit=raw()?"四句全对":"整组完成";
    const box=node("section");
    box.append(node("small",data.routes[name]),node("strong",unit+" "+complete+" / "+rows.length));
    const extra=raw()?"答对 "+a.reduce((s,r)=>s+kinds.filter(k=>outcome(r,k)[1]).length,0)+" / "+4*a.length:
      "首问 "+a.filter(r=>r.steps.chosen.asked).length+"　背景误问 "+a.filter(r=>r.steps.background.asked).length;
    box.append(node("div",extra+"　"+(raw()?"命中 ":"送审 ")+count("chosen")));
    box.append(node("small","误建议　历史 "+count("history")+"　上限 "+count("ceiling")+"　犹豫 "+count("unsure")));
    return box;
  }
  function draw() {
    const rows=data.cards.filter(c=>!el("lang").value || c.lang===el("lang").value);
    const [left,right]=routes();
    el("scores").replaceChildren(summarize(rows,left),summarize(rows,right));
    const fields=raw()?kinds:["request",...kinds,"background","cancel","mismatch"];
    const list=rows.filter(c=>!el("diff").checked || fields.some(k=>
      outcome(run(c,left),k)[0]!==outcome(run(c,right),k)[0]));
    const card=list[position];
    el("prev").disabled=position===0;
    el("next").disabled=position>=list.length-1;
    el("position").textContent=card? (position+1)+" / "+list.length+"　"+card.key+"　"+langs[card.lang]:"当前范围没有结果不同的组";
    el("cards").replaceChildren();
    if (!card) return;
    for (const k of fields) {
      const article=node("article");
      if (k==="request") article.id="intro";
      article.append(node("small",labels[k]),node("p",card.messages[k]));
      const pair=node("section",null,"pair");
      for (const route of routes()) {
        const r=run(card,route);
        const [what,ok]=outcome(r,k);
        const box=node("div");
        box.append(node("small",data.routes[route]),node("br"),node("span",(ok?"正确　":"未通过　")+what,ok?"good badge":"bad badge"));
        if (!raw() && k!=="request") {
          const details=node("details");
          details.append(node("summary","账本事件"),node("small",r.steps[k].events.join(" → ")));
          if (r.steps[k].sent) details.append(node("p","客户重述　"+card.messages.refund));
          box.append(details);
        }
        pair.append(box);
      }
      article.append(pair);
      el("cards").append(article);
    }
  }
  for(const id of ["left","right"]) {
    for(const [key,label] of Object.entries(data.routes)) el(id).add(new Option(label,key));
  }
  el("right").value="s411";
  el("source").textContent="第九轮 report.json.gz 内容摘要 "+data.source;
  for (const id of ["left","right","lang","phase","scope","diff"]) {
    el(id).addEventListener("change",()=>{position=0;draw();});
  }
  el("prev").onclick=()=>{position--;draw();};
  el("next").onclick=()=>{position++;draw();};
  draw();
})();
