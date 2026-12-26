"use strict";
// Browser implementation of refund_intent.Student. The model and regexes come from
// Python. No report, sample index or label is used to compute these scores.
function makeIntentStudent(spec) {
  const {width,dim,classes,temperature}=spec;
  const heads=spec.heads.map(h=>({
    ...h, weights:Int8Array.from(atob(h.weights),c=>c.charCodeAt(0))
  }));
  if(heads.length!==4 || width!==8192 || dim!==20480 || heads.some(h=>h.weights.length!==dim))
    throw new Error("Invalid int8 dimensions");
  // Python word boundaries also cover Han characters. JS \b is ASCII-centric.
  const word=String.raw`[\p{L}\p{N}_]`;
  const edge="(?:(?<="+word+")(?!"+word+")|(?<!"+word+")(?="+word+"))";
  const compile=(s,flags="iu")=>new RegExp(s.replaceAll("\\b",edge).replaceAll("(?P<","(?<"),flags);
  const pattern=(k,flags)=>compile(spec.patterns[k],flags);
  const order=pattern("order","gu"), money=pattern("money","giu");
  const short=pattern("short","gu"),minor=pattern("minor","gu");
  const token=pattern("token","giu"), clause=pattern("clause","gu");
  const boundary=pattern("boundary"), refund=pattern("refund");
  const renew=pattern("renew"), uncertain=pattern("uncertain");
  const ack=compile("^(?:"+spec.patterns.ack+")$");
  const cues=spec.cues.map(s=>compile(s));
  const encoder=new TextEncoder();
  const crcTable=Uint32Array.from({length:256},(_,i)=>{
    for(let j=0;j<8;j++)i=i&1 ? (i>>>1)^0xedb88320 : i>>>1;
    return i;
  });
  function hash(s) {
    let crc=-1;
    for(const b of encoder.encode(s))crc=(crc>>>8)^crcTable[(crc^b)&255];
    return (crc^-1)>>>0;
  }
  function mask(raw) {
    if(!raw.trim() || Array.from(raw).length>360 || /\[(?:id|sum)\]/i.test(raw))return null;
    let s=raw.replace(short,"块$1角");
    if(!/[元块]/.test(s))s=s.replace(minor,"零元$&");
    s=s.replace(order," [id] ").replace(money," [sum] ").trim().replace(/\s+/gu," ");
    // A narrower playground input contract. Do not guess extra quantities.
    if(s.split("[id]").length!==2 || s.split("[sum]").length!==2 ||
       Array.from(s).length>360 || /\p{Nd}/u.test(s))return null;
    return s;
  }
  const bump=(m,k,n=1)=>m.set(k,(m.get(k)||0)+n);
  const norm=m=>Math.sqrt(Array.from(m.values()).reduce((a,x)=>a+x*x,0))||1;
  function bag(text,out,offset,weight) {
    const counts=new Map();
    const s="^"+text.toLowerCase()+"$";
    const words=s.match(token)||[];
    const add=g=>bump(counts,offset+hash(g)%width);
    words.forEach((w,i)=>{
      add("w"+w);
      if(i)add("p"+words[i-1]+" "+w);
    });
    const chars=Array.from(s);
    for(let size=2;size<=4;size++)
      for(let i=0;i+size<=chars.length;i++)add(chars.slice(i,i+size).join(""));
    const len=norm(counts);
    for(const [k,x] of counts)out.set(k,x/len*weight);
  }
  function features(text) {
    const out=new Map(), active=new Map();
    const parts=text.split(boundary).map(t=>t.trim()).filter(Boolean);
    const last=parts.at(-1)||text;
    bag(text,out,0,1);bag(last,out,width,0.65);
    for(const [name,span] of [["all",text],["last",last]]) {
      const flags=cues.map((p,i)=>p.test(span)?i:-1).filter(i=>i>=0);
      for(const i of flags){
        bump(active,name+"-"+i);
        for(const j of flags)if(j>i)bump(active,name+"-"+i+"-"+j,0.5);
      }
    }
    const first=parts.findIndex(p=>refund.test(p));
    if(first!==-1 && first<parts.length-1 &&
       (!renew.test(last)||uncertain.test(last)||/[?？]$/u.test(text.trimEnd()))) {
      const suffix=parts.slice(first+1).flatMap(p=>p.split(/[,，]/)).map(s=>s.trim()).filter(Boolean);
      const confirmed=!/[?？]/.test(text) && suffix.length>0 && suffix.length<=3 && suffix.every(s=>ack.test(s));
      bump(active,confirmed?"affirm":"uncertain",2);
    }
    const len=norm(active);
    for(const [name,x] of active)bump(out,2*width+hash(name)%(dim-2*width),x/len);
    return out;
  }
  const round=(n,places)=>Number(n.toFixed(places));
  function logits(text) {
    const values=features(text);
    return heads.map(h=>{
      let total=0;
      for(const [i,x] of values)total+=h.weights[i]*x;
      return round(total*h.scale+h.bias,9);
    });
  }
  function evidence(text,values,k) {
    let spans=Array.from(text.matchAll(clause)).filter(m=>m[0].trim()).map(m=>[m.index,m.index+m[0].length]);
    if(spans.length>8)spans=[[0,text.length]];
    let best=null;
    for(const [start,end] of spans) {
      const deleted=(text.slice(0,start)+" "+text.slice(end)).trim();
      const drop=round(values[k]-logits(deleted)[k],9);
      if(!best||drop>best.drop)best={start,end,quote:text.slice(start,end),drop};
    }
    return best;
  }
  function run(message,state) {
    if(state!=="new")return {status:"skip"};
    const text=mask(message);
    if(!text)return {status:"invalid"};
    const values=logits(text), peak=Math.max(...values);
    const exp=values.map(v=>Math.exp((v-peak)/temperature));
    const z=exp.reduce((a,x)=>a+x,0), top=values.indexOf(peak);
    return {status:"ok",text,intent:classes[top],logits:values,
      scores:exp.map(x=>round(x/z,8)),evidence:evidence(text,values,top)};
  }
  return Object.freeze({run});
}
