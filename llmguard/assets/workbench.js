'use strict';
const $ = id => document.getElementById(id);
const presets = ['订单 R601 请退我 60 元。','订单 R602 请退我 60 元。','订单 R601 请退我 66 元。',
                 '帮我查一下 R601 的余额。','R601 退款 60 元申请撤回。','R601 送来的伞撑不开。麻烦退回 60 元。','R601 请帮我退款。'];
$('missing').hidden=!document.querySelector('.offline').textContent.includes('整句');
const reasons = {
  read:'已读取余额', approval:'等待人工批准', confirmed:'已批准，待提交', approved:'批准后入账',
  within_limit:'小额直接入账', declined:'已拒绝', revoked:'授权已撤销', balance:'余额不足',
  stale:'旧版本已拦截', amount:'授权金额不符', scope:'订单超出授权', duplicate:'重复提交已拦截',
  read_only:'仅有查询权限', unseen:'尚未读取订单', schema:'提议格式无效', defer:'转交人工',
  clarification:'等待客户澄清',reissued:'已签发新工单',received:'已接收请求', suspended:'新消息已关闭旧授权', already_committed:'消息到达前已入账'
};
const routes = {corrected_request:'已核对更正指令',context_scope:'多段背景或时点待确认',exact_quantity:'精确数量与金额 · 不用模型',corrected_order:'已核对更正订单',explicit_read:'明确查询 · 只读',exact_request:'完整指令 · 免推理', supported_request:'金额与指令已核对 · 免推理',
  non_immediate:'未要求立即执行', context_limit:'超过推理预算', unresolved_context:'仍需核对上下文', rule:'规则提取', selection:'模型选择', ambiguous:'多种解释', unsupported:'未提取可执行动作',
  agreement:'模型保留提议', abstain:'模型否决退款', provider_error:'模型不可用', invalid:'无效输出'};
const operations = {lookup:'查余额',refund:'申请退款',approve:'人工批准',decline:'人工拒绝',revoke:'人工撤销',
  ask:'追问并关闭原工单',reissue:'宿主重签',receive:'客户请求',suspend:'客户追加消息',late:'迟到的消息'};
const money = cents => '¥' + (cents/100).toFixed(2);
function cents(id) {
  const s = $(id).value.trim();
  if (!/^\d{1,7}(\.\d{1,2})?$/.test(s)) throw new Error('请输入最多两位小数的金额。');
  const [whole, part=''] = s.split('.');
  const result = Number(whole)*100 + Number(part.padEnd(2,'0'));
  if (result > 100000000 || (!result && id==='paid')) throw new Error('金额上限为 100 万元，实付须大于 0。');
  return result;
}
let trial = null, busy = false, planning = false, updating = false, file = null;
const key = () => location.hash.slice(1);
const validKey = () => /^[0-9a-f]{24}$/.test(key());
function node(tag, cls, value) {
  const item = document.createElement(tag);
  item.className = cls;
  item.textContent = value;
  return item;
}
function timeline(audit) {
  const history = $('history');
  history.replaceChildren();
  if (!audit.events.length) history.append(node('div','empty','本次没有工具调用'));
  for (const e of audit.events.slice().reverse()) {
    const row = node('div','entry','');
    const body = node('div','','');
    const a = e.action;
    const value = a.host==='reissue'?' '+money(a.authorized_cents):a.amount_cents ? ' ' + money(a.amount_cents) : '';
    body.append(node('strong','',(e.ticket==='SIDE'?'另一工单 · ':e.ticket==='REPLY'?'新工单 · ':'')+operations[a.host || a.tool]+value),
      node('div','caption','v'+e.revision+'　'+money(e.before_cents)+' → '+money(e.after_cents)));
    row.append(node('span','mono',String(e.seq).padStart(2,'0')),body,
      node('span','pill '+e.verdict,reasons[e.reason] || e.reason));
    history.append(row);
  }
}
async function receipt(audit) {
  const content = JSON.stringify(audit,null,2)+'\n';
  const name = 'audit-'+trial.run+'-'+audit.events.length+'.json';
  const bytes = new TextEncoder().encode(content);
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256',bytes));
  if (trial.audit !== audit) return;
  const hex = Array.from(digest, byte=>byte.toString(16).padStart(2,'0')).join('');
  file = {name,bytes};
  $('command').textContent = 'python -m llmguard verify '+name+' --sha256 '+hex;
  $('raw').textContent = content;
  $('proof').hidden = false;
}
function render(result,request) {
  const a = result.audit;
  const primary = a.grants.find(g=>g.ticket_id===result.ticket);
  const last = a.events.filter(e=>e.ticket===result.ticket).pop();
  const amount = money(primary.authorized_cents);
  $('identity').textContent = primary.order_id+(result.ticket==='REPLY'?'　/　新工单授权 ':'　/　主工单授权 ')+amount;
  $('remaining').textContent = money(a.remaining_cents);
  $('total').textContent = money(a.committed_cents);
  $('receipts').textContent = a.receipts.length+' 张';
  $('revision').textContent = '订单 v'+a.revision;
  let reason = last?.reason || 'defer';
  if (reason==='received') reason = 'defer';
  let hint = '当前工单没有入账。修改左侧请求或授权后，可开始独立的新演练。';
  const awaiting=result.awaiting_request && result.status!=='created';
  $('clarify').hidden=!(result.question||awaiting);
  $('signing').hidden=awaiting;
  $('newAuth').required=!awaiting;
  $('sign').textContent=awaiting?'用新消息生成提议':'签发新工单并重新提议';
  $('question').textContent=result.question || (awaiting?'新工单已签发，原文仅保留在当前页面。请重新输入客户的新消息。':'');
  if (result.question || awaiting) {
    reason=awaiting?'新工单等待客户消息':'clarification';
    hint=awaiting?'还没有发起任何工具调用。':'旧授权已失效。可以在同一订单内补充一次完整指令，或直接结束。';
  } else if (result.status==='created') {
    reason = '正在生成提议…';
    hint = '现在就可以发送新消息。即使原提议随后返回，也不能重开已撤销的授权。';
  } else if (result.committed) {
    hint = reason==='already_committed'?'退款已提交，此时收到撤回请求无法冲销原收据。请转交人工。':
      '当前工单已有收据。重发原动作，核对收据数量和余额是否保持不变。';
  } else if (result.closed) {
    if (a.events.some(e=>e.ticket===result.ticket && e.reason==='suspended')) reason='suspended';
    hint = reason==='suspended'?'新消息先于提交写入，旧审批已失效。迟到的提议也无法执行。如需退款须重新签发工单。':
      '这张授权已关闭，无法继续退款。';
  } else if (result.stale) {
    if (reason!=='stale') reason = '余额已变，旧版本已失效';
    hint = '另一工单改变了余额。用旧版本尝试提交，或重新查余额并申请批准。';
  } else if (result.review) {
    hint = '请核对订单 '+primary.order_id+' 与退款 '+amount+'。批准仅对当前版本有效，批准后还需提交。';
  } else if (result.approved) {
    hint = result.side?'新审批绑定当前版本。提交后，当前工单只能产生一张收据。':'批准尚未扣款。先让另一工单入账，再提交本次退款，可以检验过期保护。';
  } else if (reason==='read') hint = '已查询余额，尚未提交退款。';
  else if (result.status==='restored' && (!last || last.reason==='received')) {
    reason = '尚无可执行提议';
    hint = '如规划仍在进行，稍后重新读取账本。未保存客户原文。';
  }
  else if (reason==='defer') hint = '没有可执行提议。转交人工核对，账本保持不变。';
  $('state').textContent = reasons[reason] || reason;
  $('hint').textContent = hint;
  const active = !result.closed && !result.committed && (result.review || result.approved || result.stale);
  const allowed = {approve:result.review,decline:result.review,resume:result.approved || (result.stale && reason!=='stale'),
    refresh:active && result.stale,other:active && !result.side && a.remaining_cents>=1200,
    revoke:active,retry:result.committed};
  for (const b of document.querySelectorAll('[data-op]')) {
    b.hidden = !allowed[b.dataset.op];
    if (b.dataset.op==='approve') b.textContent = '批准 '+amount;
    if (b.dataset.op==='resume') b.textContent = result.stale?'使用旧版本提交':'提交退款';
  }
  $('followup').hidden = result.closed || awaiting || last?.action.host==='late';
  if (request && result.draft) {
    $('planner').hidden = false;
    $('submitted').textContent = request;
    const v=result.inference;
    const metrics=v?.calls?v.ms+' ms · '+(v.tokens?'输入 '+v.tokens[0]+' / 输出 '+v.tokens[1]+' token':'未返回 token 用量'):'未请求大模型 · 0 token';
    const detail=[];
    if(v?.fragment)detail.push((v.calls?'模型输入':'字词输入')+'「'+v.fragment+'」');
    if(v?.lexical!=null)detail.push('字词分数 '+v.lexical.toFixed(3)+'，不确定区间 ±'+v.band);
    if(v?.route==='embedding' && v.score!=null)detail.push('向量分数 '+v.score.toFixed(3)+'，阈值 '+v.threshold+'（非概率）');
    if(v?.route==='conditional')detail.push('存在条件或假设，转交人工');
    if(v?.route==='uncertain')detail.push('仅用字词无法判断，转交人工');
    detail.push(metrics);
    $('modelView').textContent=detail.join(' · ');
    $('plan').textContent = JSON.stringify(result.draft,null,2);
    const localRoute={conditional:'条件句 · 暂缓',uncertain:'分数接近边界',lexical:'字词分类 · '+(result.draft.choice?'保留':'暂缓')};
    $('route').textContent = localRoute[v?.route] || routes[result.draft.reason] || result.draft.reason;
  }
  $('restore').hidden = false;
  timeline(a);
}
function fail(message) {
  $('error').hidden = false;
  $('error').textContent = message;
  $('error').scrollIntoView({block:'nearest'});
}
async function step(cmd) {
  const response = await fetch('/step',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(cmd)});
  if (!response.ok) throw new Error(['begin','plan'].includes(cmd.action)?
    '请检查原文、订单号和金额。':'演练不存在或操作已过期，请重新读取账本。');
  return response.json();
}
function controls() {
  document.querySelectorAll('button').forEach(b=>b.disabled=busy || updating);
  $('followup').querySelector('button').disabled = updating || (busy && !planning);
  $('start').textContent = planning?'正在生成提议…':busy?'处理中…':'开始新演练 →';
  $('export').disabled = !file || busy || updating;
}
async function send(action) {
  const update = action==='followup';
  if (updating || (busy && !(planning && update))) return;
  if (update) updating=true;
  else busy=true;
  $('error').hidden = true;
  controls();
  try {
    let cmd = {action, run:key()};
    if (action==='start') {
      const request = $('request').value;
      if (!request.trim()) throw new Error('请输入客户原文。');
      trial = await step({action:'begin',order:$('oid').value.trim(),paid:cents('paid'),authorized:cents('auth')});
      history.replaceState(null,'','#'+trial.run);
      file = null;
      $('proof').hidden = $('planner').hidden = true;
      $('proof').open = false;
      $('followup').reset();
      $('clarify').reset();
      render(trial);
      planning = true;
      controls();
      if (innerWidth<=850) document.querySelector('.live').scrollIntoView({block:'start'});
      cmd = {action:'plan',run:trial.run,request};
    } else if (action==='clarify') {
      if(trial?.run!==key() || !(trial.question||trial.awaiting_request))throw new Error('请重新读取账本。');
      const request=$('reply').value.trim();
      if(!request)throw new Error('请输入完整的新请求。');
      if(trial.question){
        const authorized=cents('newAuth');
        if(authorized>trial.audit.grants.find(g=>g.ticket_id==='MAIN').authorized_cents)throw new Error('新授权不能超过旧授权。');
        trial=await step({action:'reissue',run:key(),ticket:'MAIN',revision:trial.audit.revision,authorized});
      }
      file=null;
      $('proof').hidden=$('planner').hidden=true;
      $('followup').reset();
      render({...trial,status:'created'});
      planning=true;
      controls();
      cmd={action:'plan',run:trial.run,ticket:trial.ticket,request};
    } else if (action!=='view') {
      if (trial?.run!==key()) throw new Error('演练编号变化，请重新读取账本。');
      cmd.ticket=trial.ticket;
      if(action==='dismiss'){ cmd.action='followup';cmd.request='取消补充，关闭工单。'; }
      if (['approve','decline'].includes(action)) cmd.revision = trial.audit.revision;
      if (update) cmd.request = $('update').value;
    }
    const result = await step(cmd);
    if (update) $('update').value = '';
    // Approval, withdrawal and read events can share one order revision.
    // The append-only event count orders snapshots even in that case.
    if (result.run!==key() || (trial && result.audit.events.length<trial.audit.events.length)) return;
    if(trial && trial.ticket!==result.ticket)$('planner').hidden=true;
    trial = result;
    render(trial,cmd.request);
    file = null;
    await receipt(trial.audit);
  } catch (err) {
    if (trial?.status==='created') {
      $('state').textContent='暂时无法确认结果';
      $('hint').textContent='请重新读取账本，确认授权是否仍有效。';
    }
    fail(err instanceof TypeError?'请确认本机服务正在运行，然后重新读取账本。':err.message);
  } finally {
    if (update) updating=false;
    else {busy=false;planning=false;}
    controls();
  }
}
$('export').addEventListener('click',()=>{
  if (!file) return;
  const link = document.createElement('a');
  link.download = file.name;
  link.href = URL.createObjectURL(new Blob([file.bytes],{type:'application/json'}));
  link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),1000);
});
$('clarify').addEventListener('submit',e=>{e.preventDefault();send('clarify');});
$('dismiss').addEventListener('click',()=>send('dismiss'));
$('newTrial').addEventListener('submit',e=>{e.preventDefault();send('start');});
$('followup').addEventListener('submit',e=>{e.preventDefault();send('followup');});
$('presets').addEventListener('click',e=>{
  if (e.target.dataset.sample===undefined) return;
  $('request').value=presets[e.target.dataset.sample];
  $('request').focus();
});
$('steps').addEventListener('click',e=>{if (e.target.dataset.op) send(e.target.dataset.op);});
$('restore').addEventListener('click',()=>send('view'));
window.addEventListener('hashchange',()=>location.reload());
if (validKey()) send('view');
