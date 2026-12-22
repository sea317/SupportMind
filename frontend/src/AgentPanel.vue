<script setup>
import { computed, ref } from 'vue'

const props = defineProps({ available: Boolean, requestJson: { type: Function, required: true } })
const sessionId = ref(null)
const inputText = ref('')
const messages = ref([])
const approval = ref(null)
const toolEvents = ref([])
const sources = ref([])
const tickets = ref([])
const busy = ref(false)
const blocked = ref(false)
const error = ref('')
const examples = [
  { label: '查产品参数', question: 'X7 和 X7 Pro 的 PD 输入功率上限分别是多少？' },
  { label: '故障诊断', question: '普通 X7 扩展坞连接显示器没有画面，怎么排查？' },
  { label: '申请测试工单', question: '请为X7创建测试工单，故障现象是显示器黑屏，已尝试更换HDMI线，测试联系方式为demo@example.com。' },
]
const draftFields = [ ['model','产品型号'], ['issue','故障现象'], ['attempted_steps','已尝试步骤'], ['contact','测试联系方式'] ]
const canSend = computed(() => props.available && !busy.value && !approval.value && !blocked.value && inputText.value.trim().length >= 2)

function applyResult(result) {
  sessionId.value = result.session_id
  approval.value = result.approval
  toolEvents.value = result.tool_events
  sources.value = result.sources
  for (const ticket of result.tickets) {
    const index = tickets.value.findIndex(t => t.ticket_id === ticket.ticket_id)
    if (index < 0) tickets.value.push(ticket)
    else tickets.value[index] = ticket
  }
  if (result.status === 'completed' && result.answer) messages.value.push({ role: 'assistant', text: result.answer })
}
async function post(url, body) {
  return props.requestJson(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
}
async function send() {
  if (!canSend.value) return
  const text = inputText.value.trim()
  inputText.value = ''
  messages.value.push({ role: 'user', text })
  busy.value = true
  error.value = ''
  try {
    applyResult(await post('/api/agent/chat', { question: text, session_id: sessionId.value }))
  } catch (e) {
    error.value = e.message || 'Agent 请求失败。'
    blocked.value = true
  } finally { busy.value = false }
}
async function decide(decision) {
  if (busy.value || !approval.value || !sessionId.value) return
  const approvalId = approval.value.approval_id
  busy.value = true
  error.value = ''
  try {
    applyResult(await post('/api/agent/approve', { session_id: sessionId.value, approval_id: approvalId, decision }))
  } catch (e) {
    error.value = (e.message || '审批请求失败。') + ' 请先核对工单，不要重复创建。'
    approval.value = null
    blocked.value = true
  } finally { busy.value = false }
}
function newSession() {
  if (busy.value || approval.value) return
  sessionId.value = null
  inputText.value = ''
  messages.value = []
  toolEvents.value = []
  sources.value = []
  tickets.value = []
  blocked.value = false
  error.value = ''
}
</script>

<template>
  <div class="agent-area">
    <section class="consultation agent-consultation">
      <div class="section-head agent-heading">
        <div><div class="stage">版本 0.3 / 工单业务</div><h1>智能售后助手</h1><p>在同一对话中查知识、核对产品参数、申请售后工单。</p></div>
        <button class="new-session" type="button" @click="newSession" :disabled="busy || !!approval">新会话</button>
      </div>
      <div v-if="!available" class="notice error" role="alert">请启用真实 Milvus 模式并完成 MySQL 产品表、工单表初始化后使用 Agent。</div>
      <div class="conversation agent-history" aria-live="polite">
        <div v-if="!messages.length" class="start">
          <div class="start-rule"></div><h2>从咨询到处理</h2><p>助手会选择合适的查询工具。创建工单前必须由你审核。</p>
          <button v-for="example in examples" :key="example.label" class="sample" type="button" @click="inputText = example.question"><span>{{ example.label }}</span><strong>{{ example.question }}</strong><span class="arrow" aria-hidden="true">↗</span></button>
        </div>
        <div v-for="(message,index) in messages" :key="index" class="message" :class="message.role === 'user' ? 'question-message' : 'response-message'">
          <span class="speaker">{{ message.role === 'user' ? '用户咨询' : 'SupportMind Agent' }}</span>
          <p class="answer">{{ message.text }}</p>
        </div>
        <div v-if="approval" class="approval" role="region" aria-labelledby="approvalTitle">
          <div class="approval-heading"><h2 id="approvalTitle">审核工单草稿</h2><span>等待确认</span></div>
          <p>当前工单尚未写入 MySQL，请确认以下信息。</p>
          <dl><template v-for="[key,label] in draftFields" :key="key"><dt>{{ label }}</dt><dd>{{ approval.draft[key] }}</dd></template></dl>
          <div class="approval-actions"><button class="reject" type="button" :disabled="busy" @click="decide('reject')">取消创建</button><button class="approve" type="button" :disabled="busy" @click="decide('approve')">确认创建工单</button></div>
        </div>
        <p v-if="busy" class="busy-line">正在执行 Agent，请稍候……</p>
        <div v-if="error" class="notice error" role="alert">{{ error }}</div>
      </div>
      <form class="composer" @submit.prevent="send">
        <label for="agent-question">售后咨询</label>
        <textarea id="agent-question" v-model="inputText" rows="3" maxlength="1000" placeholder="询问产品规格、排查故障、提交测试工单或查询工单编号……" :disabled="busy || !!approval || blocked"></textarea>
        <div class="form-footer"><span class="small muted">{{ approval ? '请先处理上方审批' : blocked ? '请开启新会话' : '仅使用虚构测试联系方式' }}</span><button class="send" type="submit" :disabled="!canSend">{{ busy ? '处理中…' : '发送给 Agent' }}</button></div>
      </form>
    </section>
    <aside class="evidence agent-trace">
      <div class="side-heading evidence-title"><h2>本轮工具记录</h2><span>{{ toolEvents.length }}</span></div>
      <p v-if="!toolEvents.length" class="small muted">查询与创建结果会在这里显示。待审批的草稿不算已执行的工具。</p>
      <div v-for="(event,index) in toolEvents" :key="index" class="tool-event"><span class="event-dot" :class="{ failed: !event.success }"></span><div><strong>{{ event.label }}</strong><small>{{ event.success ? '已返回业务结果' : '未找到、取消或执行失败' }}</small></div></div>
      <div class="side-heading"><h2>已查询或创建的工单</h2><span>{{ tickets.length }}</span></div>
      <p v-if="!tickets.length" class="small muted">成功查询或确认创建后才显示数据库返回的实际工单。</p>
      <article v-for="ticket in tickets" :key="ticket.ticket_id" class="ticket-summary"><div class="ticket-status">{{ ticket.status_label }} <span>{{ ticket.product_model }}</span></div><strong>{{ ticket.ticket_id }}</strong><small>{{ ticket.created_at }}</small><button type="button" class="query-link" :disabled="busy || !!approval || blocked" @click="inputText='查询工单 '+ticket.ticket_id+' 的状态'">填入状态查询</button></article>
      <div class="side-heading"><h2>本轮知识证据</h2><span>{{ sources.length }}</span></div>
      <p v-if="!sources.length" class="small muted">Agent 需要查询说明书时，才会展示 Milvus + BM25 的结果。</p>
      <article v-for="source in sources" :key="source.chunk_id" class="source"><div class="source-top"><span class="citation">[{{ source.chunk_id }}]</span><span class="score">RRF {{ source.score.toFixed(4) }}</span></div><h3>{{ source.title }}</h3><span class="filename">{{ source.filename }}</span><p>{{ source.text }}</p></article>
    </aside>
  </div>
</template>

<style scoped>
.agent-area{grid-column:2/-1;display:grid;grid-template-columns:minmax(0,1fr) minmax(265px,320px);min-width:0}.agent-heading{display:flex;align-items:flex-start;justify-content:space-between;gap:14px}.new-session,.reject{border:1px solid #9fb8c1;background:white;color:var(--ink);padding:8px 12px;border-radius:3px;white-space:nowrap}.agent-history{min-height:300px}.approval{border:1px solid #d8b574;border-left:4px solid #b67d27;background:#fff9eb;padding:16px;margin:20px 0;color:#59451e}.approval-heading{display:flex;align-items:center;justify-content:space-between;gap:12px}.approval-heading h2{font-size:17px}.approval-heading>span{font-size:12px;font-weight:bold;color:#89570d;border:1px solid #dbc08c;padding:2px 6px}.approval>p{font-size:13px;margin:8px 0 13px}.approval dl{display:grid;grid-template-columns:minmax(85px,auto) minmax(0,1fr);font-size:13px;margin:0;border-top:1px solid #e5d9bc}.approval dt,.approval dd{margin:0;padding:9px 0;border-bottom:1px solid #e5d9bc}.approval dt{padding-right:10px;font-weight:600}.approval dd{overflow-wrap:anywhere}.approval-actions{display:flex;justify-content:flex-end;gap:10px;margin-top:15px;flex-wrap:wrap}.approve{background:#89570d;color:white;border:0;border-radius:3px;padding:9px 14px;font-weight:bold}.busy-line{font-size:13px;color:var(--blue);padding:8px 0}.tool-event{display:flex;gap:8px;align-items:flex-start;border-bottom:1px solid var(--line);padding:10px 0;font-size:13px}.event-dot{width:8px;height:8px;border-radius:50%;background:#258369;margin-top:6px;flex-shrink:0}.event-dot.failed{background:#b17d26}.tool-event small{display:block;color:var(--muted);font-size:11px}.ticket-summary{background:white;border:1px solid var(--line);border-left:3px solid #258369;padding:12px;margin:12px 0;font-size:12px;overflow-wrap:anywhere}.ticket-status{font-weight:bold;color:#276c5c;margin-bottom:7px}.ticket-status span{color:var(--muted);font-weight:normal;margin-left:6px}.ticket-summary>strong{display:block;font-size:12px;line-height:1.55}.ticket-summary small{display:block;color:var(--muted);margin:5px 0}.query-link{padding:0;border:0;background:none;color:var(--blue);font-weight:bold;text-decoration:underline;text-underline-offset:3px}.agent-trace .side-heading{margin-top:22px}.agent-trace .evidence-title{margin-top:0}.agent-trace .source .citation{font-size:11px;overflow-wrap:anywhere}.agent-trace .score{white-space:nowrap}@media(max-width:960px){.agent-area{grid-column:1/-1;grid-template-columns:minmax(0,1fr) minmax(245px,32%)}}@media(max-width:660px){.agent-area{display:block}.agent-heading{align-items:center}.approval dl{grid-template-columns:86px minmax(0,1fr)}.agent-history{min-height:200px}}
</style>
