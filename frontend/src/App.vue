<script setup>
import { computed, onMounted, ref } from 'vue'
import AgentPanel from './AgentPanel.vue'

const activeView = ref('rag')
const examples = [
  { product: 'X7 扩展坞', question: '我的 X7 USB-C 扩展坞连接显示器没有画面，怎么办？' },
  { product: 'C65 充电器', question: 'C65 充电器连接两台设备后，笔记本充电变慢了，为什么？' },
  { product: '售后服务', question: '故障排查后还是无法使用，提交售后工单需要哪些信息？' },
]
const question = ref('')
const asked = ref('')
const result = ref(null)
const busy = ref(false)
const error = ref('')
const health = ref(null)
const docs = ref([])
const serviceError = ref('')
const topK = ref(3)
// 请求策略默认 dense；响应可能返回 demo、dense 或 hybrid。
const retrievalStrategy = ref('dense')
const resultStrategyLabel = computed(() => ({
  demo: '本地词面检索', dense: 'Dense 向量检索', hybrid: 'Hybrid 加权混合检索',
})[result.value?.retrieval_strategy] ?? '等待检索')
const sources = computed(() => result.value?.sources ?? [])
const isReady = computed(() => question.value.trim().length >= 2 && !busy.value && health.value?.status === 'ok')
const modeLabel = computed(() => health.value?.mode === 'milvus' ? 'Milvus + 大模型' : health.value?.mode === 'demo' ? '本地演示' : '未连接')

async function readJson(url, options) {
  const response = await fetch(url, options)
  let body
  try { body = await response.json() } catch { throw new Error('服务返回了无效响应，请确认后端已启动。') }
  if (!response.ok) throw new Error(typeof body.detail === 'string' ? body.detail : '请求失败，请检查输入或后端服务。')
  return body
}
async function initialize() {
  serviceError.value = ''
  try {
    const [state, catalog] = await Promise.all([readJson('/api/health'), readJson('/api/documents')])
    health.value = state
    docs.value = catalog
    if (state.mode !== 'milvus') retrievalStrategy.value = 'dense'
  } catch {
    health.value = null
    serviceError.value = '无法连接后端。请启动 FastAPI（8000 端口），然后重新连接。'
  }
}
function choose(text) { question.value = text }
async function send() {
  if (!isReady.value) return
  const text = question.value.trim()
  busy.value = true
  error.value = ''
  asked.value = text
  result.value = null
  try {
    result.value = await readJson('/api/chat', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        question: text,
        top_k: topK.value,
        retrieval_strategy: health.value?.mode === 'milvus' ? retrievalStrategy.value : 'dense',
      }),
    })
  } catch (e) { error.value = e.message || '提交失败，请重试。' }
  finally { busy.value = false }
}
onMounted(initialize)
</script>

<template>
  <header class="topbar">
    <div class="identity"><span class="brand-mark" aria-hidden="true"><i></i><i></i><i></i></span><strong>SupportMind</strong><span class="bar-divider"></span><span class="context">售后知识工作台</span></div>
    <div class="service"><span class="light" :class="{ connected: health }"></span>{{ modeLabel }}<button v-if="!health" class="reconnect" @click="initialize">重新连接</button></div>
  </header>
  <nav class="mobile-nav" aria-label="工作台切换">
    <button :class="{ selected: activeView === 'rag' }" @click="activeView = 'rag'">知识库咨询</button>
    <button :class="{ selected: activeView === 'agent' }" @click="activeView = 'agent'">Agent 售后助手</button>
  </nav>
  <main class="workspace">
    <aside class="library">
      <p class="side-label">工作台</p>
      <button type="button" class="nav-item nav-button" :class="{ selected: activeView === 'rag' }" @click="activeView = 'rag'"><span class="nav-icon" aria-hidden="true">≡</span> 知识库咨询 <span v-if="activeView === 'rag'" class="active-dot"></span></button>
      <button type="button" class="nav-item nav-button" :class="{ selected: activeView === 'agent' }" @click="activeView = 'agent'"><span class="nav-icon" aria-hidden="true">⊞</span> Agent 售后助手 <span v-if="activeView === 'agent'" class="active-dot"></span></button>
      <div class="side-heading"><h2>知识来源</h2><span>{{ docs.length }} 份</span></div>
      <div v-for="doc in docs" :key="doc.filename" class="document">
        <div class="file-icon" aria-hidden="true">MD</div><div><span>{{ doc.title.replace('（虚构产品）', '').replace('（虚构企业）', '') }}</span><small>{{ doc.chunk_count }} 个片段</small></div>
      </div>
      <p v-if="!docs.length" class="small muted">等待知识库加载</p>
      <div class="library-foot"><strong>项目演示数据</strong><p>本知识库中的产品及售后规则均为虚构，仅供开发测试。</p></div>
    </aside>
    <section v-show="activeView === 'rag'" class="consultation">
      <div class="section-head"><div><div class="stage">版本 0.2 / 混合检索</div><h1>产品问题诊断</h1><p>根据说明书与售后知识定位问题，核对回答依据。</p></div></div>
      <div v-if="serviceError" class="notice error" role="alert">{{ serviceError }}</div>
      <div v-if="health?.mode === 'demo'" class="notice"><span>演示模式</span> 使用本地词面匹配，直接展示原文，不调用大模型。</div>
      <div class="conversation" aria-live="polite">
        <div v-if="!asked" class="start">
          <div class="start-rule"></div><h2>从一个实际问题开始</h2><p>选择常见案例，或输入你自己的产品咨询。</p>
          <button v-for="example in examples" :key="example.product" class="sample" type="button" @click="choose(example.question)"><span>{{ example.product }}</span><strong>{{ example.question }}</strong><span aria-hidden="true" class="arrow">↗</span></button>
        </div>
        <template v-else>
          <div class="message question-message"><span class="speaker">用户咨询</span><p>{{ asked }}</p></div>
          <div class="message response-message"><span class="speaker">SupportMind</span><p v-if="busy" class="muted">正在检索知识并组织回答……</p><p v-else-if="error" class="error-text" role="alert">{{ error }}</p><p v-else-if="result" class="answer">{{ result.answer }}</p></div>
        </template>
      </div>
      <form class="composer" @submit.prevent="send">
        <label for="question">描述产品问题</label>
        <textarea id="question" v-model="question" placeholder="例如：我的 X7 扩展坞接入 HDMI 显示器后没有画面……" maxlength="1000" rows="3" :disabled="busy"></textarea>
        <div class="form-footer">
          <div class="retrieval-settings">
            <label class="setting">检索策略
              <select v-model="retrievalStrategy" :disabled="busy || health?.mode !== 'milvus'">
                <option value="dense">{{ health?.mode === 'demo' ? '本地演示' : 'Dense 向量检索' }}</option>
                <option value="hybrid">Hybrid 加权 RRF</option>
              </select>
            </label>
            <label class="setting">检索片段 <select v-model.number="topK" :disabled="busy"><option v-for="n in [1, 2, 3, 5]" :key="n" :value="n">Top {{ n }}</option></select></label>
          </div>
          <button class="send" type="submit" :disabled="!isReady">{{ busy ? '处理中…' : '检索并回答' }}</button>
        </div>
      </form>
    </section>
    <aside v-show="activeView === 'rag'" class="evidence">
      <div class="side-heading evidence-title"><h2>检索证据</h2><span>{{ sources.length }}</span></div>
      <div class="metrics"><div><span>片段数</span><strong>{{ result ? sources.length : '—' }}</strong></div><div><span>处理耗时</span><strong>{{ result ? result.latency_ms + ' ms' : '—' }}</strong></div></div>
      <p class="small muted" v-if="!result">回答后显示检索片段、文件来源及检索得分，方便核对。</p>
      <p v-if="result" class="strategy-caption">本次策略：{{ resultStrategyLabel }}</p>
      <p class="small muted" v-if="result && !sources.length">没有返回候选证据，请尝试补充产品型号。</p>
      <article v-for="source in sources" :key="source.chunk_id" class="source">
        <div class="source-top"><span class="citation">[{{ source.citation }}]</span><span class="score">{{ result.retrieval_strategy === 'hybrid' ? '加权RRF得分' : '相似度' }} {{ source.score.toFixed(4) }}</span></div>
        <h3>{{ source.title }}</h3><span class="filename">{{ source.filename }} / {{ source.chunk_id }}</span><p>{{ source.text }}</p>
      </article>
      <p v-if="sources.length" class="small muted">以上为候选证据，不代表每个片段都被模型引用。{{ result.retrieval_strategy === 'hybrid' ? 'RRF 得分基于两路排名，不能与余弦相似度直接比较。' : '相似度不等于答案正确率。' }}</p>
    </aside>
    <AgentPanel v-show="activeView === 'agent'" :available="health?.mode === 'milvus'" :request-json="readJson" />
  </main>
</template>

<style scoped>
.retrieval-settings { display: flex; align-items: center; flex-wrap: wrap; gap: 10px 16px; min-width: 0; }
.strategy-caption { color: var(--blue); font-size: 12px; font-weight: 600; margin: 9px 0 13px; }
.send { flex-shrink: 0; }
.nav-button { width: 100%; text-align: left; border: 0; border-left: 3px solid transparent; background: transparent; color: var(--ink); margin-bottom: 4px; }
.nav-button.selected { background: #e2edf0; border-left-color: var(--blue); color: #1c5368; }
.mobile-nav { display: none; background: #e9f0f2; padding: 9px 14px; gap: 8px; border-bottom: 1px solid var(--line); }
.mobile-nav button { border: 1px solid transparent; background: transparent; padding: 7px 10px; text-align: left; }
.mobile-nav button.selected { background: white; border-color: #b8cdd4; color: var(--blue); font-weight: bold; }
@media(max-width: 960px) { .mobile-nav { display: flex; } }
@media (max-width: 460px) { .form-footer { flex-wrap: wrap; } }
</style>
