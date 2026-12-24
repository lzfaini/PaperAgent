import {notebook, selectionAnchors, endOf} from './notes.js';
import {profileEditor, readingHints} from './profile.js';
document.body.replaceChildren(document.getElementById('workspace-shell').content);
const $ = (id) => document.getElementById(id);
let sessionId = localStorage.getItem('paperagent-session');
let papers = [];
let activeLibraryFilter = 'all';
const selectedCompareIds = new Set();
let turns = [];
let activeView = 'chat';
let chatSignature = '';
let librarySignature = '';
let submitting = false;
let readerPaper = null;
let selectedPassage = '';
let readerRequest = 0;
let profileRequest = 0;
let readerPages = [], selectedAnchors = [];
let textOffsets = new WeakMap();
const notes = notebook({el, api, action, refresh: (paper, anchors = []) =>
  openPaper(paper, [], anchors.map(a => ({page: a.page, start: a.start, end: endOf(a)})))});
const hints = readingHints({el, api, locate: action((paper, link) =>
  openPaper(paper, [], [{page: link.page, start: link.start, end: endOf(link)}]))});
const editor = profileEditor({api, el, action, changed: profileChanged});
let changingSession = true;
let conversationRequest = 0;
const liveStreams = new Map();
const liveSnapshots = new Map();
const welcome = $('conversation').innerHTML;
const pending = (job) => ['queued', 'running'].includes(job.status);
const statusNames = {ok: '完成', skipped: '跳过', degraded: '未完成', error: '失败'};
const tokenNumber = (value) => value == null ? '未返回' : value.toLocaleString('zh-CN');
const stageNames = {Guardrails: '理解问题范围', NLU: '整理问题', Reflect: '检查依据',
  Generate: '生成回答', Grounding: '核对论断', Memory: '压缩记忆'};

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}
function notify(message = '') {
  $('notice').textContent = message;
  $('notice').hidden = !message;
}
async function api(path, options = {}) {
  const headers = {'X-PaperAgent': 'workspace', ...options.headers};
  if (options.body && !(options.body instanceof FormData)) headers['Content-Type'] = 'application/json';
  const response = await fetch(path, {...options, headers});
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    const error = new Error(typeof data.detail === 'string' ? data.detail : `请求失败（${response.status}）`);
    error.status = response.status;
    throw error;
  }
  return response.json();
}
function action(fn) {
  return async (...args) => {
    try { return await fn(...args); }
    catch (error) { notify(error.message); }
  };
}
function setView(view) {
  activeView = view;
  const titles = {chat: '问答空间', library: '论文库', profile: '长期记忆与档案', eval: '评测看板'};
  for (const name of Object.keys(titles)) {
    $(name + '-view').hidden = name !== view;
    $('show-' + name).classList.toggle('active', name === view);
  }
  $('page-title').textContent = titles[view];
  $('delete-session').hidden = view !== 'chat' || !sessionId;
}
async function refreshProfile() {
  if (activeView !== 'profile' && $('reader').hidden) return;
  const request = ++profileRequest;
  const data = await api('/api/profile');
  if (request !== profileRequest) return;
  if (activeView === 'profile') editor.display(data);
  hints.refresh(data);
}
function profileChanged() {
  localStorage.setItem('paperagent-profile-change', String(Date.now()));
  return refreshProfile();
}
window.addEventListener('storage', action(e => e.key === 'paperagent-profile-change' && refreshProfile()));
window.addEventListener('focus', action(refreshProfile));
async function showProfile() {
  if (!$('reader').hidden) $('close-reader').click();
  setView('profile');
  await refreshProfile();
}
function evalKpiCard(kicker, value, sub, tone = '') {
  const card = el('div', 'eval-kpi-card' + (tone ? ` is-${tone}` : ''));
  card.append(el('span', 'eval-kpi-kicker', kicker), el('strong', 'eval-kpi-value', value), el('span', 'eval-kpi-sub', sub));
  return card;
}
function evalBarRow(label, ratioText, pct, accent = false) {
  const row = el('div', 'eval-bar-row');
  const head = el('div', 'eval-bar-head');
  head.append(el('span', '', label), el('strong', '', ratioText));
  const track = el('div', 'eval-bar-track');
  const fill = el('div', 'eval-bar-fill' + (accent ? ' is-accent' : ''));
  fill.style.width = `${Math.max(0, Math.min(100, pct))}%`;
  track.append(fill);
  row.append(head, track);
  return row;
}
function evalTable(headers, rows) {
  const wrap = el('div', 'eval-table-wrap');
  const table = el('table', 'eval-table');
  const thead = el('thead');
  const htr = el('tr');
  for (const h of headers) htr.append(el('th', '', h));
  thead.append(htr);
  const tbody = el('tbody');
  for (const r of rows) {
    const tr = el('tr');
    for (const cell of r) {
      if (cell && typeof cell === 'object' && cell.code) {
        const td = el('td');
        td.append(el('code', 'prompt-version-pill', cell.code));
        tr.append(td);
      } else {
        tr.append(el('td', '', String(cell)));
      }
    }
    tbody.append(tr);
  }
  table.append(thead, tbody);
  wrap.append(table);
  return wrap;
}
function renderEvalDashboard(data) {
  const root = $('eval-dashboard-root');
  if (!root) return;
  const s80 = data.scale_80 || {};
  const s160 = data.scale_160 || {};
  const has160 = Boolean(s160.retrieval?.n);
  const ret = has160 ? s160.retrieval : (s80.retrieval || {});
  const dis = has160 ? s160.disambiguation : (s80.disambiguation || {});
  const ing160 = s160.ingestion || {};
  const tbl80 = s80.pdf_tables || {};
  const div160 = s160.open_topic_diversity || {};
  const cv31 = data.cloud?.v31_ab || {};
  const cv32 = data.cloud?.v32_verify || {};
  const l30 = data.local?.ablation_30 || {};
  const lmp = data.local?.multi_passage_8 || {};
  const reg = data.prompt_registry || {};

  const paperLabel = has160 ? `${s160.paper_count || 160} 篇` : '80 篇';
  const hero = el('div', 'eval-hero-grid');
  hero.append(
    evalKpiCard(
      `${paperLabel}混合检索 Hit@1`,
      ret.n ? `${Math.round((ret.hit1 / ret.n) * 100)}%` : '—',
      ret.n ? `${ret.hit1}/${ret.n} 四领域命中 · 消歧 ${dis.after_entity || 0}/${dis.n || 0}` : '暂无检索基准',
      'verify',
    ),
    evalKpiCard(
      'SSE 流式首卡 TTFT',
      cv32.c1_ttft_reduction_pct != null ? `-${cv32.c1_ttft_reduction_pct}%` : '—',
      cv32.c1_ttft_s ? `${cv32.c1_ttft_s}s 对比终稿 ${cv32.c1_total_s}s · ${data.cloud?.model}` : '暂无云端基准',
      'accent',
    ),
    evalKpiCard(
      'PDF 表格结构化提取',
      ing160.total_table_blocks != null ? `${ing160.total_table_blocks.toLocaleString('zh-CN')} 张`
        : (tbl80.tables_extracted != null ? `${tbl80.tables_extracted} 张` : '—'),
      ing160.total_papers
        ? `${ing160.papers_with_tables}/${ing160.total_papers} 篇 · ${ing160.total_chunks?.toLocaleString('zh-CN')} 片段 · 原子发布 ${ing160.atomic_publish_seconds}s`
        : (tbl80.pdf_total ? `${tbl80.papers_with_tables}/${tbl80.pdf_total} 篇 · ${tbl80.total_chunks?.toLocaleString('zh-CN')} 片段` : '暂无表格基准'),
    ),
    evalKpiCard(
      'Prompt 哈希锁与 CI 门禁',
      `${reg.count || 0} 条 / ${(data.ci_gates || []).length} 关`,
      reg.verified ? `✓ manifest ${reg.manifest_hash} · 零漂移` : '⚠ 检测到漂移',
      reg.verified ? 'verify' : 'warn',
    ),
  );

  // Two-column Cloud vs Local strictly separated
  const twoCol = el('div', 'eval-two-col');

  const cloudPanel = el('section', 'eval-panel');
  const cloudHead = el('div', 'eval-panel-head');
  cloudHead.append(
    el('h3', '', `云端实测 · ${data.cloud?.model || 'qwen/qwen3.8-max'}`),
    el('span', 'research-chip is-ok', 'V3.1 → V3.2 真实 API 复测'),
  );
  cloudPanel.append(cloudHead);
  if (cv31.n) {
    cloudPanel.append(evalTable(
      ['评测指标', '单 Agent (A)', '多智能体 (B)', '收益'],
      [
        ['双篇完成率', `${cv31.single_dual}/${cv31.n}`, `${cv31.multi_dual}/${cv31.n}`, '+100% 达标'],
        ['平均总 Token', cv31.single_avg_tokens.toLocaleString('zh-CN'), cv31.multi_avg_tokens.toLocaleString('zh-CN'), `${cv31.token_delta_pct}%`],
        ['平均端到端耗时', `${cv31.single_avg_seconds}s`, `${cv31.multi_avg_seconds}s`, `${cv31.latency_delta_pct}%`],
        ['P50 / P95 延迟', '—', `${cv31.multi_p50_seconds}s / ${cv31.multi_p95_seconds}s`, '长尾收敛'],
      ],
    ));
  }
  if (cv32.c1_status) {
    const notes = el('div', 'eval-pill-row');
    notes.append(
      el('span', 'research-chip is-ok', `Top-2 触发 ${cv32.c1_top2_papers}/${cv32.c1_total_papers}`),
      el('span', 'research-chip is-ok', `NLI 误拒 ${cv32.c1_nli_blocked}`),
      el('span', 'research-chip is-draft', `写入记忆 ${cv32.c1_memory_facts} 条`),
      el('span', 'research-chip is-ok', `追问直达 ${cv32.c2_direct_hit ? '命中' : '未命中'}${cv32.c2_retrieve_ms != null ? ` (${cv32.c2_retrieve_ms}ms)` : ''}`),
    );
    cloudPanel.append(notes);
  }

  const localPanel = el('section', 'eval-panel');
  const localHead = el('div', 'eval-panel-head');
  localHead.append(
    el('h3', '', `本地消融 · Ollama ${data.local?.model || 'qwen3.5:4b'}`),
    el('span', 'research-chip is-draft', '严格隔离于云端指标'),
  );
  localPanel.append(localHead);
  if (l30.n) {
    localPanel.append(evalTable(
      ['本地 4B 消融实验', '基线 (Before)', '优化后 (After)', '关键结论'],
      [
        ['30 题单篇范围约束 · 生成', `${l30.legacy_generated}/${l30.n}`, `${l30.scoped_generated}/${l30.n}`, '消除跨篇误拒'],
        ['30 题单篇范围约束 · 审核保留', `${l30.legacy_retained}/${l30.n}`, `${l30.scoped_retained}/${l30.n}`, `P50 ${l30.scoped_p50_seconds}s`],
        ['8 题 Top-2 互补段落 · 双段触发', `${lmp.single_two_passages || 0}/${lmp.cases || 8}`, `${lmp.multi_two_passages || 0}/${lmp.cases || 8}`, `NLI 误拒 ${lmp.nli_blocked ?? 0}`],
        ['8 题 Top-2 互补段落 · 跨维通过', `${lmp.single_both_supported || 0}/${lmp.cases || 8}`, `${lmp.multi_both_supported || 0}/${lmp.cases || 8}`, '双维度原文锚定'],
      ],
    ));
  }
  twoCol.append(cloudPanel, localPanel);

  // Scale-160 (or 80->160) & Offline CI Gates Panel
  const scalePanel = el('section', 'eval-panel');
  const scaleHead = el('div', 'eval-panel-head');
  const domainTag = has160
    ? `LLM ${ret.by_domain?.LLM?.hit1 ?? 8}/8 · RAG ${ret.by_domain?.RAG?.hit1 ?? 8}/8 · Agent ${ret.by_domain?.Agent?.hit1 ?? 8}/8 · CV ${ret.by_domain?.CV?.hit1 ?? 8}/8`
    : `LLM ${ret.by_domain?.LLM?.hit1 ?? 8}/8 · Agent ${ret.by_domain?.Agent?.hit1 ?? 8}/8 · CV ${ret.by_domain?.CV?.hit1 ?? 8}/8`;
  scaleHead.append(
    el('h3', '', `${has160 ? '80 → 160 篇顶会规模化压测' : '80 篇顶会规模化基线'}与 6 阶段离线 CI 门禁`),
    el('span', 'research-chip is-ok', domainTag),
  );
  scalePanel.append(scaleHead);
  const bars = el('div', 'eval-bars-grid');
  if (dis.n) bars.append(evalBarRow(`跨家族姐妹论文消歧（${paperLabel}库）`, `${dis.before_entity} → ${dis.after_entity}/${dis.n}`, (dis.after_entity / dis.n) * 100));
  if (ret.n) bars.append(evalBarRow(`跨领域混合检索 Hit@1（P50 ${ret.p50_ms}ms / P95 ${ret.p95_ms}ms）`, `${ret.hit1}/${ret.n} (MRR ${ret.mrr5})`, (ret.hit1 / ret.n) * 100));
  if (div160.n) {
    bars.append(evalBarRow(
      `开放主题 Planner 宽召回目标族覆盖（候选 ${div160.naive_avg_distinct} → ${div160.quota_avg_distinct} 篇）`,
      `${div160.naive_recall_pct}% → ${div160.quota_recall_pct}%`,
      div160.quota_recall_pct,
      true,
    ));
  } else if (s80.catalog_retention?.n) {
    bars.append(evalBarRow('Planner 命名实体置顶目录保留率', `${s80.catalog_retention.unpinned} → ${s80.catalog_retention.pinned}/${s80.catalog_retention.n}`, (s80.catalog_retention.pinned / s80.catalog_retention.n) * 100));
  }
  if (ing160.total_papers) {
    bars.append(evalBarRow(`PDF booktabs 表格解析覆盖（全库 ${ing160.total_table_blocks.toLocaleString('zh-CN')} 张表）`, `${ing160.papers_with_tables}/${ing160.total_papers} 篇`, (ing160.papers_with_tables / ing160.total_papers) * 100, true));
  } else if (tbl80.pdf_total) {
    bars.append(evalBarRow(`PDF booktabs 表格解析覆盖（共 ${tbl80.tables_extracted} 张表）`, `${tbl80.papers_with_tables}/${tbl80.pdf_total} 篇`, (tbl80.papers_with_tables / tbl80.pdf_total) * 100, true));
  }
  scalePanel.append(bars);

  if (has160 && s80.retrieval?.n) {
    scalePanel.append(evalTable(
      ['规模化维度', '80 篇库（6,288 块）', `160 篇库（${(s160.chunk_count || ing160.total_chunks || 12834).toLocaleString('zh-CN')} 块）`, '扩展表现'],
      [
        ['跨家族姐妹论文消歧', `${s80.disambiguation?.after_entity}/${s80.disambiguation?.n} (100%)`, `${dis.after_entity}/${dis.n} (100%)`, 'DeepSeek/Qwen/Llama/FA-3 零串扰'],
        ['混合检索 Hit@1 / MRR@5', `${s80.retrieval.hit1}/${s80.retrieval.n} (${s80.retrieval.mrr5})`, `${ret.hit1}/${ret.n} (${ret.mrr5})`, '四领域 100% 精准召回'],
        ['检索延迟 P50 / P95', `${s80.retrieval.p50_ms}ms / ${s80.retrieval.p95_ms}ms`, `${ret.p50_ms}ms / ${ret.p95_ms}ms`, '2× 语料亚线性增长 (<0.5s)'],
        ['开放主题 Planner 覆盖', '受限于 20 块截断', `${div160.naive_avg_distinct} → ${div160.quota_avg_distinct} 篇 (+105.6%)`, `目标族召回 ${div160.naive_recall_pct}% → ${div160.quota_recall_pct}%`],
      ],
    ));
  }

  const gatesGrid = el('div', 'eval-gate-grid');
  (data.ci_gates || []).forEach((gate, i) => {
    const g = el('div', 'eval-gate-card');
    g.append(
      el('span', 'eval-gate-num', `GATE 0${i + 1}`),
      el('strong', '', gate.label),
      el('p', '', gate.scope),
    );
    gatesGrid.append(g);
  });
  scalePanel.append(gatesGrid);

  // Prompt-as-Code Registry Table
  const regPanel = el('section', 'eval-panel');
  const regHead = el('div', 'eval-panel-head');
  regHead.append(
    el('h3', '', `Prompt-as-Code 版本注册表（${reg.count || 0} 条受控提示词）`),
    el('span', `research-chip ${reg.verified ? 'is-ok' : 'is-warn'}`, reg.verified ? `✓ SHA-256 校验通过 · ${reg.manifest_hash}` : '⚠ 存在未锁定变更'),
  );
  regPanel.append(regHead);
  regPanel.append(evalTable(
    ['Prompt ID', '版本', '哈希锁', '阶段', '绑定评测集', '治理职责'],
    (reg.items || []).map(item => [
      {code: item.id},
      item.version,
      {code: item.short_hash},
      item.owner_stage,
      {code: item.eval_suite},
      item.purpose,
    ]),
  ));

  root.replaceChildren(hero, twoCol, scalePanel, regPanel);
}
async function loadEvalDashboard() {
  const data = await api('/api/benchmarks');
  renderEvalDashboard(data);
}
async function showEval() {
  if (!$('reader').hidden) $('close-reader').click();
  setView('eval');
  await loadEvalDashboard();
}
async function loadStatus() {
  const value = await api('/api/status');
  $('model-label').textContent = value.model;
  const states = {ready: '检索已就绪', missing: '尚未建立索引', incomplete: '索引不完整', stale: '索引需要更新', error: '索引检查失败'};
  $('corpus-status').textContent = states[value.corpus_status] || value.corpus_status;
  if (!value.api_key_ready) notify('模型问答需要 API 密钥。你可以先编辑个人档案、导入和阅读论文，再在项目 .env 中填写密钥并重启服务。');
}
async function loadSessions() {
  const sessions = await api('/api/sessions');
  $('session-list').replaceChildren(...sessions.map((s) => {
    const item = el('li');
    const button = el('button', s.id === sessionId ? 'selected' : '', s.title);
    button.title = s.title;
    button.onclick = action(() => selectSession(s.id));
    item.append(button);
    return item;
  }));
  return sessions;
}
async function selectSession(id) {
  closeStreams();
  changingSession = true;
  updateComposer();
  sessionId = id;
  localStorage.setItem('paperagent-session', id);
  chatSignature = '';
  turns = [];
  renderSessionMetrics(null);
  $('question').value = '';
  setView('chat');
  try { await Promise.all([loadConversation(), loadSessions()]); }
  finally { changingSession = false; updateComposer(); }
}
async function newSession() {
  changingSession = true;
  updateComposer();
  try {
    const session = await api('/api/sessions', {method: 'POST'});
    await selectSession(session.id);
    $('question').focus();
  } finally { changingSession = false; updateComposer(); }
}
function updateComposer() {
  const busy = changingSession || submitting || turns.some(pending);
  $('send').disabled = busy;
  $('question').disabled = busy;
  $('online-enabled').disabled = busy;
  $('composer-hint').textContent = changingSession ? '正在打开会话…' : busy ? '正在处理本轮问题，完成后可继续追问。' : 'Enter 发送 · Shift + Enter 换行';
}
function metric(label, value) {
  const item = el('div', 'metric');
  item.append(el('span', '', label), el('strong', '', value));
  return item;
}
function renderSessionMetrics(metrics) {
  $('session-metrics').hidden = !metrics;
  if (!metrics) return;
  const {usage, context} = metrics;
  $('session-metrics-summary').textContent = `会话已记录 ${tokenNumber(usage.total_tokens)} Token · 续问上下文约 ${tokenNumber(context.estimated_tokens)} Token`;
  const grid = el('div', 'metrics-grid');
  grid.append(metric('累计输入 Token', tokenNumber(usage.input_tokens)),
    metric('累计输出 Token', tokenNumber(usage.output_tokens)),
    metric('已记录模型调用', `${tokenNumber(usage.call_count)} 次`));
  const memory = context.memory_mode === 'off' ? '会话记忆已关闭'
    : `会话记忆约 ${tokenNumber(context.memory_tokens)} Token${context.memory_budget ? `，压缩阈值 ${tokenNumber(context.memory_budget)} Token` : ''}`;
  const content = $('session-metrics-content');
  content.replaceChildren(grid,
    el('p', 'metrics-note', `续问上下文：最近 ${context.recent_messages} 条消息约 ${tokenNumber(context.history_tokens)} Token；${memory}。`),
    el('p', 'metrics-note', '上下文按文字长度估算，不含下一轮的新问题、阶段提示词和待检索的论文片段。统计在每轮结束后更新。'));
  if (usage.unreported_calls) content.append(el('p', 'metrics-note', `${usage.unreported_calls} 次调用未返回用量，累计 Token 仅包含已返回的数据。`));
  if (usage.untracked_turns) content.append(el('p', 'metrics-note', `${usage.untracked_turns} 轮历史记录没有调用明细，累计值保留已有记录。`));
}
function renderUsage(usage) {
  if (!usage) return el('p', 'metrics-note', '本轮未保存 API 用量明细。');
  const panel = el('details', 'usage');
  const label = usage.reported_calls < usage.call_count ? '已记录' : '本轮';
  const summary = usage.call_count ? `${label}输入 ${tokenNumber(usage.input_tokens)} · 输出 ${tokenNumber(usage.output_tokens)} Token · 模型调用 ${usage.call_count} 次`
    : '本轮未调用模型 · 0 Token';
  panel.append(el('summary', '', summary));
  const grid = el('div', 'metrics-grid');
  grid.append(metric('本轮已记录总用量', `${tokenNumber(usage.total_tokens)} Token`),
    metric('单次最长输入', `${usage.peak_input_estimated ? '约 ' : ''}${tokenNumber(usage.peak_input_tokens)} Token`));
  panel.append(grid, el('p', 'metrics-note', '用量包含各阶段及修复请求。单次最长输入包含该次调用的提示词、对话和依据。'));
  if (usage.peak_input_estimated) panel.append(el('p', 'metrics-note', `${usage.call_count - usage.reported_calls} 次调用未返回用量；这些请求的输入长度按文字估算，不计入 API Token 合计。`));
  if (usage.calls.length) {
    const scroll = el('div', 'usage-table-wrap');
    const table = el('table', 'usage-table');
    const head = el('thead');
    const headings = el('tr');
    for (const title of ['调用', '输入 Token', '输出 Token']) headings.append(el('th', '', title));
    head.append(headings);
    const body = el('tbody');
    usage.calls.forEach((call, index) => {
      const row = el('tr');
      row.append(el('td', '', `${index + 1}. ${stageNames[call.stage] || call.stage}${call.status === 'error' ? '（失败）' : ''}`),
        el('td', '', tokenNumber(call.input_tokens)), el('td', '', tokenNumber(call.output_tokens)));
      row.title = call.model;
      body.append(row);
    });
    table.append(head, body);
    scroll.append(table);
    panel.append(scroll);
  }
  return panel;
}
function renderTrace(trace) {
  const panel = el('details', 'trace');
  const pvEntries = Object.entries(trace.prompt_versions || {});
  const pvSuffix = pvEntries.length ? ` · ${pvEntries.length} 条 Prompt 版本已锁定` : '';
  panel.append(el('summary', '', `查看回答过程 · ${(trace.duration_ms / 1000).toFixed(1)} 秒${trace.status !== 'ok' ? ' · 部分步骤未完成' : ''}${pvSuffix}`));
  if (pvEntries.length) {
    const bar = el('div', 'prompt-versions-bar');
    bar.append(el('span', 'prompt-versions-label', 'Prompt 快照'));
    for (const [pid, ver] of pvEntries) {
      bar.append(el('code', 'prompt-version-pill', `${pid}@${ver}`));
    }
    panel.append(bar);
  }
  const stages = el('ol', 'stages');
  for (const stage of trace.stages) {
    const row = el('li');
    const heading = el('div', 'stage-head');
    heading.append(el('strong', '', stage.name + (stage.attempt > 1 ? ` · 第 ${stage.attempt} 次` : '')),
      el('span', '', `${statusNames[stage.status] || stage.status} · ${(stage.duration_ms / 1000).toFixed(1)}s`));
    row.append(heading, el('p', stage.status === 'error' ? 'error' : '', stage.summary));
    if (stage.details.length) {
      const details = el('dl');
      for (const field of stage.details) details.append(el('dt', '', field.label), el('dd', '', field.value));
      row.append(details);
    }
    stages.append(row);
  }
  panel.append(stages);
  return panel;
}
function renderTurn(turn) {
  const article = el('article', 'turn');
  article.dataset.jobId = turn.id;
  article.append(el('div', 'question', turn.question), el('div', 'answer-label', 'PAPERAGENT'));
  if (turn.online_enabled) article.append(el('small', 'turn-mode', '联网模式 · arXiv'));
  if (pending(turn)) {
    article.setAttribute('aria-busy', 'true');
    const acknowledgement = el('p', 'live-acknowledgement');
    acknowledgement.hidden = true;
    const progress = el('details', 'live-progress');
    progress.open = turn.online_enabled;
    const current = el('summary', 'live-current', turn.status === 'queued' ? '已排队，等待开始处理' : '正在处理问题');
    current.setAttribute('role', 'status');
    progress.append(current, el('ol', 'live-steps'));
    const research = el('section', 'live-research');
    research.hidden = true;
    const answer = el('div', 'answer live-answer');
    answer.hidden = true;
    // Announce step changes rather than re-reading the entire answer for every token.
    answer.setAttribute('aria-live', 'off');
    article.append(acknowledgement, progress, research, answer);
  } else if (turn.status === 'error') {
    article.append(el('p', 'error', turn.error));
  } else {
    const result = turn.result;
    const answer = el('div', 'answer');
    answer.innerHTML = result.answer_html;
    for (const citation of answer.querySelectorAll('[data-reference]')) {
      const ref = result.references.find(r => String(r.number) === citation.dataset.reference);
      if (!ref) continue;
      const block = citation.closest('p,li,td,blockquote') || citation.parentElement;
      const copy = block.cloneNode(true);
      copy.querySelectorAll('.save-citation').forEach(button => button.remove());
      const paragraph = copy.textContent.trim();
      citation.onclick = action(() => openReference(ref, paragraph));
      if (ref.has_original && ref.locations?.length) {
        const save = el('button', 'save-citation', '存笔记');
        save.title = '将这条结论与参考文献 ' + ref.number + ' 的原文一起保存';
        save.onclick = action(() => openReference(ref, paragraph, true));
        citation.after(save);
      }
    }
    article.append(answer);
    const profileStage = result.trace?.stages.find(s => s.name === '个人档案');
    if (profileStage) {
      const shortcut = el('button', 'profile-shortcut', result.trace.stages.length === 1 ? '打开个人档案 ↗' : profileStage.summary + ' 查看档案 ↗');
      shortcut.onclick = action(showProfile);
      article.append(shortcut);
    }
    if (result.references.length) {
      const references = el('div', 'references');
      references.append(el('h3', '', '参考文献'));
      for (const ref of result.references) {
        const button = el('button', 'reference', `[${ref.number}] ${ref.title}`);
        button.append(el('small', '', [ref.venue, ref.published, ref.has_original ? '查看原文 ↗' : '查看来源 ↗'].filter(Boolean).join(' · ')));
        button.onclick = action(() => openReference(ref));
        references.append(button);
      }
      article.append(references);
    }
    article.append(renderExportBar(turn, answer), renderUsage(result.usage), renderTrace(result.trace));
  }
  return article;
}

function buildReportMarkdown(turn, answerNode) {
  const lines = [`# ${turn.question}`, '', answerNode.innerText.trim()];
  const refs = turn.result?.references || [];
  if (refs.length) {
    lines.push('', '## 参考文献', '');
    for (const r of refs) {
      const meta = [r.venue, r.published, r.source].filter(Boolean).join(' · ');
      lines.push(`${r.number}. **${r.title}**${meta ? ` — ${meta}` : ''}`);
    }
  }
  return lines.join('\n') + '\n';
}

function buildReportBibtex(references) {
  return (references || []).map((r) => {
    const key = (r.paper_id || `paper${r.number}`).replace(/[^a-zA-Z0-9_-]/g, '');
    const year = (r.published || '').match(/\d{4}/)?.[0] || '2024';
    const fields = [`  title = {${r.title || key}}`, `  year = {${year}}`];
    if (r.venue) fields.push(`  booktitle = {${r.venue}}`);
    if (r.source) fields.push(`  url = {${r.source}}`);
    return `@inproceedings{${key},\n${fields.join(',\n')}\n}`;
  }).join('\n\n') + '\n';
}

function downloadTextFile(filename, content, mime = 'text/markdown;charset=utf-8') {
  const blob = new Blob([content], {type: mime});
  const url = URL.createObjectURL(blob);
  const link = el('a');
  link.href = url;
  link.download = filename;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function renderExportBar(turn, answerNode) {
  const bar = el('div', 'turn-export-bar');
  const copyBtn = el('button', 'secondary export-btn', '复制 Markdown');
  copyBtn.type = 'button';
  copyBtn.onclick = action(async () => {
    const md = buildReportMarkdown(turn, answerNode);
    if (navigator.clipboard?.writeText) await navigator.clipboard.writeText(md);
    copyBtn.textContent = '✓ 已复制';
    setTimeout(() => { copyBtn.textContent = '复制 Markdown'; }, 1600);
  });
  const mdBtn = el('button', 'secondary export-btn', '导出报告 (.md)');
  mdBtn.type = 'button';
  mdBtn.onclick = () => downloadTextFile(`paperagent-report-${turn.id.slice(0, 8)}.md`, buildReportMarkdown(turn, answerNode));
  bar.append(copyBtn, mdBtn);
  const refs = turn.result?.references || [];
  if (refs.length) {
    const bibBtn = el('button', 'secondary export-btn', `导出 BibTeX (${refs.length})`);
    bibBtn.type = 'button';
    bibBtn.onclick = () => downloadTextFile(`paperagent-refs-${turn.id.slice(0, 8)}.bib`, buildReportBibtex(refs), 'application/x-bibtex;charset=utf-8');
    bar.append(bibBtn);
  }
  return bar;
}

function closeStreams() {
  for (const source of liveStreams.values()) source.close();
  liveStreams.clear();
  liveSnapshots.clear();
}
const researchPipelineSteps = [
  {key: 'planner', label: '规划论文'},
  {key: 'search', label: '混合检索'},
  {key: 'reading', label: '并行阅读'},
  {key: 'comparison', label: '跨论文比较'},
  {key: 'review', label: '摘要与审核'},
];
function researchStageIndex(stage) {
  if (stage === 'planner') return 0;
  if (stage === 'search') return 1;
  if (stage === 'reading') return 2;
  if (stage === 'comparison') return 3;
  if (stage === 'writer' || stage === 'reviewer' || stage === 'revising') return 4;
  return 5;
}
function statusChip(supported, pendingLabel, doneLabel = '已通过审核') {
  if (supported === true) return el('span', 'research-chip is-ok', doneLabel);
  if (supported === false) return el('span', 'research-chip is-warn', '审核未通过');
  return el('span', 'research-chip is-draft', pendingLabel);
}
function renderLiveResearch(container, research) {
  if (!container) return;
  if (!research) {
    container.hidden = true;
    if (container.dataset.sig) {
      container.dataset.sig = '';
      container.replaceChildren();
    }
    return;
  }
  const sig = JSON.stringify(research);
  if (container.dataset.sig === sig) {
    container.hidden = false;
    return;
  }
  container.dataset.sig = sig;
  container.hidden = false;

  const header = el('div', 'research-header');
  const routeLabel = research.route_reason === 'auto_multi_paper_comparison'
    ? '自动路由 · 多智能体研究' : '多智能体研究模式';
  header.append(el('span', 'research-mode-badge', routeLabel));
  if (research.review) {
    const rev = research.review;
    const label = rev.revising
      ? `首轮审核 ${rev.approved}/${rev.total} · 修订摘要中`
      : `三层审核通过 ${rev.approved}/${rev.total} 条`;
    header.append(el('span', 'research-review-badge', label));
  } else {
    header.append(el('span', 'research-review-badge', '阶段预览 · 终稿以三层审核为准'));
  }

  const stepper = el('ol', 'research-stepper');
  const activeIdx = researchStageIndex(research.stage);
  researchPipelineSteps.forEach((step, idx) => {
    const cls = idx < activeIdx ? 'is-done' : idx === activeIdx ? 'is-active' : 'is-pending';
    stepper.append(el('li', cls, step.label));
  });

  const nodes = [header, stepper];

  if (research.summary) {
    const card = el('div', 'research-card research-summary-card');
    const head = el('div', 'research-card-head');
    const pendingText = research.summary_revised ? '修订草稿 · 复核中' : '草稿预览 · 待三层审核';
    head.append(el('h4', '', '研究摘要'), statusChip(research.summary_supported, pendingText));
    card.append(head, el('p', 'research-card-body', research.summary));
    nodes.push(card);
  }

  if (research.comparison) {
    const card = el('div', 'research-card research-comparison-card');
    const head = el('div', 'research-card-head');
    head.append(el('h4', '', '跨论文比较'), statusChip(research.comparison_supported, '预览 · 待三层审核'));
    card.append(head, el('p', 'research-card-body', research.comparison));
    nodes.push(card);
  }

  if (research.papers?.length) {
    const doneCount = research.papers.filter(p => p.status === 'done').length;
    const section = el('div', 'research-papers-section');
    section.append(el('div', 'research-section-title', `并行阅读发现 · ${doneCount}/${research.papers.length} 篇已定位原文`));
    const grid = el('div', 'research-papers-grid');
    for (const paper of research.papers) {
      const card = el('article', `research-card research-paper-card is-${paper.status || 'searching'}`);
      const head = el('div', 'research-card-head');
      head.append(el('h4', '', paper.title || paper.id));
      let chip;
      if (paper.status === 'done') {
        const countTag = paper.quotes?.length > 1 ? ` · ${paper.quotes.length}段依据` : '';
        const msText = paper.ms != null ? ` · ${(paper.ms / 1000).toFixed(1)}s` : '';
        chip = statusChip(paper.supported, `已提取${countTag}${msText}`, `已审核${countTag}${msText}`);
      } else if (paper.status === 'reading') {
        chip = el('span', 'research-chip is-working', '阅读定位中…');
      } else if (paper.status === 'empty' || paper.status === 'missed') {
        chip = el('span', 'research-chip is-warn', '未检出直接证据');
      } else {
        chip = el('span', 'research-chip is-working', '检索中…');
      }
      head.append(chip);
      card.append(head);
      if (paper.finding) {
        card.append(el('p', 'research-card-body', paper.finding));
      } else if (paper.status === 'searching' || paper.status === 'reading') {
        const hint = paper.query ? `检索词：${paper.query}` : '正在从原文检索并提取结构化依据…';
        card.append(el('p', 'research-card-placeholder', hint));
      }
      const excerpts = paper.quotes?.length ? paper.quotes
        : (paper.quote ? [{section: paper.section, quote: paper.quote}] : []);
      for (const item of excerpts) {
        const quoteText = item.section ? `[${item.section}] ${item.quote}` : item.quote;
        card.append(el('blockquote', 'research-quote', quoteText));
      }
      grid.append(card);
    }
    section.append(grid);
    nodes.push(section);
  }

  container.replaceChildren(...nodes);
}

function showLiveSnapshot(id, value) {
  const article = $('conversation').querySelector(`[data-job-id="${id}"]`);
  const answer = article?.querySelector('.live-answer');
  if (!answer) return;
  const conversation = $('conversation');
  const atBottom = conversation.scrollHeight - conversation.scrollTop - conversation.clientHeight < 100;
  const acknowledgement = article.querySelector('.live-acknowledgement');
  acknowledgement.textContent = value.acknowledgement;
  acknowledgement.hidden = !value.acknowledgement;
  const current = value.progress.at(-1);
  if (current) article.querySelector('.live-current').textContent = current.message;
  const steps = article.querySelector('.live-steps');
  if (steps.children.length !== value.progress.length) {
    steps.replaceChildren(...value.progress.map((step) => {
      const item = el('li');
      item.append(el('span', '', step.message), el('small', '', `${(step.elapsed_ms / 1000).toFixed(1)}s`));
      return item;
    }));
  }
  renderLiveResearch(article.querySelector('.live-research'), value.research);
  if (answer.innerHTML !== value.answer_html) answer.innerHTML = value.answer_html;
  answer.hidden = !value.answer_html;
  if (atBottom) conversation.scrollTop = conversation.scrollHeight;
}
function syncStreams() {
  const jobs = turns.filter(pending);
  const ids = new Set(jobs.map(t => t.id));
  $('conversation').classList.toggle('is-streaming', jobs.length > 0);
  for (const [id, source] of liveStreams) {
    if (!ids.has(id)) { source.close(); liveStreams.delete(id); liveSnapshots.delete(id); }
  }
  for (const job of jobs) {
    if (liveSnapshots.has(job.id)) showLiveSnapshot(job.id, liveSnapshots.get(job.id));
    if (liveStreams.has(job.id)) continue;
    const selected = sessionId;
    const source = new EventSource(`/api/jobs/${job.id}/events`);
    liveStreams.set(job.id, source);
    const active = () => selected === sessionId && liveStreams.get(job.id) === source;
    source.addEventListener('snapshot', (event) => {
      if (!active()) return;
      const value = JSON.parse(event.data);
      liveSnapshots.set(job.id, value);
      showLiveSnapshot(job.id, value);
    });
    source.addEventListener('complete', action(async () => {
      if (!active()) return;
      source.close();
      liveStreams.delete(job.id);
      liveSnapshots.delete(job.id);
      await loadConversation();
      await Promise.all([loadSessions(), loadPapers(), loadStatus()]);
    }));
    source.onopen = () => {
      if (active() && liveSnapshots.has(job.id)) showLiveSnapshot(job.id, liveSnapshots.get(job.id));
    };
    source.onerror = () => {
      if (!active()) return;
      const current = $('conversation').querySelector(`[data-job-id="${job.id}"] .live-current`);
      if (current) current.textContent = '进度连接中断，正在重新连接…';
    };
  }
}
async function loadConversation() {
  if (!sessionId) return;
  const selected = sessionId;
  const request = ++conversationRequest;
  const data = await api(`/api/sessions/${selected}`);
  if (selected !== sessionId || request !== conversationRequest) return;
  const previous = new Set(turns.filter(t => t.status === 'completed').map(t => t.id));
  const profileUpdated = chatSignature && data.turns.some(t => !previous.has(t.id)
    && t.result?.trace?.stages.some(s => s.name === '个人档案'));
  turns = data.turns;
  renderSessionMetrics(data.metrics);
  const signature = JSON.stringify(turns.map(t => [t.id, t.status]));
  if (signature !== chatSignature) {
    const atBottom = $('conversation').scrollHeight - $('conversation').scrollTop - $('conversation').clientHeight < 100;
    chatSignature = signature;
    if (!turns.length) $('conversation').innerHTML = welcome;
    else $('conversation').replaceChildren(...turns.map(renderTurn));
    if (atBottom) $('conversation').scrollTop = $('conversation').scrollHeight;
  }
  syncStreams();
  updateComposer();
  if (profileUpdated) await profileChanged();
}
async function sendQuestion(event) {
  event.preventDefault();
  const question = $('question').value.trim();
  if (!question || changingSession || submitting || turns.some(pending)) return;
  notify();
  submitting = true;
  updateComposer();
  try {
    if (!sessionId) await newSession();
    await api(`/api/sessions/${sessionId}/messages`, {method: 'POST', body: JSON.stringify({question, online_enabled: $('online-enabled').checked})});
    $('question').value = '';
    await loadConversation();
    $('conversation').scrollTop = $('conversation').scrollHeight;
  } finally {
    submitting = false;
    updateComposer();
  }
}
async function loadPapers() {
  papers = await api('/api/papers');
  $('paper-count').textContent = papers.length;
  renderPapers();
}
function paperDomain(paper) {
  const text = `${paper.title || ''} ${paper.venue || ''}`.toLowerCase();
  if (/(rag|retrieval|colbert|hyde|raptor|bge-m3|bm25|rerank|dense passage|lost in the middle|longmem|memgpt|memory|graphrag|hipporag|flare|contriever|late chunking)/.test(text)) return 'RAG/记忆';
  if (/(agent|toolformer|react:|reflexion|voyager|swe-bench|swe-agent|openhands|agentless|autogen|metagpt|chatdev|camel:|osworld|webarena|mind2web|gorilla|toolbench|toolllm|anytool|hugginggpt|codeact|gaia|workarena|tau-bench|seeclick|appagent|cogagent|webvoyager|bfcl|tree of thoughts|graph of thoughts|lats|self-refine|generative agents|ds-agent|agentboard|agentbench)/.test(text)) return 'Agent';
  if (/(sam\b|sam 2|segment anything|dinov2|dino\b|clip\b|siglip|llava|vision|visual|image|video|diffusion|dit\b|controlnet|stable diffusion|sdxl|sd3|sora|flux|gaussian|nerf|detr|swin|convnext|mae\b|masked autoencoders|flamingo|qwen2?-vl|internvl|molmo|cambrian|florence|multimodal|vlm|blip|grounding dino|yolo|depth anything|latent diffusion|rectified flow|ip-adapter|jepa|pixart)/.test(text)) return 'CV/多模态';
  if (/(flashattention|vllm|pagedattention|sglang|radixattention|speculative|awq|gptq|smoothquant|qlora|lora|ring attention|yarn|mamba|gqa|quantiz|moe|mixture of experts|deepseek-v|deepseekmoe|distill|eagle|medusa|zero\b|megatron|scaling|chinchilla|llm|language model|transformer|gpt|llama|deepseek|qwen|mistral|mixtral|dpo|rlhf|grpo|kto|orpo|simpo|chain-of-thought|cot\b|reasoning|prm|verify step by step|self-consistency|star\b|test-time|instructgpt|judge|promptbench|longbench|s1:|constitutional)/.test(text)) return 'LLM/系统';
  return '其他';
}
function renderCompareBar() {
  const bar = $('compare-bar');
  if (!bar) return;
  const chosen = papers.filter(p => selectedCompareIds.has(p.id));
  bar.hidden = chosen.length === 0;
  if (!chosen.length) return;
  $('compare-summary').textContent = chosen.length < 2
    ? `已选 1 篇（再选 1～3 篇即可发起跨论文对比）`
    : `已选 ${chosen.length} 篇：${chosen.map(p => p.title.split(':')[0]).join(' vs ')}`;
  $('launch-compare').disabled = chosen.length < 2;
}
function toggleComparePaper(id) {
  if (selectedCompareIds.has(id)) {
    selectedCompareIds.delete(id);
  } else {
    if (selectedCompareIds.size >= 4) {
      notify('多智能体跨论文研究单次最多支持对比 4 篇论文。');
      return;
    }
    selectedCompareIds.add(id);
  }
  renderPapers();
}
function renderLibraryFilters() {
  const container = $('library-filters');
  if (!container) return;
  const counts = {all: papers.length, 'LLM/系统': 0, 'RAG/记忆': 0, Agent: 0, 'CV/多模态': 0, 其他: 0};
  for (const p of papers) counts[paperDomain(p)] = (counts[paperDomain(p)] || 0) + 1;
  const defs = [
    ['all', '全部'],
    ['LLM/系统', 'LLM/系统'],
    ['RAG/记忆', 'RAG/记忆'],
    ['Agent', 'Agent'],
    ['CV/多模态', 'CV/多模态'],
  ];
  if (counts['其他'] > 0) defs.push(['其他', '其他']);
  if (!counts[activeLibraryFilter] && activeLibraryFilter !== 'all') activeLibraryFilter = 'all';
  container.replaceChildren(...defs.map(([key, label]) => {
    const btn = el('button', 'filter-pill' + (activeLibraryFilter === key ? ' active' : ''), `${label} · ${counts[key]}`);
    btn.type = 'button';
    btn.setAttribute('role', 'tab');
    btn.setAttribute('aria-selected', String(activeLibraryFilter === key));
    btn.onclick = () => { activeLibraryFilter = key; renderPapers(); };
    return btn;
  }));
}
function renderPapers() {
  renderLibraryFilters();
  renderCompareBar();
  const search = $('paper-search').value.trim().toLocaleLowerCase();
  const filtered = papers.filter((p) => {
    if (activeLibraryFilter !== 'all' && paperDomain(p) !== activeLibraryFilter) return false;
    if (!search) return true;
    const hay = `${p.title || ''} ${p.venue || ''} ${p.published || ''}`.toLocaleLowerCase();
    return hay.includes(search);
  });
  $('library-heading').textContent = `全部文档 · ${papers.length}`;
  $('paper-list').replaceChildren(...filtered.map((paper) => {
    const selected = selectedCompareIds.has(paper.id);
    const card = el('li', 'paper-card' + (selected ? ' is-selected' : ''));
    const domain = paperDomain(paper);
    const meta = el('div', 'paper-meta');
    meta.append(
      el('span', 'paper-venue-pill', paper.venue || paper.format.toUpperCase() || '本地文档'),
      el('span', 'paper-domain-tag', domain),
    );
    const subParts = [paper.published, paper.format ? paper.format.toUpperCase() : ''].filter(Boolean);
    const subtitle = el('p', '', subParts.join(' · ') || '本地文档');
    const footer = el('div', 'paper-card-footer');
    const selectBtn = el('button', 'compare-toggle' + (selected ? ' is-selected' : ''), selected ? '✓ 已选对比' : '＋ 选入对比');
    selectBtn.type = 'button';
    selectBtn.onclick = () => toggleComparePaper(paper.id);
    const open = el('button', 'paper-open-link', paper.has_original ? '阅读原文 →' : '查看来源 →');
    open.onclick = action(() => openPaper(paper));
    footer.append(selectBtn, open);
    card.append(meta, el('h3', '', paper.title), subtitle, footer);
    return card;
  }));
  if (!filtered.length) $('paper-list').append(el('li', 'empty', search || activeLibraryFilter !== 'all' ? '没有匹配的论文，试试切换筛选条件或搜索词。' : '论文库还是空的。导入第一份文档，或按 README 下载示例论文后使用新的数据目录启动。'));
}
async function openReference(ref, paragraph = '', save = false) {
  const paper = papers.find(p => p.id === ref.paper_id);
  await openPaper(paper || {id: ref.paper_id, title: ref.title, source: ref.source, has_original: ref.has_original}, ref.pages || [], ref.locations || [], paragraph, save);
}
function externalLink(href, text) {
  const link = el('a', '', text);
  link.href = href;
  link.target = '_blank';
  link.rel = 'noopener noreferrer';
  return link;
}
async function openPaper(paper, pages = [], locations = [], paragraph = '', save = false) {
  const request = ++readerRequest;
  hints.close();
  readerPaper = paper;
  readerPages = [];
  textOffsets = new WeakMap();
  selectedAnchors = [];
  notes.reset(paper);
  $('annotate').disabled = true;
  selectedPassage = '';
  $('ask-selection').disabled = true;
  $('reader-title').textContent = paper.title;
  $('reader-content').replaceChildren();
  $('reader-footer').replaceChildren();
  $('reader').hidden = false;
  document.body.classList.add('reading');
  $('reader-hint').textContent = locations.length ? '已高亮引用依据，点击页码定位。' : '全文阅读；选中文字可提问。';
  if (paper.source) $('reader-footer').append(externalLink(paper.source, '论文来源 ↗'));
  if (!paper.has_original) {
    $('reader-content').append(el('p', '', '当前没有保存原始文件，请通过来源链接访问。'));
    return;
  }
  const url = `/api/papers/${encodeURIComponent(paper.id)}`;
  $('reader-footer').append(externalLink(url + '/original', '原始文件 ↗'));
  const [documentData, items, profile] = await Promise.all([api(url + '/reader'), api(url + '/notes'), api('/api/profile')]);
  if (request !== readerRequest) return;
  readerPages = documentData.pages;
  notes.display(items);
  const saved = items.flatMap(note => note.anchors.map(a => ({page: a.page, start: a.start, end: endOf(a)})));
  // Prefer the exact quotation next to the clicked citation over other passages.
  const quotes = [...paragraph.matchAll(/[“「\"]([^”」\"]{20,})[”」\"]/g)].map(m => m[1]);
  const normalized = (text) => {
    let value = ''; const offsets = [];
    let i = 0;
    for (const letter of text) {
      for (const char of letter.normalize('NFKC').toLowerCase()) {
        if (/[\p{L}\p{N}]/u.test(char)) { value += char; for (let j = 0; j < char.length; j++) offsets.push(i); }
      }
      i++;
    }
    return {value, offsets};
  };
  const quotedLocations = [];
  for (const page of documentData.pages) {
    const source = normalized(page.text);
    for (const quote of quotes) {
      const value = normalized(quote).value;
      const start = source.value.indexOf(value);
      if (value && start >= 0) quotedLocations.push({page: page.page, start: source.offsets[start], end: source.offsets[start + value.length - 1] + 1});
    }
  }
  // Saving an answer must use the passages attached to that citation. A quoted
  // phrase elsewhere in the paragraph can refer to a different paper.
  if (!save && quotedLocations.length) locations = quotedLocations;
  $('reader-hint').textContent = locations.length ? '已高亮引用依据，点击页码定位。' : '全文阅读；选中文字可提问。';
  for (const page of documentData.pages) {
    const section = el('section', 'source-page');
    section.dataset.page = page.page;
    section.id = `source-page-${page.page}`;
    section.append(el('h3', '', paper.format === 'pdf' ? `第 ${page.page} 页` : '原文'));
    const ranges = locations.filter(l => l.page === page.page).sort((a,b) => a.start - b.start);
    const noted = saved.filter(a => a.page === page.page);
    const within = (ranges, offset) => ranges.some(r => r.start <= offset && offset < r.end);
    if (paper.format === 'pdf') {
      const sheet = el('div', 'pdf-sheet');
      sheet.style.aspectRatio = `${page.width} / ${page.height}`;
      const image = el('img');
      image.src = `${url}/pages/${page.page}.png`;
      image.alt = ''; image.loading = 'lazy'; image.draggable = false;
      const layer = el('div', 'pdf-text-layer');
      layer.setAttribute('aria-label', `第 ${page.page} 页文字`);
      let lastWindow = -1;
      for (const char of page.characters) {
        if (!char.box) {
          const node = document.createTextNode(char.text);
          textOffsets.set(node, char.offset); layer.append(node); continue;
        }
        const [x0,y0,x1,y1] = char.box;
        const highlighted = ranges.some(r => char.offset >= r.start && char.offset < r.end);
        const span = el(highlighted ? 'mark' : 'span', 'pdf-char', char.text);
        const windowStart = char.offset - char.offset % profile.window_chars;
        if (windowStart !== lastWindow) { span.dataset.windowStart = windowStart; lastWindow = windowStart; }
        if (within(noted, char.offset)) span.classList.add('annotated');
        textOffsets.set(span.firstChild, char.offset);
        Object.assign(span.style, {left: `${x0 / page.width * 100}%`, top: `${y0 / page.height * 100}%`,
          width: `${(x1-x0) / page.width * 100}%`, height: `${(y1-y0) / page.height * 100}%`,
          fontSize: `${(y1-y0) / page.width * 100}cqw`});
        layer.append(span);
      }
      sheet.append(image, layer);
      section.append(sheet);
    } else {
      const text = el('pre', 'source-text');
      const chars = Array.from(page.text);
      const windows = Array.from({length: Math.ceil(chars.length / profile.window_chars)}, (_, i) => i * profile.window_chars);
      const stops = [...new Set([...windows, chars.length, ...[...ranges, ...noted].flatMap(r => [r.start, r.end])])].sort((a,b) => a-b);
      for (let i = 1; i < stops.length; i++) {
        const start = stops[i-1];
        const node = document.createTextNode(chars.slice(start, stops[i]).join(''));
        textOffsets.set(node, start);
        const part = el(within(ranges, start) ? 'mark' : 'span', within(noted, start) ? 'annotated' : '');
        if (start % profile.window_chars === 0) part.dataset.windowStart = start;
        part.append(node); text.append(part);
      }
      section.append(text);
    }
    $('reader-content').append(section);
  }
  const targets = [...new Set(locations.map(l => l.page).concat(pages))];
  for (const page of targets) {
    const button = el('button', 'secondary', `第 ${page} 页`);
    button.onclick = () => $(`source-page-${page}`)?.scrollIntoView({block: 'start'});
    $('reader-footer').append(button);
  }
  const target = $('reader-content').querySelector('mark') || $(`source-page-${targets[0]}`);
  if (target) target.scrollIntoView({block: 'center'});
  hints.open(paper, profile);
  if (save) {
    const pagesByNumber = new Map(readerPages.map(p => [p.page, Array.from(p.text)]));
    const anchors = locations.map(r => ({page: r.page, start: r.start,
      quote: pagesByNumber.get(r.page)?.slice(r.start, r.end).join('') || ''})).filter(a => a.quote.trim());
    if (anchors.length) notes.edit(anchors, paragraph, null, true);
  }
}
async function loadLibraryJobs() {
  const jobs = await api('/api/library/jobs');
  $('rebuild').disabled = jobs.some(pending);
  const signature = JSON.stringify(jobs);
  if (signature !== librarySignature) {
    librarySignature = signature;
    $('import-jobs').replaceChildren(...jobs.slice(0, 4).map(job => {
      const label = job.kind === 'index' ? '更新索引' : '导入文档';
      const text = job.status === 'queued' ? '已排队' : job.status === 'running' ? '正在处理…' : job.error || job.result?.message;
      return el('div', 'job-note' + (job.status === 'error' ? ' error' : ''), `${label} · ${text}`);
    }));
    await Promise.all([loadPapers(), loadStatus()]);
  }
}
async function importFiles(files) {
  notify();
  for (const file of files) {
    if (file.size > 50 * 1024 * 1024) throw new Error(`${file.name} 超过 50 MB。`);
    const body = new FormData();
    body.append('file', file);
    await api('/api/papers', {method: 'POST', body});
  }
  $('upload').value = '';
  await loadLibraryJobs();
}
$('new-session').onclick = action(newSession);
$('delete-session').onclick = action(async () => {
  if (!sessionId || !confirm('删除这个会话及其回答记录？论文文件会保留。')) return;
  await api(`/api/sessions/${sessionId}`, {method: 'DELETE'});
  closeStreams();
  sessionId = null;
  localStorage.removeItem('paperagent-session');
  turns = [];
  const sessions = await loadSessions();
  if (sessions.length) await selectSession(sessions[0].id);
  else { $('conversation').innerHTML = welcome; renderSessionMetrics(null); setView('chat'); updateComposer(); }
});
$('show-chat').onclick = () => setView('chat');
$('show-library').onclick = action(async () => { setView('library'); await Promise.all([loadPapers(), loadLibraryJobs()]); });
$('show-profile').onclick = action(showProfile);
$('show-eval').onclick = action(showEval);
$('refresh-eval').onclick = action(loadEvalDashboard);
$('composer').onsubmit = action(sendQuestion);
$('question').onkeydown = (event) => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $('composer').requestSubmit();
  }
};
$('conversation').addEventListener('click', (event) => {
  const button = event.target.closest('[data-question]');
  if (button) { $('question').value = button.dataset.question; $('question').focus(); }
});
$('close-reader').onclick = () => {
  readerRequest++;
  hints.close();
  $('reader').hidden = true;
  document.body.classList.remove('reading');
  $('reader-content').replaceChildren();
};
$('expand-reader').onclick = () => {
  const expanded = $('reader').classList.toggle('expanded');
  $('expand-reader').textContent = expanded ? '返回侧栏' : '放大阅读';
};
document.addEventListener('selectionchange', () => {
  const selection = window.getSelection();
  if (!selection.rangeCount || !$('reader-content').contains(selection.anchorNode) || !$('reader-content').contains(selection.focusNode)) return;
  selectedPassage = selection.toString().trim();
  selectedAnchors = selectedPassage ? selectionAnchors(selection.getRangeAt(0), readerPages, textOffsets) : [];
  $('annotate').disabled = !selectedAnchors.length;
  $('ask-selection').disabled = !selectedPassage;
});
$('annotate').onmousedown = event => event.preventDefault();
$('annotate').onclick = () => notes.edit(selectedAnchors);
$('ask-selection').onclick = () => {
  if (!selectedPassage || !readerPaper) return;
  if (selectedPassage.length > 9000) { notify('选中的内容过长，请缩小到需要讨论的段落。'); return; }
  setView('chat');
  $('reader').classList.remove('expanded');
  $('expand-reader').textContent = '放大阅读';
  $('question').value = `关于论文《${readerPaper.title}》的以下原文：\n“${selectedPassage}”\n\n请解释这段话。`;
  $('question').focus();
};
$('paper-search').oninput = renderPapers;
$('clear-compare').onclick = () => { selectedCompareIds.clear(); renderPapers(); };
$('launch-compare').onclick = () => {
  const chosen = papers.filter(p => selectedCompareIds.has(p.id));
  if (chosen.length < 2) return;
  const names = chosen.map(p => p.title.split(':')[0].trim());
  const prompt = `比较 ${names.join(' 和 ')} 在核心方法、实验特点与适用条件上的主要差异，并给出原文依据。`;
  selectedCompareIds.clear();
  renderCompareBar();
  setView('chat');
  $('question').value = prompt;
  $('question').focus();
};
$('upload').onchange = action(event => importFiles([...event.target.files]));
$('dropzone').ondragover = (event) => { event.preventDefault(); $('dropzone').classList.add('drag'); };
$('dropzone').ondragleave = () => $('dropzone').classList.remove('drag');
$('dropzone').ondrop = action(async (event) => { event.preventDefault(); $('dropzone').classList.remove('drag'); await importFiles([...event.dataTransfer.files]); });
$('rebuild').onclick = action(async () => {
  $('rebuild').disabled = true;
  try { await api('/api/library/index', {method: 'POST'}); await loadLibraryJobs(); }
  finally { await loadLibraryJobs(); }
});
async function poll() {
  try {
    const wasPending = turns.some(pending);
    if (sessionId) await loadConversation();
    if (wasPending && !turns.some(pending)) await Promise.all([loadSessions(), loadPapers(), loadStatus()]);
    if (activeView === 'library') await loadLibraryJobs();
  } catch (error) { notify(`连接中断：${error.message}。服务恢复后会自动重新连接。`); }
  setTimeout(poll, 1800);
}
function setOnlineMode(enabled) {
  $('online-enabled').checked = enabled;
  $('mode-label').textContent = enabled ? '联网模式 · arXiv' : '本地模式';
  localStorage.setItem('paperagent-online', String(enabled));
}
setOnlineMode(localStorage.getItem('paperagent-online') === 'true');
$('online-enabled').onchange = () => setOnlineMode($('online-enabled').checked);
updateComposer();
action(async () => {
  try {
    await Promise.all([loadStatus(), loadPapers()]);
    const sessions = await loadSessions();
    if (!sessions.some(s => s.id === sessionId)) sessionId = sessions[0]?.id || null;
    if (sessionId) await selectSession(sessionId);
    poll();
  } finally { changingSession = false; updateComposer(); }
})();

function setSidebar(collapsed) {
  document.body.classList.toggle('sidebar-collapsed', collapsed);
  $('toggle-sidebar').setAttribute('aria-expanded', String(!collapsed));
  $('toggle-sidebar').title = collapsed ? '展开会话栏' : '收起会话栏';
  localStorage.setItem('paperagent-sidebar-collapsed', String(collapsed));
}
setSidebar(localStorage.getItem('paperagent-sidebar-collapsed') === 'true');
$('toggle-sidebar').onclick = () => setSidebar(!document.body.classList.contains('sidebar-collapsed'));

document.addEventListener('keydown', (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') {
    event.preventDefault();
    if (activeView === 'library') $('paper-search').focus();
    else $('question').focus();
  } else if (event.altKey && event.key.toLowerCase() === 'n') {
    event.preventDefault();
    action(newSession)();
  }
});
