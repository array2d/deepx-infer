import { readRuns, compareRuns, metricsFor as measurements, measurementTime, ranking, seriesName, measurementGroup, workloadFamily, matchingRuns, requestTimings } from './benchmarks.js'

const byId = id => document.getElementById(id)
const chinese = new URLSearchParams(location.search).get('lang') === 'zh'
const language = (english, translation) => chinese ? translation : english

const translations = {
  output_tokens_per_second: ['吞吐量', '吞吐量', '每秒输出的 token 总数'],
  median_request_decode_tokens_per_second: ['解码速度', '解码速度', '单请求解码速度中位数'],
  median_time_to_first_token_milliseconds: ['首个 token 延迟', '首字延迟', '单请求首个 token 延迟中位数'],
  median_request_latency_milliseconds: ['请求延迟', '请求延迟', '单请求端到端延迟中位数'],
  decode_tokens_per_second: ['批量解码', '批量解码', '整个批次的解码吞吐量，排除首个 token'],
  prefill_tokens_per_second: ['预填充', '预填充', '分段预填充吞吐量']
}

const metricsFor = run => measurements(run).map(metric => {
  const [name, short, label] = translations[metric.key]
  return chinese ? { ...metric, name, short, label } : metric
})

function preferences() {
  const root = document.documentElement
  if (chinese) {
    root.lang = 'zh-CN'
    document.title = '推理性能测试 · deepx-infer'
    for (const node of document.querySelectorAll('[data-zh]')) node.textContent = node.dataset.zh
    Object.assign(byId('language'), { href: './', lang: 'en', textContent: 'English' })
    byId('search').placeholder = '搜索引擎、后端或提交'
    byId('database').ariaLabel = '下载 SQLite'
    byId('theme').ariaLabel = '切换明暗主题'
    byId('close').ariaLabel = '关闭测试详情'
    byId('status').textContent = '正在读取测试数据…'
  }
}

const whole = new Intl.NumberFormat('en-US')
const number = new Intl.NumberFormat('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })
const numericOrder = new Intl.Collator('en', { numeric: true })
const colors = new Map([
  ['deepx-infer', 'var(--chart-1)'], ['vLLM', 'var(--chart-2)'], ['SGLang · Triton', 'var(--chart-3)'], ['SGLang · torch_native', 'var(--chart-4)']
])
const versions = run => run.engine_tag || run.engine_commit?.slice(0, 7) || '—'
const displayTime = run => new Date(measurementTime(run)).toLocaleString(language('en-US', 'zh-CN'), {
  timeZone: 'UTC', month: 'short', day: 'numeric', year: 'numeric', hour: '2-digit', minute: '2-digit', second: '2-digit', hourCycle: 'h23'
})
const color = run => colors.get(seriesName(run))
const format = value => Number.isFinite(value) ? number.format(value) : '—'
const hardware = run => run.graphics_processor_count + ' × ' + run.graphics_processor.replace(/^NVIDIA (GeForce )?/, '') +
  (run.device_memory_mebibytes ? ' · ' + Math.round(run.device_memory_mebibytes / 1024) + ' GiB' : '')
const tasks = {
  arithmetic: language('Arithmetic', '算术'),
  coding: language('Coding', '代码编写'),
  information_retrieval: language('Information retrieval', '信息检索'),
  integer_enumeration: language('Integer enumeration', '整数枚举')
}
const measurementsByGroup = {
  calibrated_batch: language('Calibrated batch', '自适应候选数'),
  coding_turn: language('Coding turn', '多轮代码任务'),
  decode_only: language('Decode only', '仅解码'),
  disaggregated_prefill_decode: language('Split prefill and decode', '预填充与解码分离'),
  dual_node: language('Dual node', '双节点对照'),
  failed_semantic_probe: language('Failed readiness check', '就绪检查失败'),
  fixed_batch: language('Fixed batch', '固定批次'),
  mixed_schedule: language('Mixed scheduling', '混合调度'),
  segmented_context: language('Segmented context', '分段上下文'),
  single_node_continuous: language('Single node · continuous', '单节点连续调度'),
  single_node_serial: language('Single node · serial', '单节点串行'),
  streaming_end_to_end: language('End-to-end streaming', '端到端流式')
}

function configuration(run) {
  if (run.measurement_scope === 'streaming_end_to_end') return run.benchmark_tool.split('/').at(-1)
  if (run.measurement_scope === 'mixed_schedule' || run.measurement_scope === 'coding_turn') return run.workload
  if (run.workload.startsWith('Single request, prefill ')) return run.workload.slice('Single request, '.length)
  return [
    run.temperature ? language('Temperature ', '温度 ') + run.temperature : language('Greedy', '贪心'),
    run.speculative_tokens ? run.speculative_tokens + language(' candidates', ' 个候选') : '',
    run.prefix_reuse_enabled ? language('prefix reuse', '前缀复用') : ''
  ].filter(Boolean).join(' · ')
}

const engineLabel = run => run.engine === 'SGLang' ? run.engine : seriesName(run)

function element(tag, className, text) {
  const node = document.createElement(tag)
  if (className) node.className = className
  if (text != null) node.textContent = text
  return node
}

function button(text, action, className) {
  const node = element('button', className, text)
  node.onclick = action
  return node
}

function marker(run) {
  const dot = element('i', 'marker')
  dot.style.background = color(run)
  return dot
}

function commitLink(run) {
  const link = element('a', 'version', versions(run))
  if (/^[\w.-]+\/[\w.-]+$/.test(run.engine_repository) && /^[a-f\d]{40}$/i.test(run.engine_commit)) {
    link.href = 'https://github.com/' + run.engine_repository + '/commit/' + run.engine_commit
    link.title = run.engine_commit
  }
  return link
}

function showDetails(run) {
  const metrics = metricsFor(run)
  byId('detail-title').replaceChildren(marker(run), engineLabel(run), commitLink(run))
  const content = byId('detail-content')
  content.replaceChildren(element('p', '', run.model + ' · ' + displayTime(run) + ' UTC'))
  const measurements = element('div', 'measurements')
  for (const metric of metrics) {
    const tile = element('div', '', metric.name)
    tile.append(element('strong', '', format(run[metric.key]) + ' ' + metric.unit))
    measurements.append(tile)
  }
  content.append(measurements)
  const timings = requestTimings(run)
  if (timings.length) {
    const timeline = element('div', 'timeline')
    const duration = Math.max(...timings.map(row => row.end))
    const scale = value => value / duration * 100 + '%'
    for (const { task, start, queue, first, last, end } of timings) {
      const line = element('div', 'request')
      const range = element('span', 'range')
      const waiting = element('i', 'waiting')
      const decoding = element('i', 'decoding')
      if (queue != null) {
        const queued = element('i', 'queued')
        queued.style.width = scale(queue)
        range.append(queued)
      }
      waiting.style.marginLeft = scale(start)
      waiting.style.width = scale(first - (queue ?? start))
      decoding.style.width = scale((last ?? end) - first)
      range.append(waiting, decoding)
      line.title = language('Time to first token ', '首个 token 延迟 ') + format((first - start) / 1000) + ' ms'
      line.append('#' + task, range, format((end - start) / 1000000) + ' s')
      timeline.append(line)
    }
    const legend = element('div', 'legend')
    const queued = timings[0].queue != null
    if (queued) legend.append(element('i', 'queued'), language('Queue', '排队'))
    legend.append(element('i', 'waiting'), language('Start to first token', '启动至首个 token'), element('i', 'decoding'),
      queued ? language('First token to completion', '首个 token 至完成') : language('Decode', '解码'))
    content.append(element('h3', '', language('Request timeline', '请求时间线')), legend, timeline)
  }
  const fields = element('dl')
  for (const [name, value] of Object.entries(run)) {
    if (value == null || metrics.some(metric => metric.key === name)) continue
    fields.append(element('dt', '', name.replaceAll('_', ' ')), element('dd', '', value))
  }
  content.append(element('h3', '', language('Run details', '测试详情')), fields)
  byId('details').showModal()
  content.scrollTop = 0
}

function drawRanking(rows, metric) {
  const chart = byId('ranking')
  const lower = metric.unit === 'ms'
  byId('direction').textContent = lower ? language('↓ Lower is better', '↓ 越低越好') : language('↑ Higher is better', '↑ 越高越好')
  byId('ranking-caption').textContent = metric.label + ' (' + metric.unit + ')'
  chart.replaceChildren()
  if (!rows.length) {
    chart.textContent = language('No complete measurements for this selection.', '该条件下没有完整测试。')
    return
  }
  const maximum = Math.max(...rows.map(run => run[metric.key]))
  for (const run of rows) {
    const row = button('', () => showDetails(run), 'rank')
    const label = element('span', 'engine', engineLabel(run))
    label.append(element('small', '', run.attention_backend))
    const score = run.output_validation.match(/^(\d+\/\d+) strict sequence and spacing matches/)
    if (score) label.append(element('small', 'quality', language('Exact format ', '严格格式匹配 ') + score[1]))
    const bar = element('span', 'bar')
    bar.style.backgroundColor = color(run)
    bar.style.width = (maximum ? 100 * run[metric.key] / maximum : 0) + '%'
    const track = element('span', 'track')
    track.append(bar)
    row.append(label, track, element('strong', '', format(run[metric.key])))
    row.title = 'Inspect ' + seriesName(run) + ' · ' + versions(run)
    chart.append(row)
  }
}

function drawScaling(series, loads, metric, active, select) {
  const chart = byId('scaling')
  const entries = Array.from(series).sort(([a], [b]) => {
    const order = Array.from(colors.keys())
    return order.indexOf(a) - order.indexOf(b)
  })
  byId('unit').textContent = metric.unit
  byId('scaling-caption').textContent = language('Latest complete run per concurrency, median of repeated trials', '每个并发数取最近一组完整测试，重复测试取中位数')
  chart.replaceChildren()
  if (!entries.length) return
  const values = entries.flatMap(([, points]) => Array.from(points.values(), run => run[metric.key]))
  const maximum = Math.max(...values) || 1
  const magnitude = 10 ** Math.floor(Math.log10(maximum / 4))
  const step = Math.ceil(maximum / 4 / magnitude) * magnitude
  const graph = element('div', 'graph')
  const grid = element('div', 'grid')
  for (let tick = 4; tick >= 0; tick--) {
    const line = element('span', '', Number((step * tick).toPrecision(5)).toLocaleString('en-US'))
    grid.append(line)
  }
  const groups = element('div', 'groups')
  for (const load of loads) {
    const cluster = element('div', 'cluster')
    const caption = button(load, () => select(load), 'tick')
    caption.ariaLabel = 'Compare ' + load + ' concurrent requests'
    caption.ariaPressed = load === active
    cluster.append(caption)
    for (const [name, points] of entries) {
      const run = points.get(load)
      if (!run) {
        cluster.append(element('span', 'column'))
        continue
      }
      const column = button('', () => showDetails(run), 'column')
      const height = 100 * run[metric.key] / (step * 4)
      const value = format(run[metric.key])
      column.style.height = height + '%'
      column.style.background = color(run)
      column.ariaLabel = name + ', concurrency ' + load + ', ' + value + ' ' + metric.unit
      column.dataset.value = value
      cluster.append(column)
    }
    groups.append(cluster)
  }
  const legend = element('div', 'legend')
  for (const [name, points] of entries) {
    const item = element('span')
    item.append(marker(points.values().next().value), name)
    legend.append(item)
  }
  graph.append(grid, groups)
  chart.append(graph, legend)
}

function historyTable(metrics) {
  const columns = [
    [language('Engine', '引擎'), 'engine'], [language('Version', '版本'), 'engine_commit'], ...metrics.map(metric => [metric.short, metric.key]),
    [language('Time (UTC)', '时间 (UTC)'), 'time']
  ]
  byId('columns').replaceChildren()
  let order = 'time'
  let direction = -1
  let rows = []
  const search = byId('search')
  function render() {
    const query = search.value.toLowerCase().trim()
    const matches = rows.filter(run => [seriesName(run), run.attention_backend, run.engine_commit, run.engine_tag]
      .join(' ').toLowerCase().includes(query))
    const numeric = metrics.some(metric => metric.key === order)
    const value = run => order === 'time' ? measurementTime(run) : order === 'engine_commit' ? versions(run) : run[order]
    matches.sort((a, b) => direction * (numeric ? value(a) - value(b) : numericOrder.compare(value(a), value(b))))
    byId('count').textContent = matches.length
    byId('empty').hidden = matches.length > 0
    const body = byId('runs')
    body.replaceChildren()
    for (const run of matches) {
      const row = element('tr')
      const engine = button('', () => showDetails(run), 'row-name')
      engine.append(marker(run), engineLabel(run), run.trial ? language(' · trial ', ' · 轮次 ') + run.trial : '', element('small', '', run.attention_backend))
      const first = element('td')
      first.append(engine)
      const version = element('td')
      version.append(commitLink(run))
      row.append(first, version)
      for (const metric of metrics) {
        const cell = element('td', '', format(run[metric.key]))
        cell.append(element('small', '', ' ' + metric.unit))
        row.append(cell)
      }
      const date = element('td', '', displayTime(run))
      date.append(element('span', 'chevron', '›'))
      row.append(date)
      row.onclick = event => {
        if (!event.target.closest('a, button')) showDetails(run)
      }
      body.append(row)
    }
    for (const column of byId('columns').children) {
      column.ariaSort = column.dataset.key === order ? (direction === -1 ? 'descending' : 'ascending') : 'none'
    }
  }
  for (const [name, key] of columns) {
    const header = element('th')
    header.dataset.key = key
    header.append(button(name, () => {
      direction = order === key ? -direction : (key.endsWith('milliseconds') || key === 'engine' ? 1 : -1)
      order = key
      render()
    }))
    byId('columns').append(header)
  }
  search.oninput = render
  return selection => {
    rows = selection
    render()
  }
}

function filter(id, runs, key, label, preferred) {
  const select = byId(id)
  const groups = Map.groupBy(runs, key)
  const choices = Array.from(groups, ([value, rows]) => [label(rows[0]), value, new Set(rows.map(seriesName)).size])
  choices.sort(([a], [b]) => numericOrder.compare(a.replaceAll(',', ''), b.replaceAll(',', '')))
  const previous = groups.has(select.value) ? select.value : preferred ?? choices.reduce((best, next) => next[2] > best[2] ? next : best)[1]
  select.replaceChildren(...choices.map(([name, value]) => {
    const duplicated = choices.some(([other, id]) => name === other && id !== value)
    const tokenizer = groups.get(value)[0].tokenizer_sha256?.slice(0, 7) || '—'
    return new Option(duplicated ? name + ' · tokenizer ' + tokenizer : name, value)
  }))
  select.value = previous
  select.title = select.selectedOptions[0].text
  return groups.get(select.value)
}

function dashboard(runs) {
  let renderTable, selectedMetric, metrics
  let concurrency = 1
  for (const name of new Set(runs.map(seriesName))) {
    if (!colors.has(name)) colors.set(name, 'hsl(' + colors.size * 137.5 % 360 + ' 57% 48%)')
  }
  const requests = runs.reduce((total, run) => total + run.requests, 0)
  byId('summary').textContent = whole.format(runs.length) + language(' runs · ', ' 次测试 · ') + whole.format(requests) + language(' requests', ' 个请求')
  byId('updated').textContent = language('Latest run · ', '最近测试 · ') + displayTime(runs[0]) + ' UTC'

  function changeConcurrency(value) {
    concurrency = value
    update()
  }

  function update(changeWorkload = false) {
    const categories = filter('category', runs, run => run.benchmark_category, run => run.benchmark_category === 'comparison'
      ? language('Engine comparison', '引擎横评') : language('Regression', '内部回归'), 'comparison')
    const modes = filter('mode', categories, run => run.optimization_mode, run => run.optimization_mode === 'baseline'
      ? language('Baseline', '基线') : language('Optimized', '开启优化'))
    const models = filter('model', modes, run => run.model, run => run.model)
    const devices = filter('hardware', models, hardware, hardware)
    const byTask = filter('task', devices, run => run.task_type, run => tasks[run.task_type])
    const byInput = filter('input', byTask, run => String(run.input_tokens_per_request), run => whole.format(run.input_tokens_per_request))
    const byOutput = filter('output', byInput, run => String(run.output_tokens_per_request), run => whole.format(run.output_tokens_per_request))
    const byMeasurement = filter('measurement', byOutput, measurementGroup, run => measurementsByGroup[measurementGroup(run)])
    const family = filter('workload', byMeasurement, workloadFamily, configuration)
    const loads = [...new Set(family.map(run => run.concurrency))].sort((a, b) => a - b)
    if (!loads.includes(concurrency)) concurrency = loads[0]
    const comparison = byId('category').value === 'comparison'
    const current = family.filter(run => run.concurrency === concurrency)
    byId('fingerprints').hidden = !comparison || new Set(current.map(run => run.workload_sha256)).size < 2
    const selected = comparison ? filter('fingerprint', current, run => run.workload_sha256, run => run.workload_sha256.slice(0, 12)) : current
    const selection = comparison ? matchingRuns(family, selected[0]) : family
    const engines = new Set(selected.map(run => run.engine))
    const missing = ['deepx-infer', 'SGLang', 'vLLM'].filter(engine => !engines.has(engine))
    byId('coverage').hidden = !comparison
    byId('coverage').textContent = comparison ? [
      language('Engines measured ', '已测引擎 ') + engines.size + '/3',
      missing.length ? language('No matching result for ', '缺少同条件结果 ') + missing.join(', ') : '',
      'SHA-256 ' + selected[0].workload_sha256.slice(0, 12)
    ].filter(Boolean).join(' · ') : ''
    byId('ranking-title').textContent = !comparison ? language('Regression results', '回归结果') :
      engines.size === 1 ? language('Single engine', '单引擎实测') : language('Engine ranking', '引擎排名')
    if (changeWorkload) {
      metrics = metricsFor(selection[0])
      selectedMetric = metrics.find(metric => metric.key === selectedMetric?.key) ?? metrics[0]
      renderTable = historyTable(metrics)
      byId('metrics').replaceChildren(...metrics.map(metric => {
        const option = button('', () => {
          selectedMetric = metric
          update()
        })
        option.append(element('span', 'long', metric.name), element('span', 'short', metric.short))
        option.ariaLabel = metric.name
        return option
      }))
    }
    byId('concurrency').replaceChildren(...loads.map(load => {
      const option = button(load, () => changeConcurrency(load))
      option.ariaPressed = load === concurrency
      return option
    }))
    renderTable(selection.filter(run => run.concurrency === concurrency))
    byId('performance').hidden = !metrics.length
    byId('failure').hidden = Boolean(metrics.length)
    if (!metrics.length) {
      byId('failure').textContent = selection[0].engine + language(' failed before generation. ', ' 在生成前失败。') + selection[0].output_validation
      return
    }
    const series = compareRuns(selection, selectedMetric)
    drawRanking(ranking(series, concurrency, selectedMetric), selectedMetric)
    drawScaling(series, loads.filter(load => selection.some(run => run.concurrency === load)), selectedMetric, concurrency, changeConcurrency)
    Array.from(byId('metrics').children).forEach((item, index) => { item.ariaPressed = metrics[index] === selectedMetric })
  }

  for (const select of document.querySelectorAll('.filters select')) select.onchange = () => update(true)
  byId('close').onclick = () => byId('details').close()
  byId('details').onclick = event => {
    if (event.target === byId('details')) byId('details').close()
  }
  update(true)
  byId('status').hidden = true
  byId('dashboard').hidden = false
}

async function start() {
  const [sqlite, response] = await Promise.all([
    window.initSqlJs({ locateFile: () => 'sqlite.wasm' }),
    fetch(byId('database').href)
  ])
  if (!response.ok) throw new Error('Database request failed (' + response.status + ')')
  const database = new sqlite.Database(new Uint8Array(await response.arrayBuffer()))
  const runs = readRuns(database)
  database.close()
  if (!runs.length) throw new Error('The benchmark table is empty')
  dashboard(runs)
}

preferences()
window.addEventListener('DOMContentLoaded', () => start().catch(error => {
  byId('status').textContent = language('Could not load benchmarks. ', '读取测试数据失败。') + error.message
}))
