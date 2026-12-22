export function readRuns(database) {
  const [table] = database.exec('SELECT * FROM inference_benchmark ORDER BY coalesce(started_at_utc, result_at_utc) DESC, trial')
  if (!table) return []
  return table.values.map(values => Object.fromEntries(table.columns.map((key, index) => [key, values[index]])))
}

export const metrics = [
  { name: 'Throughput', short: 'Throughput', key: 'output_tokens_per_second', unit: 'tok/s', label: 'Total output tokens per second' },
  { name: 'Decode speed', short: 'Decode', key: 'median_request_decode_tokens_per_second', unit: 'tok/s', label: 'Median decode speed per request' },
  { name: 'Time to first token', short: 'First token', key: 'median_time_to_first_token_milliseconds', unit: 'ms', label: 'Median time to first token per request' },
  { name: 'Request latency', short: 'Latency', key: 'median_request_latency_milliseconds', unit: 'ms', label: 'Median end-to-end request latency' }
]

export function comparableRuns(runs) {
  const complete = runs.filter(run =>
    run.benchmark_category === 'comparison' && run.measurement_scope === 'streaming_end_to_end' &&
    run.workload_sha256 && run.requests > 0 && run.requests === run.successful_requests &&
    run.total_input_tokens === run.requests * run.input_tokens_per_request &&
    run.total_output_tokens === run.requests * run.output_tokens_per_request &&
    metrics.every(metric => Number.isFinite(run[metric.key])))
  const engines = new Map()
  for (const run of complete) {
    const key = workloadKey(run)
    if (!engines.has(key)) engines.set(key, new Set())
    engines.get(key).add(run.engine)
  }
  return complete.filter(run => engines.get(workloadKey(run)).size >= 2)
}

export const measurementTime = run => run.started_at_utc ?? run.result_at_utc

export function seriesName(run) {
  if (run.engine === 'SGLang') return run.engine + ' · ' + run.attention_backend
  if (run.engine === 'vLLM' && run.cuda_graph_enabled === 0) return 'vLLM · Eager'
  return run.engine
}

export function compareRuns(runs, metric) {
  const series = new Map()
  for (const run of runs) {
    if (run.requests !== run.successful_requests || !run.requests || !Number.isFinite(run[metric.key])) continue
    const name = seriesName(run)
    if (!series.has(name)) series.set(name, new Map())
    const points = series.get(name)
    const current = points.get(run.concurrency)
    if (!current || measurementTime(run) > measurementTime(current[0])) points.set(run.concurrency, [run])
    else if (run.trial && run.benchmark_report_sha256 === current[0].benchmark_report_sha256) current.push(run)
  }
  for (const points of series.values()) {
    for (const [load, trials] of points) {
      trials.sort((left, right) => left[metric.key] - right[metric.key])
      points.set(load, trials[Math.floor(trials.length / 2)])
    }
  }
  return series
}

export function ranking(series, concurrency, metric) {
  const direction = metric.unit === 'ms' ? 1 : -1
  return Array.from(series.values(), points => points.get(concurrency))
    .filter(Boolean).sort((left, right) => direction * (left[metric.key] - right[metric.key]))
}

export function workloadKey(run) {
  return [workloadFamily(run), run.concurrency, run.requests, run.workload_sha256].join('\u241f')
}

export function workloadFamily(run) {
  return [run.model, run.model_revision, run.model_sha256, run.tokenizer_sha256, run.weight_format,
    run.graphics_processor, run.graphics_processor_count, run.device_memory_mebibytes,
    run.task_type, run.input_tokens_per_request, run.output_tokens_per_request, run.temperature,
    run.prefix_reuse_enabled, run.benchmark_tool, run.measurement_method, run.measurement_scope,
    run.benchmark_category, run.optimization_mode].join('\u241f')
}

export function matchingRuns(runs, selected) {
  const groups = Map.groupBy(runs, run => run.concurrency)
  return Array.from(groups, ([load, rows]) => {
    if (load === selected.concurrency) return rows.filter(row => workloadKey(row) === workloadKey(selected))
    return new Set(rows.map(workloadKey)).size === 1 ? rows : []
  }).flat()
}

export function requestTimings(run) {
  const [header, ...rows] = (run.request_timings_microseconds ?? '').trim().split(/\r?\n/)
  if (!header) return []
  const timings = rows.map(line => line.split(',').map(Number))
  switch (header) {
    case 'task,start,first_content,last_content,end':
      return timings.map(([task, start, first, last, end]) => ({ task, start, first, last, end }))
    case 'index,queue,first,completion':
      return timings.map(([task, queue, first, end]) => ({ task, start: 0, queue, first, end }))
    default: throw new Error('Unknown request timing columns: ' + header)
  }
}
