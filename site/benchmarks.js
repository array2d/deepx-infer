export function readRuns(database) {
  const [table] = database.exec('SELECT * FROM inference_benchmark ORDER BY started_at_utc DESC')
  if (!table) return []
  return table.values.map(values => Object.fromEntries(table.columns.map((key, index) => [key, values[index]])))
}

export const metrics = [
  { name: 'Throughput', short: 'Throughput', key: 'output_tokens_per_second', unit: 'tok/s', label: 'Total output tokens per second' },
  { name: 'Decode speed', short: 'Decode', key: 'median_request_decode_tokens_per_second', unit: 'tok/s', label: 'Median decode speed per request' },
  { name: 'Time to first token', short: 'First token', key: 'median_time_to_first_token_milliseconds', unit: 'ms', label: 'Median time to first token per request' },
  { name: 'Request latency', short: 'Latency', key: 'median_request_latency_milliseconds', unit: 'ms', label: 'Median end-to-end request latency' }
]

export function seriesName(run) {
  return run.engine === 'SGLang' ? run.engine + ' · ' + run.attention_backend : run.engine
}

export function compareRuns(runs, metric) {
  const series = new Map()
  for (const run of runs) {
    if (run.requests !== run.successful_requests || !run.requests || !Number.isFinite(run[metric.key])) continue
    const name = seriesName(run)
    if (!series.has(name)) series.set(name, new Map())
    const points = series.get(name)
    const current = points.get(run.concurrency)
    if (!current || run.started_at_utc > current.started_at_utc) points.set(run.concurrency, run)
  }
  return series
}

export function ranking(series, concurrency, metric) {
  const direction = metric.unit === 'ms' ? 1 : -1
  return Array.from(series.values(), points => points.get(concurrency))
    .filter(Boolean).sort((left, right) => direction * (left[metric.key] - right[metric.key]))
}

export function workloadKey(run) {
  return [run.input_tokens_per_request, run.output_tokens_per_request, run.weight_format, run.model_sha256,
    run.tokenizer_sha256, run.context_limit_tokens, run.temperature, run.prefix_reuse_enabled,
    run.speculative_tokens, run.benchmark_tool, run.workload, run.measurement_method].join('\u241f')
}

export function requestTimings(run) {
  const [header, ...rows] = (run.request_timings_microseconds ?? '').trim().split(/\r?\n/)
  if (header !== 'task,start,first_content,last_content,end') return []
  return rows.map(line => line.split(',').map(Number))
}
