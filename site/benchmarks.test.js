import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import initialize from 'sql.js'
import { readRuns, metrics, comparableRuns, measurementTime, compareRuns, ranking, workloadFamily, workloadKey, matchingRuns, requestTimings, seriesName } from './benchmarks.js'

test('the published SQLite snapshot opens and exposes the benchmark columns', async () => {
  const sqlite = await initialize()
  const database = new sqlite.Database(readFileSync('../benchmark/sqlitedb'))
  assert.equal(database.exec('PRAGMA quick_check')[0].values[0][0], 'ok')
  const columns = database.exec("SELECT name FROM pragma_table_info('inference_benchmark') WHERE [notnull] = 1")[0].values.flat()
  assert.ok(columns.includes('task_type'))
  const runs = readRuns(database)
  assert.ok(runs.length)
  assert.equal(comparableRuns(runs).length, runs.length)
  for (const run of runs) {
    assert.ok(run.task_type.trim() && run.workload.trim())
    assert.ok(seriesName(run))
    assert.ok(['comparison', 'regression'].includes(run.benchmark_category))
    assert.ok(['baseline', 'optimized'].includes(run.optimization_mode))
    if (run.benchmark_category === 'comparison') assert.match(run.workload_sha256, /^[a-f0-9]{64}$/)
    if (run.request_timings_microseconds) assert.equal(requestTimings(run).length, run.requests)
    assert.ok(Number.isFinite(Date.parse(measurementTime(run))))
    for (const { key } of metrics) assert.ok(Number.isFinite(run[key]), key)
  }
  database.close()
})

const baseline = {
  engine: 'deepx-infer', started_at_utc: '2026-01-01', requests: 4, successful_requests: 4,
  output_tokens_per_second: 30, median_request_latency_milliseconds: 200, concurrency: 4
}
const runs = [
  baseline, { ...baseline, started_at_utc: '2026-01-02', output_tokens_per_second: 20 },
  { ...baseline, started_at_utc: '2026-01-03', successful_requests: 3 },
  { ...baseline, engine: 'SGLang', attention_backend: 'Triton', median_request_latency_milliseconds: 250 },
  { ...baseline, engine: 'SGLang', attention_backend: 'torch_native', output_tokens_per_second: 10 },
  { ...baseline, concurrency: 1 }
]

test('ranking uses the latest complete measurement and separates backends and concurrency', () => {
  const series = compareRuns(runs, metrics[0])
  assert.deepEqual(ranking(series, 4, metrics[0]), [runs[3], runs[1], runs[4]])
  assert.deepEqual(ranking(series, 1, metrics[0]), [runs[5]])
  assert.equal(ranking(compareRuns(runs, metrics[3]), 4, metrics[3]).at(-1), runs[3])
})

test('only complete results from distinct engines under identical conditions qualify', () => {
  const run = {
    ...baseline, benchmark_category: 'comparison', measurement_scope: 'streaming_end_to_end',
    median_request_decode_tokens_per_second: 21, median_time_to_first_token_milliseconds: 65,
    input_tokens_per_request: 128, output_tokens_per_request: 64, total_input_tokens: 512, total_output_tokens: 256,
    workload_sha256: 'a'.repeat(64)
  }
  const other = { ...run, engine: 'vLLM' }
  const variants = [run, { ...run, attention_backend: 'other' }, { ...run, trial: 2 }]
  assert.deepEqual(comparableRuns(variants), [])
  assert.deepEqual(comparableRuns([run, other]), [run, other])
  for (const changes of [
    { successful_requests: 3 }, { total_output_tokens: 255 }, { median_request_latency_milliseconds: null },
    { workload_sha256: 'b'.repeat(64) }, { concurrency: 1 }, { model_sha256: 'different' },
    { optimization_mode: 'optimized' }, { graphics_processor_count: 2 }, { measurement_method: 'other' },
    { benchmark_category: 'regression' }
  ]) assert.deepEqual(comparableRuns([run, { ...other, ...changes }]), [])
})

test('comparison requires identical ordered inputs at each concurrency and separates modes', () => {
  const run = { ...baseline, benchmark_category: 'comparison', optimization_mode: 'baseline', workload_sha256: 'a'.repeat(64) }
  const other = { ...run, engine: 'vLLM', workload: 'different description' }
  const reordered = { ...other, workload_sha256: 'b'.repeat(64) }
  const single = { ...other, concurrency: 1, workload_sha256: 'c'.repeat(64) }
  assert.equal(workloadKey(run), workloadKey(other))
  assert.notEqual(workloadKey(run), workloadKey(reordered))
  assert.equal(workloadFamily(run), workloadFamily(single))
  assert.deepEqual(matchingRuns([run, other, reordered, single], run), [run, other, single])
  assert.deepEqual(matchingRuns([run, other, reordered, single], single), [single])
  for (const key of ['optimization_mode', 'benchmark_category', 'benchmark_tool', 'measurement_method']) {
    assert.notEqual(workloadFamily(run), workloadFamily({ ...run, [key]: 'other' }))
  }
})

test('request timelines distinguish queueing, last content and completion', () => {
  const read = request_timings_microseconds => requestTimings({ request_timings_microseconds })
  assert.deepEqual(read('index,queue,first,completion\n1,35,40,60'), [{ task: 1, start: 0, queue: 35, first: 40, end: 60 }])
  assert.deepEqual(read('task,start,first_content,last_content,end\n1,35,40,55,60'), [{ task: 1, start: 35, first: 40, last: 55, end: 60 }])
})

test('throughput uses the median trial from the latest report', () => {
  const [throughput] = metrics
  const trials = [70, 40, 60, 80].map((rate, index) => ({
    ...baseline, started_at_utc: null, result_at_utc: index ? '2026-02-01' : '2026-01-01',
    benchmark_report_sha256: index ? 'new' : 'old', trial: index || 1, output_tokens_per_second: rate
  }))
  assert.deepEqual(ranking(compareRuns(trials, throughput), 4, throughput), [trials[2]])
})
