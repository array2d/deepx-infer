import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import initialize from 'sql.js'
import { readRuns, metrics, compareRuns, ranking, workloadKey } from './benchmarks.js'

test('the published SQLite snapshot opens and exposes the benchmark columns', async () => {
  const sqlite = await initialize()
  const database = new sqlite.Database(readFileSync('../benchmark/sqlitedb'))
  assert.equal(database.exec('PRAGMA quick_check')[0].values[0][0], 'ok')
  const runs = readRuns(database)
  assert.ok(runs.length)
  for (const { key } of metrics) assert.ok(key in runs[0])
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

test('different workloads, weights and prefix reuse settings stay separate', () => {
  for (const key of ['model_sha256', 'prefix_reuse_enabled', 'workload', 'speculative_tokens']) {
    assert.notEqual(workloadKey(baseline), workloadKey({ ...baseline, [key]: 1 }))
  }
})
