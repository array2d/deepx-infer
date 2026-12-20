import { copyFileSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { createHash } from 'node:crypto'
import { kvspaceLogo } from './kvspace-logo.js'

mkdirSync('public', { recursive: true })
for (const [name, source] of Object.entries({
  sqlitedb: '../benchmark/sqlitedb',
  'sqlite.js': 'node_modules/sql.js/dist/sql-wasm-browser.js',
  'sqlite.wasm': 'node_modules/sql.js/dist/sql-wasm-browser.wasm',
  'sql.js-LICENSE.txt': 'node_modules/sql.js/LICENSE',
  'inter.woff2': 'node_modules/@fontsource-variable/inter/files/inter-latin-wght-normal.woff2',
  'inter-LICENSE.txt': 'node_modules/@fontsource-variable/inter/LICENSE',
  'kvspace.css': 'kvspace.css',
  'benchmarks.js': 'benchmarks.js',
  'dashboard.css': 'dashboard.css'
})) copyFileSync(source, 'public/' + name)
writeFileSync('public/deepx-infer.svg', kvspaceLogo('dx'))
writeFileSync('public/kvlang.svg', kvspaceLogo('kv'))

const asset = name => name + '?' + createHash('sha256').update(readFileSync('public/' + name)).digest('hex').slice(0, 16)
const script = readFileSync('dashboard.js', 'utf8').replace('./benchmarks.js', './' + asset('benchmarks.js'))
writeFileSync('public/dashboard.js', script)
const html = readFileSync('index.html', 'utf8').replace(/(src|href)="([\w.-]+)"/g, (_, attribute, file) => attribute + '="' + asset(file) + '"')
writeFileSync('public/index.html', html)
