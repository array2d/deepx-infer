import { copyFileSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { createHash } from 'node:crypto'

const database = '../benchmark/sqlitedb'
const fingerprint = createHash('sha256').update(readFileSync(database)).digest('hex').slice(0, 16)
mkdirSync('public', { recursive: true })
for (const [name, source] of Object.entries({
  sqlitedb: database,
  'sqlite.js': 'node_modules/sql.js/dist/sql-wasm-browser.js',
  'sqlite.wasm': 'node_modules/sql.js/dist/sql-wasm-browser.wasm',
  'sql.js-LICENSE.txt': 'node_modules/sql.js/LICENSE',
  'inter.woff2': 'node_modules/@fontsource-variable/inter/files/inter-latin-wght-normal.woff2',
  'inter-LICENSE.txt': 'node_modules/@fontsource-variable/inter/LICENSE',
  'mark.svg': 'mark.svg',
  'benchmarks.js': 'benchmarks.js',
  'dashboard.js': 'dashboard.js',
  'dashboard.css': 'dashboard.css'
})) copyFileSync(source, 'public/' + name)

const html = readFileSync('index.html', 'utf8').replaceAll('sqlitedb"', 'sqlitedb?' + fingerprint + '"')
writeFileSync('public/index.html', html)
