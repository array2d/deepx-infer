import { copyFileSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'

mkdirSync('public', { recursive: true })
for (const [name, source] of Object.entries({
  sqlitedb: '../benchmark/sqlitedb',
  'sqlite.js': 'node_modules/sql.js/dist/sql-wasm-browser.js',
  'sqlite.wasm': 'node_modules/sql.js/dist/sql-wasm-browser.wasm',
  'sql.js-LICENSE.txt': 'node_modules/sql.js/LICENSE',
  'inter.woff2': 'node_modules/@fontsource-variable/inter/files/inter-latin-wght-normal.woff2',
  'inter-LICENSE.txt': 'node_modules/@fontsource-variable/inter/LICENSE',
  'benchmarks.js': 'benchmarks.js',
  'dashboard.css': 'dashboard.css'
})) copyFileSync(source, 'public/' + name)

const revision = readFileSync('kvlang.commit', 'utf8').trim()
const repository = process.argv[2] ?? '../../kvlang'
const source = path => execFileSync('git', ['-C', repository, 'show', revision + ':' + path], { encoding: 'utf8' })
const styles = source('site/src/kvspace.css')
const theme = source('site/src/kvspace-theme.js')
const animation = source('site/src/kvspace-motion.js')
const mark = source('site/public/img/kvlang-mark.svg')
writeFileSync('public/kvspace.css', styles.replace('@fontsource-variable/inter/files/inter-latin-wght-normal.woff2', 'inter.woff2'))
writeFileSync('public/kvspace.svg', mark)
writeFileSync('public/kvlang-LICENSE.txt', source('LICENSE'))
writeFileSync('public/kvspace.js', theme + animation + '\ninitializeTheme("kvspace-theme")\nanimateLogo(document.querySelector(".brand img"), ' + JSON.stringify(mark) + ')\n')

const asset = name => name + '?' + createHash('sha256').update(readFileSync('public/' + name)).digest('hex').slice(0, 16)
const script = readFileSync('dashboard.js', 'utf8').replace('./benchmarks.js', './' + asset('benchmarks.js'))
writeFileSync('public/dashboard.js', script)
const [, tree] = readFileSync('../README.md', 'utf8').match(/^```text\n(\/\n[^`]+)\n```$/m)
const html = readFileSync('index.html', 'utf8')
  .replace(/(src|href)="([\w.-]+)"/g, (_, attribute, file) => attribute + '="' + asset(file) + '"')
  .replace('{{kvspaceTree}}', () => tree.replaceAll('&', '&amp;').replaceAll('<', '&lt;'))
writeFileSync('public/index.html', html)
