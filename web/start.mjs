import { spawn } from 'node:child_process'
import { existsSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = join(dirname(fileURLToPath(import.meta.url)), '..')
const python = ['.venv/Scripts/python.exe', '.venv/bin/python'].map((p) => join(root, p)).find(existsSync) ?? 'python'

const run = spawn(python, ['src/simulation/server.py'], { cwd: root, stdio: 'inherit' })
run.on('error', () => {
  console.error('  Python was not found, the .venv folder must be in the project folder')
  process.exit(1)
})
run.on('exit', (code) => process.exit(code ?? 0))
process.on('SIGINT', () => {})
process.on('SIGTERM', () => run.kill())
