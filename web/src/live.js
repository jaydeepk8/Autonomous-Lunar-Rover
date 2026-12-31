import { cellAt, unpack } from './data.js'

const AHEAD = 90      // m the page knows before the rover gets there

export const OFF = 'The planner is not running.'

async function ask(url, body) {
  let res
  try {
    res = await fetch(url, body && { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) })
  } catch {
    throw new Error(OFF)
  }
  if (res.ok) return res
  const why = await res.json().catch(() => null)
  throw new Error(typeof why?.detail === 'string' ? why.detail : OFF)
}

export const ready = async (cells) => {
  const res = await ask('/api/ready')
  const got = await res.json().catch(() => { throw new Error(OFF) })
  if (got.shape[0] !== cells[0] || got.shape[1] !== cells[1]) throw new Error('The planner uses another map than this page.')
}
export const places = async (hour, after) => {
  const res = await ask(`/api/places?hour=${hour}${after ? `&after=${after}` : ''}`)
  return { mask: new Uint8Array(await res.arrayBuffer()), battery: Number(res.headers.get('x-battery')) }
}
export const check = async (cell, hour, after) => (await ask('/api/check', { cell, hour, after })).json()
export const rest = async (trip) => (await ask('/api/continue', { trip })).json()

export class Live {
  constructor(site, info) {
    this.site = site
    this.off = false
    this.pack = { ...info, live: true, done: false, waiting: null, left: false, parts: [], log: [], out: { driven: 0 } }
    this.route = info.path
  }

  static async begin(site, cell, hour, after) {
    const live = new Live(site, await (await ask('/api/trip', { cell, hour, after })).json())
    while (!(await live.next()));
    if (live.pack.done && live.pack.out.driven < 5) throw new Error(after ? 'Rocks close off the way to this place. Choose another one.' : 'Rocks close off the start of this trip. Choose another place.')
    return live
  }

  async next() {
    const { pack } = this
    const res = await ask(`/api/trip/${pack.trip}/next`)
    if (res.status === 204) return null
    const buffer = await res.arrayBuffer()
    const long = new DataView(buffer).getUint32(0, true)
    const info = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, long)))
    const part = unpack(info.arrays, buffer, 4 + long)
    pack.log.push(...info.log)
    pack.out = info.out ?? { driven: info.driven }
    pack.done = info.done
    if (info.waiting) pack.waiting = info.waiting
    part.target = Boolean(info.waiting)
    if (info.routes.length) this.route = info.routes.at(-1).squares
    part.rest = info.done || info.waiting ? [] : this.rest(part.track)
    pack.parts.push(part)
    return part
  }

  rest({ data, shape: [n, k] }) {
    const x = data[(n - 1) * k + 1]
    const z = -data[(n - 1) * k + 2]
    const points = this.route.map((i) => cellAt(this.site, i))
    const far = points.map((p) => Math.hypot(p.x - x, p.z - z))
    return points.slice(far.indexOf(Math.min(...far)) + 1).map((p) => [p.x, p.z])
  }

  async follow(engine, onError) {
    const { pack } = this
    try {
      while (!this.off && !pack.done) {
        const e = engine()
        const d = e?.drive
        const full = !d || d.pack !== pack || e.work.length || d.metres[d.n - 1] - d.now.metres > AHEAD
        if (full || (pack.waiting && !pack.left)) {
          await new Promise((done) => { setTimeout(done, 120) })
          continue
        }
        const part = await this.next()
        if (part && !this.off) engine()?.growDrive(part)
      }
    } catch (e) {
      if (!this.off) onError(e.message)
    }
  }

  async home(hours) {
    await ask('/api/home', { trip: this.pack.trip, hours })
    this.pack.left = true
  }

  stop() {
    this.off = true
    if (!this.pack.done) ask('/api/stop', {}).catch(() => {})
  }
}
