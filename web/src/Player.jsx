import { useEffect, useMemo, useRef } from 'react'

export const SPEEDS = [0.05, 0.25, 1, 3]
const REAL = 20

const NAMES = {
  depart: 'Leaves the start', 'goes on': 'Drives to the target', 'goes to charge': 'Drives to sunlight to charge',
  charging: 'Charging', charged: 'Battery is charged', target: 'Reached the target', 'battery low': 'Battery is low, plans again',
  'too rocky': 'Too rocky, plans a new way', 'too many hits': 'Too many rocks here, plans a new way', 'too long': 'This way is too long, plans again',
  'sun moved': 'The Sun moved, plans again', 'thinks again': 'Checks its plan again', stuck: 'No way through, plans again', 'in sunlight': 'In sunlight',
  'goes home on the old path': 'Drives back on its own path', 'goes home on a new path': 'Drives back on a new path',
  'fault, waits here': 'Fault, stops for repair', 'fault, drives to sunlight': 'Fault, drives to sunlight for repair', fault: 'Fault',
  'gives up the target': 'Gives up the target', 'leaves the target': 'Leaves the target', done: 'Trip done, back in sunlight', 'home without the target': 'Back in sunlight, without the target',
  lost: 'Battery empty, rover lost', 'sunlight is gone': 'The sunlight is gone, plans again', 'headlights failed': 'Headlights failed',
}

export function say(event) {
  if (NAMES[event]) return NAMES[event]
  if (event.startsWith('sleeps')) return 'Sleeps and waits for the Sun'
  if (event.startsWith('creeps')) return 'Drives slowly over rocky ground'
  if (event.startsWith('crosses')) return 'Crosses rocky ground, the way around is too long'
  if (event.startsWith('tries')) return 'Last battery, looks for sunlight'
  return event[0].toUpperCase() + event.slice(1)
}

const KEYS = [
  [(e) => e.startsWith('fault,'), 'fault'], [(e) => e === 'target', 'target'], [(e) => e === 'charging', 'charge'], [(e) => e === 'lost', 'fault'],
]

export function clock(hours) {
  const m = Math.floor(hours * 60 + 0.01)
  return m < 60 ? `${m} min` : `${Math.floor(m / 60)} h ${String(m % 60).padStart(2, '0')} min`
}

export default function Player({ drive, info, now, playing, speed, mode, full, floor, onPlay, onSeek, onSpeed, onMode }) {
  const canvas = useRef(null)
  const most = drive.seconds
  const marks = useMemo(() => {
    const out = []
    for (const e of info.log) {
      const kind = KEYS.find(([test]) => test(e.event))?.[1]
      if (kind) out.push({ at: drive.secondsAt(e.t), kind, name: say(e.event) })
    }
    return out
  }, [drive, drive.n, info])

  useEffect(() => {
    const c = canvas.current
    const draw = () => {
      const { width, height } = c.getBoundingClientRect()
      const k = Math.min(window.devicePixelRatio, 2)
      c.width = width * k
      c.height = height * k
      const g = c.getContext('2d')
      g.scale(k, k)
      const n = Math.max(Math.round(width / 3), 40)
      g.beginPath()
      g.moveTo(0, height)
      for (let i = 0; i <= n; i++) g.lineTo((i / n) * width, height * (1 - drive.at((i / n) * most).battery / full))
      g.lineTo(width, height)
      const fill = g.createLinearGradient(0, 0, 0, height)
      fill.addColorStop(0, 'rgba(242, 176, 74, .75)')
      fill.addColorStop(1, 'rgba(242, 176, 74, .12)')
      g.fillStyle = fill
      g.fill()
      g.fillStyle = 'rgba(240, 144, 108, .8)'
      for (let x = 0; x < width; x += 8) g.fillRect(x, height * (1 - floor / full), 4, 1)
    }
    draw()
    const o = new ResizeObserver(draw)
    o.observe(c)
    return () => o.disconnect()
  }, [drive, most, full, floor])

  const part = Math.round((100 * now.battery) / full)
  return (
    <>
      <button className="play" onClick={onPlay} aria-label={playing ? 'Pause' : 'Play the trip'}>
        <svg viewBox="0 0 24 24">{playing ? <path d="M7 5h3.5v14H7zM13.5 5H17v14h-3.5z" /> : <path d="M8 4.5v15l12-7.5z" />}</svg>
      </button>
      <strong>{clock(now.hour)}</strong>
      <div className="month">
        <canvas ref={canvas} />
        {marks.map((m) => <u key={`${m.kind}${m.at}`} className={m.kind} title={m.name} style={{ left: `${(100 * m.at) / most}%` }} />)}
        <i style={{ left: `${(100 * now.seconds) / most}%` }} />
        <em style={{ left: `${(100 * now.seconds) / most}%` }}>{Math.round(now.driven)} m driven</em>
        <input type="range" min="0" max={most} step="0.05" value={now.seconds} aria-label="Time of the trip" aria-valuetext={clock(now.hour)} onChange={(e) => onSeek(Number(e.target.value))} />
      </div>
      <span className="share"><b className={now.battery < floor * 1.15 ? 'low' : undefined}>{part}%</b> battery</span>
      <div className="pick" role="group" aria-label="Camera and speed">
        {[['follow', 'Follow'], ['eyes', 'Rover eyes'], ['map', 'Map']].map(([id, name]) => <button key={id} aria-pressed={mode === id} onClick={() => onMode(id)}>{name}</button>)}
        <button className="speed" title="Times real speed while driving. Long stops are shortened." onClick={() => onSpeed(SPEEDS[(SPEEDS.indexOf(speed) + 1) % SPEEDS.length])}>{REAL * speed}× speed</button>
      </div>
    </>
  )
}
