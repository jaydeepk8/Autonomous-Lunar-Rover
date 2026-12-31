import { useState } from 'react'

export default function AtTarget({ stays, full, onHome }) {
  const [at, setAt] = useState(0)
  const end = stays.findIndex((s) => !s.safe)
  const safe = end < 0 ? stays : stays.slice(0, end)
  const s = safe[Math.min(at, safe.length - 1)]
  return (
    <section className="card" aria-label="At the target">
      {safe.length > 1 && (
        <label>
          <span>{s.hours ? <>Stay <b>{s.hours} h</b>, then <b>{Math.round((100 * s.battery) / full)}%</b> battery is left</> : 'Stay at the target?'}</span>
          <input type="range" min="0" max={safe.length - 1} step="1" value={at} aria-label="Hours at the target" aria-valuetext={`${s.hours} hours`} onChange={(e) => setAt(Number(e.target.value))} />
        </label>
      )}
      <div><button className="go" onClick={() => onHome(s?.hours ?? 0)}>{s?.hours ? 'Stay, then drive home' : 'Drive home'}</button></div>
    </section>
  )
}
