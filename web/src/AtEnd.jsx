import { useState } from 'react'
import { clock } from './Player.jsx'

export default function AtEnd({ trip, drive, full, stuck, onAgain, onContinue, onNew }) {
  const [busy, setBusy] = useState(false)
  const last = drive.n - 1
  const part = (v) => `${Math.round((100 * v) / full)}%`
  const title = trip.result === 'lost' ? 'The rover is lost' : trip.reached ? 'Target reached, back in sunlight' : 'Back in sunlight without the target'
  const facts = [
    ['Distance', `${(trip.driven / 1000).toFixed(2)} km`], ['Time', clock(drive.hour[last])],
    ['Battery', `${part(drive.battery[0])} to ${part(drive.battery[last])}`], ['Faults', trip.faults], ['Rocks hit', trip.hits],
  ]
  const go = async () => {
    setBusy(true)
    await onContinue()
    setBusy(false)
  }
  return (
    <section className="card end-card" aria-label="Result of the trip">
      <h2>{title}</h2>
      <dl>{facts.map(([name, v]) => <div key={name}><dt>{name}</dt><dd>{v}</dd></div>)}</dl>
      {stuck && <p role="alert">{stuck}</p>}
      <div className="acts">
        {trip.live && trip.result !== 'lost' && trip.result !== 'out of time' && <button className="go" disabled={busy} onClick={go}>Continue from here</button>}
        <button onClick={onAgain}>Watch again</button>
        <button onClick={onNew}>New trip</button>
      </div>
    </section>
  )
}
