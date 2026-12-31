import { OFF } from './live.js'
import { clock } from './Player.jsx'

export default function NewTrip({ pick, hour, full, onStart, onClose }) {
  const { found, error, busy, rest, battery, none } = pick
  const part = (v) => `${Math.round((100 * v) / full)}%`
  let text = 'Click a bright place to send the rover there.'
  if (error) text = error
  else if (busy) text = busy
  else if (found && !found.ok) text = found.why
  else if (none) text = 'Nothing is in reach at this time. Move the slider to another time.'
  else if (rest) {
    const wait = hour - rest.begin
    text = <>{wait > 0.02 ? `After ${clock(wait)} here the rover has` : 'The rover has'} <b>{part(battery)}</b> battery. Click a bright place for the next target.</>
  }
  return (
    <section className="card" aria-label={rest ? 'Next target' : 'New trip'}>
      {error === OFF ? (
        <p>{OFF} Run this in the web folder and keep it open, then press New trip again.<code>npm run dev</code></p>
      ) : found?.ok && !busy && !error ? (
        <p><b>{(found.metres / 1000).toFixed(2)} km</b> to the target. There and back needs about <b>{part(found.need)}</b> of the battery.</p>
      ) : <p role="status">{text}</p>}
      <div>
        {found?.ok && !error && <button className="go" disabled={Boolean(busy)} onClick={onStart}>Start trip</button>}
        <button onClick={onClose}>Close</button>
      </div>
    </section>
  )
}
