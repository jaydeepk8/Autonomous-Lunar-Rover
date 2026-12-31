import { useEffect, useMemo, useRef, useState } from 'react'
import { loadPack, loadSite, loadTrips, Sunlight } from './data.js'
import { Engine } from './moon/engine.js'
import { findLevel, LEVELS, savedLevel, saveLevel } from './moon/levels.js'
import MiniMap from './MiniMap.jsx'
import Month from './Month.jsx'
import Player, { say } from './Player.jsx'

const SPEED = 14     // hours of Moon time per second

const VIEWS = [['low', 'Low Sun'], ['whole', 'Whole site'], ['top', 'From above']]
const PLAIN = { bright: false, never: false, steep: false, info: false }

const ends = (t) => (t.result === 'done' ? 'Reached' : t.result === 'lost' ? 'Lost' : t.reached ? 'Reached' : 'Turned back')

function describe(t) {
  const more = []
  if (t.faults) more.push(`${t.faults} ${t.faults === 1 ? 'fault' : 'faults'}`)
  if (t.charges) more.push('charged on the way')
  if (!more.length && t.new_routes) more.push(`${t.new_routes} new ${t.new_routes === 1 ? 'route' : 'routes'}`)
  return [`${(t.driven / 1000).toFixed(2)} km`, ...more].join(', ')
}

export default function App() {
  const [want, setWant] = useState(savedLevel)
  const [found, setFound] = useState(findLevel)
  const level = want === 'auto' ? found : want
  const fine = level ? LEVELS[level].ground : false
  const [load, setLoad] = useState({ part: 0, error: null })
  const [world, setWorld] = useState(null)
  const [hour, setHour] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [look, setLook] = useState(PLAIN)
  const [chosen, setChosen] = useState(null)
  const [under, setUnder] = useState(null)
  const [open, setOpen] = useState(null)
  const [hidden, setHidden] = useState(false)
  const [ride, setRide] = useState(null)
  const [rolling, setRolling] = useState(false)
  const [speed, setSpeed] = useState(1)
  const [mode, setMode] = useState('map')
  const canvas = useRef(null)
  const engine = useRef(null)
  const eye = useRef(null)
  const labels = useRef({})
  const space = useRef(() => {})
  const tracks = useRef({})

  useEffect(() => {
    if (!level) return undefined
    let off = false
    if (world && (world.fine || !fine)) return undefined
    const read = async () => {
      try {
        const [site, trips] = await Promise.all([loadSite(fine, (part) => !off && setLoad({ part, error: null })), loadTrips()])
        if (!site.around) throw new Error('old')
        if (off) return
        const light = new Sunlight(site)
        const first = world?.first ?? light.opening()
        if (!world) setHour(first)
        setWorld({ site, trips, fine, light, first })
      } catch (e) {
        if (!off) setLoad({ part: 0, error: e.message === 'old' ? 'The ground data is from an older version.' : 'The data files were not found.' })
      }
    }
    read()
    return () => { off = true }
  }, [fine, level])

  useEffect(() => {
    if (!world) return undefined
    try {
      const at = eye.current
      const e = new Engine(canvas.current, world.site, world.light, level, setFound)
      e.setHour(hour)
      if (!at) e.view('low', 0)
      else {
        e.camera.position.copy(at.place)
        e.controls.target.copy(at.target)
      }
      e.onDrive = setRide
      e.onEnd = () => setRolling(false)
      engine.current = e
      canvas.current.addEventListener('webglcontextlost', () => setLoad({ part: 1, error: 'The graphics card stopped drawing. Reload the page.' }), { once: true })
      if (import.meta.env.DEV) window.engine = engine.current
    } catch (e) {
      setLoad({ part: 1, error: e.message })
      return undefined
    }
    return () => {
      const e = engine.current
      if (!e) return
      eye.current = { place: e.camera.position.clone(), target: e.controls.target.clone() }
      e.dispose()
      engine.current = null
    }
  }, [world])

  useEffect(() => {
    const e = engine.current
    if (!e || !level || (LEVELS[level].ground && !world.fine)) return
    e.onLevel = want === 'auto' ? setFound : null
    e.setLevel(level)
  }, [level, want, world])

  useEffect(() => { engine.current?.setHour(hour) }, [hour, world])
  useEffect(() => { engine.current?.setLook(look) }, [look, world])

  useEffect(() => {
    if (!playing || !world) return undefined
    let last = performance.now()
    let id = requestAnimationFrame(function go(now) {
      const step = Math.min((now - last) / 1000, 0.1) * SPEED
      last = now
      setHour((h) => (h + step) % world.site.month)
      id = requestAnimationFrame(go)
    })
    return () => cancelAnimationFrame(id)
  }, [playing, world])

  const spots = useMemo(() => {
    if (!world) return []
    const { site, trips } = world
    const at = (i) => {
      const r = Math.floor(i / site.cells[1])
      const c = i % site.cells[1]
      return { x: site.x0 + c * site.cell, z: -(site.y0 - r * site.cell) }
    }
    return trips.map((t) => ({ trip: t.trip, start: at(t.info.start), target: at(t.info.target) }))
  }, [world])

  useEffect(() => {
    if (!engine.current) return
    const list = []
    for (const s of spots) {
      if (chosen === null) list.push({ ...s.target, el: labels.current[`t${s.trip}`] })
      else if (chosen === s.trip) {
        list.push({ ...s.start, el: labels.current.start }, { ...s.target, el: labels.current.target }, { over: true, el: labels.current.rover })
      }
    }
    engine.current.setLabels(list)
  }, [spots, chosen, world])

  useEffect(() => {
    if (chosen === null || !engine.current || engine.current.drive) return
    tracks.current[chosen]?.then((pack) => {
      engine.current.startDrive(pack, ride?.seconds)
      camera('map')
      setRolling(false)
    })
  }, [world])

  const camera = (name) => {
    setMode(name)
    engine.current.setMode(name)
  }

  const leave = () => {
    setRolling(false)
    setChosen(null)
    setMode('map')
    if (engine.current.drive) setHour(engine.current.hour % world.site.month)
    engine.current.stopDrive()
    setRide(null)
  }

  const choose = async (trip) => {
    if (trip === chosen) return
    leave()
    setChosen(trip)
    setPlaying(false)
    const t = world.trips.find((v) => v.trip === trip)
    const s = spots.find((v) => v.trip === trip)
    tracks.current[trip] ??= loadPack(t.name)
    const pack = await tracks.current[trip]
    const { data, shape: [n, k] } = pack.arrays.track
    const xs = [s.start.x, s.target.x]
    const zs = [s.start.z, s.target.z]
    for (let i = 0; i < n; i++) {
      xs.push(data[i * k + 1])
      zs.push(-data[i * k + 2])
    }
    const [ax, bx, az, bz] = [Math.min(...xs), Math.max(...xs), Math.min(...zs), Math.max(...zs)]
    engine.current.startDrive(pack)
    const size = Math.max(Math.hypot(bx - ax, bz - az), 260)
    const a = (world.light.at(t.info.hour).way * Math.PI) / 180 + 2.2
    engine.current.fly([(ax + bx) / 2, (az + bz) / 2], [Math.sin(a) * size * 1.35, size * 0.8, Math.cos(a) * size * 1.35])
  }

  const roll = () => {
    const e = engine.current
    if (!e.drive) return
    const on = !rolling
    if (on && e.drive.now.seconds >= e.drive.seconds - 0.01) e.seek(0)
    if (on && mode === 'map') camera('follow')
    setRolling(on)
    e.setPlay(on, speed)
  }

  const reset = () => {
    leave()
    setPlaying(false)
    setLook(PLAIN)
    setOpen(null)
    setUnder(null)
    setSpeed(1)
    setHour(world.first)
    engine.current.setHour(world.first)
    engine.current.view('low')
  }

  useEffect(() => {
    const key = (e) => {
      if (e.target.closest?.('select') || e.ctrlKey || e.metaKey || e.altKey) return
      if (e.key === 'h' || e.key === 'H') setHidden((v) => !v)
      if (e.key === ' ' && !e.target.closest?.('button, input')) {
        e.preventDefault()
        space.current()
      }
      if (e.key === 'Escape') {
        setOpen(null)
        setHidden(false)
      }
    }
    window.addEventListener('keydown', key)
    return () => window.removeEventListener('keydown', key)
  }, [])

  const move = (e) => {
    if (!look.info) return undefined
    if (!engine.current || e.buttons) return setUnder(null)
    const box = canvas.current.getBoundingClientRect()
    return setUnder(engine.current.pick(e.clientX - box.left, e.clientY - box.top))
  }

  const lit = useMemo(() => (world ? world.light.lit(hour, playing ? 3 : 1) : 0), [world, hour, playing])
  const month = useMemo(() => world?.light.month(), [world])

  if (!level) {
    return <main className="wait"><h1>This browser cannot show 3D</h1><p>Use a recent Chrome, Edge, Firefox or Safari, and turn on hardware acceleration in its settings.</p></main>
  }
  if (load.error) {
    return (
      <main className="wait">
        <h1>{load.error}</h1>
        {load.error.startsWith('The ') && <p>Run this from the project folder, then reload the page.<code>python src/simulation/export.py{load.error.includes('older') ? ' --site' : ''}</code></p>}
      </main>
    )
  }
  if (!world) {
    return (
      <main className="wait"><h1>Loading</h1></main>
    )
  }

  const trip = world.trips.find((t) => t.trip === chosen)
  const drive = trip && ride ? engine.current?.drive : null
  const event = drive ? trip.info.log.findLast((e) => e.t <= ride.hour + 1e-6) : null
  const spot = drive ? spots.find((v) => v.trip === chosen) : null
  const waits = drive && !rolling && drive.goal !== null && Math.abs(ride.seconds - drive.goal) < 0.01
  space.current = drive ? roll : () => setPlaying((v) => !v)
  const flip = (name) => setOpen(open === name ? null : name)
  return (
    <main className={hidden ? 'stage quiet' : 'stage'}>
      <canvas key={world.fine ? 'fine' : 'plain'} ref={canvas} onPointerMove={move} onPointerDown={(e) => { setOpen(null); if (e.pointerType !== 'mouse') setHidden(false) }} onPointerLeave={() => setUnder(null)} />

      <div className="labels">
        {spots.map((s) => (
          <button key={s.trip} className="pin" hidden={chosen !== null} aria-label={`Trip ${s.trip}`} ref={(el) => { labels.current[`t${s.trip}`] = el }} onClick={() => { setOpen(null); choose(s.trip) }}>
            <i /><span>Trip {s.trip}</span>
          </button>
        ))}
        <div className="pin end" hidden={chosen === null} ref={(el) => { labels.current.start = el }}><i /><span>Start</span></div>
        <div className="pin end target" hidden={chosen === null} ref={(el) => { labels.current.target = el }}><i /><span>Target</span></div>
        <div className="pin end rover" hidden={chosen === null} ref={(el) => { labels.current.rover = el }}><i /><span>Rover</span></div>
      </div>

      <header>
        <h1>Shackleton rim</h1>
        <p>{trip ? `Trip ${trip.trip}. ${ends(trip)}, ${describe(trip)}` : 'Lunar south pole'}</p>
      </header>

      <nav className="tools" aria-label="Controls">
        <button aria-expanded={open === 'trips'} onClick={() => flip('trips')}>Trips</button>
        <button aria-expanded={open === 'view'} onClick={() => flip('view')}>View</button>
        <button onClick={reset}>Reset</button>

        {open === 'trips' && (
          <ul className="menu trips">
            {world.trips.map((t) => (
              <li key={t.trip}>
                <button aria-pressed={chosen === t.trip} onClick={() => { setOpen(null); choose(t.trip) }}>
                  <b>{t.trip}</b><span className={t.result === 'lost' ? 'lost' : undefined}>{ends(t)}</span><small>{(t.driven / 1000).toFixed(1)} km</small>
                </button>
              </li>
            ))}
          </ul>
        )}

        {open === 'view' && (
          <div className="menu view">
            <div className="row" role="group" aria-label="Camera">
              {VIEWS.map(([id, name]) => <button key={id} onClick={() => { if (mode !== 'map') camera('map'); engine.current.view(id) }}>{name}</button>)}
            </div>
            <label className="light"><input type="checkbox" checked={look.bright} onChange={(e) => setLook({ ...look, bright: e.target.checked })} />Bright view</label>
            <label className="never"><input type="checkbox" checked={look.never} onChange={(e) => setLook({ ...look, never: e.target.checked })} />Never sunlit</label>
            <label className="steep"><input type="checkbox" checked={look.steep} onChange={(e) => setLook({ ...look, steep: e.target.checked })} />Too steep to drive</label>
            <label className="light"><input type="checkbox" checked={look.info} onChange={(e) => { setUnder(null); setLook({ ...look, info: e.target.checked }) }} />Height and slope at the pointer</label>
            <label className="level">Graphics
              <select value={want} onChange={(e) => { saveLevel(e.target.value); if (e.target.value === 'auto') setFound(findLevel()); setWant(e.target.value) }}>
                <option value="auto">Auto ({LEVELS[found]?.name})</option>
                {Object.entries(LEVELS).map(([id, l]) => <option key={id} value={id}>{l.name}</option>)}
              </select>
            </label>
            <button className="hide" onClick={() => { setOpen(null); setHidden(true) }}>Hide everything<kbd>H</kbd></button>
          </div>
        )}
      </nav>

      <output className="under" hidden={!under || !look.info}>
        {under && <>{Math.round(under.height).toLocaleString('en')} m high, slope {Math.round(under.slope)}°, {under.never ? 'never sunlit' : under.lit ? 'in sunlight' : 'in shadow'}</>}
      </output>

      {drive && mode !== 'map' && <MiniMap drive={drive} light={world.light} first={trip.info.hour} now={ride} start={spot.start} target={spot.target} onOpen={() => camera('map')} />}

      {waits && <button className="home" onClick={roll}>Drive home</button>}

      {event && <p className={ride.state ? 'event stop' : 'event'}>{waits ? 'Reached the target, waits for you' : say(event.event)}</p>}

      <footer className={drive ? 'drive' : undefined}>
        {drive ? (
          <Player drive={drive} info={trip.info} now={ride} playing={rolling} speed={speed} mode={mode} full={world.site.battery} floor={world.site.reserve}
            onPlay={roll} onMode={camera}
            onSeek={(v) => engine.current.seek(v)} onSpeed={(v) => { setSpeed(v); engine.current.setPlay(rolling, v) }} />
        ) : (
          <>
            <button className="play" onClick={() => setPlaying(!playing)} aria-label={playing ? 'Pause' : 'Play the month'}>
              <svg viewBox="0 0 24 24">{playing ? <path d="M7 5h3.5v14H7zM13.5 5H17v14h-3.5z" /> : <path d="M8 4.5v15l12-7.5z" />}</svg>
            </button>
            <strong>Day {Math.floor(hour / 24) + 1}</strong>
            <Month values={month} hour={hour} most={world.site.month} onChange={(h) => { setPlaying(false); setHour(h) }} />
            <span className="share"><b>{(100 * lit).toFixed(1)}%</b> sunlit</span>
          </>
        )}
      </footer>
    </main>
  )
}
