import { useEffect, useMemo, useRef } from 'react'

const DOTS = 700

export default function MiniMap({ drive, now, start, target, onOpen }) {
  const canvas = useRef(null)
  const size = useRef(200)

  const area = useMemo(() => {
    let [ax, bx, az, bz] = [Math.min(start.x, target.x), Math.max(start.x, target.x), Math.min(start.z, target.z), Math.max(start.z, target.z)]
    for (let i = 0; i < drive.n; i++) {
      ax = Math.min(ax, drive.x[i]); bx = Math.max(bx, drive.x[i]); az = Math.min(az, drive.z[i]); bz = Math.max(bz, drive.z[i])
    }
    const wide = Math.max(bx - ax, bz - az, 160) * 1.28
    return { x: (ax + bx - wide) / 2, z: (az + bz - wide) / 2, wide }
  }, [drive, start, target])

  const line = useMemo(() => {
    const step = Math.max(Math.ceil(drive.n / DOTS), 1)
    const out = []
    for (let i = 0; i < drive.n; i += step) out.push([drive.x[i], drive.z[i], drive.show[i]])
    out.push([drive.x[drive.n - 1], drive.z[drive.n - 1], drive.show[drive.n - 1]])
    return out
  }, [drive])

  useEffect(() => {
    const c = canvas.current
    const o = new ResizeObserver(() => { size.current = c.clientWidth })
    o.observe(c)
    return () => o.disconnect()
  }, [])

  useEffect(() => {
    const c = canvas.current
    const w = c.clientWidth || size.current
    const k = Math.min(window.devicePixelRatio, 2)
    if (c.width !== Math.round(w * k)) c.width = c.height = Math.round(w * k)
    const g = c.getContext('2d')
    g.setTransform(k, 0, 0, k, 0, 0)
    g.fillStyle = '#000'
    g.fillRect(0, 0, w, w)
    const at = (x, z) => [((x - area.x) / area.wide) * w, ((z - area.z) / area.wide) * w]
    const draw = (points, color, width) => {
      if (points.length < 2) return
      g.beginPath()
      points.forEach((p, i) => g[i ? 'lineTo' : 'moveTo'](...at(p[0], p[1])))
      g.strokeStyle = color
      g.lineWidth = width
      g.lineJoin = g.lineCap = 'round'
      g.stroke()
    }
    const done = line.filter((p) => p[2] <= now.seconds)
    done.push([now.x, now.z])
    draw(line, '#fff', 1.7)
    draw(done, '#ffa21f', 2.8)

    const [sx, sy] = at(start.x, start.z)
    g.lineWidth = 1.5
    g.strokeStyle = 'rgba(0, 0, 0, .7)'
    g.fillStyle = '#ffa21f'
    g.beginPath()
    g.arc(sx, sy, 4, 0, 6.2832)
    g.fill()
    g.stroke()
    const [tx, ty] = at(target.x, target.z)
    g.fillStyle = '#fff'
    g.beginPath()
    g.moveTo(tx, ty - 5.5)
    g.lineTo(tx + 5.5, ty)
    g.lineTo(tx, ty + 5.5)
    g.lineTo(tx - 5.5, ty)
    g.closePath()
    g.fill()
    g.stroke()

    g.save()
    g.translate(...at(now.x, now.z))
    g.rotate(Math.PI - now.way)
    g.beginPath()
    g.moveTo(0, -8.5)
    g.lineTo(6, 6.5)
    g.lineTo(0, 3.4)
    g.lineTo(-6, 6.5)
    g.closePath()
    g.fillStyle = '#fff'
    g.strokeStyle = '#000'
    g.lineWidth = 2
    g.stroke()
    g.fill()
    g.restore()
  }, [line, area, now, start, target])

  const bar = [1000, 500, 200, 100, 50].find((v) => v < area.wide * 0.4)
  return (
    <button className="mini" onClick={onOpen} title="Open the big map" aria-label="Small map of the route. Opens the big map.">
      <canvas ref={canvas} />
      <span style={{ width: `${(100 * bar) / area.wide}%` }}>{bar} m</span>
    </button>
  )
}
