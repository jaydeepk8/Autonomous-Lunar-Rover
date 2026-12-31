import { useEffect, useRef } from 'react'

export default function Month({ values, hour, most, onChange }) {
  const canvas = useRef(null)

  useEffect(() => {
    const c = canvas.current
    const draw = () => {
      const { width, height } = c.getBoundingClientRect()
      const k = Math.min(window.devicePixelRatio, 2)
      c.width = width * k
      c.height = height * k
      const g = c.getContext('2d')
      g.scale(k, k)
      const top = Math.max(...values) * 1.08
      const x = (i) => (i / (values.length - 1)) * width
      const y = (v) => height - (v / top) * height
      const fill = g.createLinearGradient(0, 0, 0, height)
      fill.addColorStop(0, 'rgba(255, 240, 210, .8)')
      fill.addColorStop(1, 'rgba(255, 240, 210, .12)')
      g.beginPath()
      g.moveTo(0, height)
      values.forEach((v, i) => g.lineTo(x(i), y(v)))
      g.lineTo(width, height)
      g.fillStyle = fill
      g.fill()
    }
    draw()
    const o = new ResizeObserver(draw)
    o.observe(c)
    return () => o.disconnect()
  }, [values])

  const at = `${(100 * hour) / most}%`
  return (
    <div className="month">
      <canvas ref={canvas} />
      <i style={{ left: at }} />
      <input type="range" min="0" max={Math.floor(most)} step="1" value={Math.round(hour)} aria-label="Hour of the month"
        aria-valuetext={`Day ${Math.floor(hour / 24) + 1}`} onChange={(e) => onChange(Number(e.target.value))} />
      <em style={{ left: at }}>hour {Math.round(hour)}</em>
    </div>
  )
}
