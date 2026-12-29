import { useEffect, useRef, useState } from 'react'
import { Area, CartesianGrid, ComposedChart, Legend, Line, ReferenceDot, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Pause, Play, SkipForward, ZoomIn, ZoomOut } from 'lucide-react'
import { Card } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { cn } from '@/lib/utils'
import { last, clock, fmt, METRICS, RULES, withGaps, type MetricId, type Series } from './config'
import type { Alert, Sample } from './types'

const WINDOWS = [
  { label: '30s', ms: 30_000 },
  { label: '1m', ms: 60_000 },
  { label: '5m', ms: 300_000 },
  { label: '15m', ms: 900_000 },
]

export type ChartView = MetricId | 'compare'

interface Props {
  history: Sample[]
  alerts: Alert[]
  view: ChartView
  onView: (v: ChartView) => void
  onInspect: (a: Alert) => void
  hasTemperature: boolean
}

export function TelemetryChart({ history, alerts, view, onView, onInspect, hasTemperature }: Props) {
  const [span, setSpan] = useState(60_000)
  const [offset, setOffset] = useState(0) // ms behind the newest sample; 0 follows live
  const [frozen, setFrozen] = useState<Sample[] | null>(null)
  const box = useRef<HTMLDivElement>(null)
  const drag = useRef<{ x: number; offset: number } | null>(null)

  const source = frozen ?? history
  const latest = last(source)?.t ?? Date.now()
  const maxOffset = Math.max(latest - (source[0]?.t ?? latest) - span, 0)
  const end = latest - Math.min(offset, maxOffset)
  const start = end - span
  const visible = source.filter((s) => s.t >= start - 2000 && s.t <= end)

  const zoom = (factor: number) => setSpan((s) => Math.min(Math.max(s * factor, 10_000), 900_000))

  useEffect(() => {
    const el = box.current
    if (!el) return
    const onWheel = (e: WheelEvent) => {
      e.preventDefault()
      zoom(e.deltaY > 0 ? 1.2 : 1 / 1.2)
    }
    el.addEventListener('wheel', onWheel, { passive: false })
    return () => el.removeEventListener('wheel', onWheel)
  }, [])

  const compare = view === 'compare'
  const series: Series[] = compare
    ? (Object.keys(METRICS) as MetricId[])
        .filter((id) => id !== 'temperature')
        .flatMap((id) => METRICS[id].series)
    : METRICS[view].series
  const unitOf = (key: string) => Object.values(METRICS).find((m) => m.series.some((s) => s.key === key))!.unit

  // In compare mode, rates are scaled to their own peak in the window.
  const peaks = Object.fromEntries(
    series.map((s) => [s.key, unitOf(s.key) === '%' ? 100 : Math.max(...visible.map((v) => v[s.key] ?? 0), 0.01)]),
  )
  const scale = (key: string, v: number) => (compare ? (v / peaks[key]) * 100 : v)

  const data = withGaps(visible).map((s) => {
    const row: Record<string, number | null> = { t: s.t }
    series.forEach(({ key }) => {
      const v = s[key]
      row[key] = v == null ? null : scale(key, v)
      row[`raw_${key}`] = v ?? null
    })
    return row
  })

  const markers = alerts.filter((a) => a.t >= start && a.t <= end && series.some((s) => s.key === a.key))
  const percent = compare || METRICS[view].percent

  return (
    <Card className="p-4 md:p-5">
      <div className="flex flex-wrap items-center justify-between gap-3 mb-3">
        <div>
          <h2 className="font-semibold">Real-time telemetry</h2>
          <p className="text-xs text-muted-foreground">
            {compare ? 'Relative trends: rates scaled to their peak in this window' : `${METRICS[view].label} (${METRICS[view].unit})`}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <select
            aria-label="Sensor"
            value={view}
            onChange={(e) => onView(e.target.value as ChartView)}
            className="h-9 rounded-md border border-border bg-secondary px-2 text-sm"
          >
            {(Object.keys(METRICS) as MetricId[])
              .filter((id) => id !== 'temperature' || hasTemperature)
              .map((id) => <option key={id} value={id}>{METRICS[id].label}</option>)}
            <option value="compare">Compare trends</option>
          </select>
          <div className="flex rounded-md border border-border p-0.5">
            {WINDOWS.map((w) => (
              <button
                key={w.label}
                onClick={() => { setSpan(w.ms); setOffset(0) }}
                className={cn('px-2.5 py-1 text-xs rounded', span === w.ms ? 'bg-primary text-white' : 'text-muted-foreground hover:text-foreground')}
              >
                {w.label}
              </button>
            ))}
          </div>
          <Button variant="outline" size="icon" className="h-9 w-9" onClick={() => zoom(1 / 1.5)} aria-label="Zoom in"><ZoomIn className="w-4 h-4" /></Button>
          <Button variant="outline" size="icon" className="h-9 w-9" onClick={() => zoom(1.5)} aria-label="Zoom out"><ZoomOut className="w-4 h-4" /></Button>
          <Button variant="outline" size="sm" onClick={() => { setFrozen(frozen ? null : history); setOffset(0) }}>
            {frozen ? <Play className="w-4 h-4 mr-1" /> : <Pause className="w-4 h-4 mr-1" />}
            {frozen ? 'Resume' : 'Pause'}
          </Button>
          {offset > 0 && (
            <Button size="sm" onClick={() => setOffset(0)}><SkipForward className="w-4 h-4 mr-1" />Latest</Button>
          )}
        </div>
      </div>

      <div
        ref={box}
        className="h-[300px] lg:h-[380px] cursor-grab active:cursor-grabbing select-none touch-pan-y"
        onPointerDown={(e) => { drag.current = { x: e.clientX, offset: Math.min(offset, maxOffset) } }}
        onPointerMove={(e) => {
          if (!drag.current || !box.current) return
          const moved = ((e.clientX - drag.current.x) / box.current.clientWidth) * span
          setOffset(Math.min(Math.max(drag.current.offset + moved, 0), maxOffset))
        }}
        onPointerUp={() => { drag.current = null }}
        onPointerLeave={() => { drag.current = null }}
      >
        {source.length === 0 ? (
          <div className="h-full grid place-items-center text-sm text-muted-foreground">Waiting for telemetry…</div>
        ) : (
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={data} margin={{ top: 8, right: 12, bottom: 0, left: -8 }}>
              <CartesianGrid stroke="hsl(var(--border))" vertical={false} />
              <XAxis
                dataKey="t" type="number" domain={[start, end]} allowDataOverflow
                tickFormatter={clock} tickCount={6} stroke="#64748b" fontSize={11}
              />
              <YAxis domain={percent ? [0, 100] : [0, 'auto']} stroke="#64748b" fontSize={11} unit={percent ? '%' : ''} />
              <Tooltip
                labelFormatter={(t) => clock(Number(t))}
                formatter={(_v, name, item: any) => {
                  const key = String(item.dataKey)
                  return [`${fmt(item.payload[`raw_${key}`], unitOf(key))} ${unitOf(key)}`, name]
                }}
                contentStyle={{ background: 'hsl(var(--popover))', border: '1px solid hsl(var(--border))', borderRadius: 8, fontSize: 12 }}
              />
              <Legend wrapperStyle={{ fontSize: 12 }} />
              {series.map((s, i) =>
                !compare && i === 0 ? (
                  <Area key={s.key} dataKey={s.key} name={s.label} type="monotone" stroke={s.color} strokeWidth={2.5} fill={s.color} fillOpacity={0.12} isAnimationActive={false} dot={false} />
                ) : (
                  <Line key={s.key} dataKey={s.key} name={s.label} type="monotone" stroke={s.color} strokeWidth={2} isAnimationActive={false} dot={false} />
                ),
              )}
              {markers.map((a) => (
                <ReferenceDot
                  key={a.id} x={a.t} y={a.value} r={6}
                  fill={a.severity === 'critical' ? '#ef4444' : '#f59e0b'} stroke="#fff" strokeWidth={1.5}
                  onClick={() => onInspect(a)} style={{ cursor: 'pointer' }}
                  aria-label={`${RULES[a.key].label} ${a.severity}`}
                />
              ))}
            </ComposedChart>
          </ResponsiveContainer>
        )}
      </div>
      <p className="mt-2 text-[11px] text-muted-foreground">
        Scroll to zoom, drag to pan. Markers show where a threshold rule fired.
        {frozen && ' Display paused; data is still being collected.'}
      </p>
    </Card>
  )
}
