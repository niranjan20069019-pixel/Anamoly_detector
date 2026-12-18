import { useEffect, useMemo, useState, useCallback, useRef } from 'react'
import { useSearchParams, useNavigate } from 'react-router-dom'
import {
  ComposedChart, Line, Scatter,
  XAxis, YAxis, CartesianGrid, Tooltip,
  Legend, ResponsiveContainer, ReferenceLine, ReferenceArea, Brush,
} from 'recharts'
import {
  TrendingUp, BarChart2, Activity, AlertTriangle, Layers, Gauge, Rows3,
  RefreshCw, Download, ChevronDown, Eye, EyeOff, Sparkles, Maximize2,
  Crosshair, ImageDown, FileJson,
} from 'lucide-react'
import { api } from '@/services/api'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import { Skeleton } from '@/components/ui/skeleton'
import { toast } from '@/hooks/use-toast'
import type {
  DatasetListItem, DatasetVisualization, RunVisualization,
  SensorSummary, AlignedAnomaly,
} from '@/types'
// ── palette ───────────────────────────────────────────────────────────────────
const LINE_COLORS = [
  '#3b82f6', '#10b981', '#f59e0b', '#06b6d4',
  '#8b5cf6', '#ec4899', '#14b8a6', '#f97316',
]
const SEV_CRITICAL = '#ef4444'
const SEV_WARNING = '#f59e0b'
const SEV_FAULT = '#8b5cf6'
const GT_COLOR = '#7f1d1d'

type ChartKind =
  | 'sensor_line' | 'ground_truth' | 'normalized'
  | 'small_multiples' | 'score' | 'timeline' | 'overview'

const CHART_OPTIONS: Array<{ kind: ChartKind; label: string; icon: any }> = [
  { kind: 'sensor_line', label: 'Sensor + anomalies', icon: TrendingUp },
  { kind: 'ground_truth', label: 'Ground truth', icon: Crosshair },
  { kind: 'normalized', label: 'Normalized compare', icon: Layers },
  { kind: 'small_multiples', label: 'Per-sensor charts', icon: Rows3 },
  { kind: 'score', label: 'Anomaly score', icon: Gauge },
  { kind: 'timeline', label: 'Detection timeline', icon: BarChart2 },
  { kind: 'overview', label: 'Dataset overview', icon: Activity },
]

const severityColor = (sev: string | undefined): string => {
  if (!sev) return SEV_CRITICAL
  const s = sev.toUpperCase()
  if (s.includes('FAULT')) return SEV_FAULT
  if (s.includes('CRITICAL')) return SEV_CRITICAL
  if (s.includes('WARN')) return SEV_WARNING
  return SEV_CRITICAL
}

const fmtTs = (v: unknown): string => {
  const s = String(v ?? '')
  return s.length > 16 ? s.slice(5, 16).replace('T', ' ') : s
}

const fmtNum = (v: unknown): string =>
  typeof v === 'number' ? (Math.abs(v) >= 1000 ? v.toFixed(1) : v.toFixed(4)) : String(v ?? '')

// ── tooltip ───────────────────────────────────────────────────────────────────
function SmartTooltip({ active, payload, sensors, runViz }: {
  active?: boolean
  payload?: any[]
  sensors?: string[]
  runViz?: RunVisualization | null
}) {
  if (!active || !payload?.length) return null
  const row: any = payload[0]?.payload ?? {}
  const anomaly: AlignedAnomaly | undefined = runViz?.anomalies.find(
    (a) => a.row_index === row.__ri,
  )
  return (
    <div className="bg-background border border-border rounded-lg shadow-lg p-3 text-xs max-w-[280px]">
      <p className="font-medium text-foreground mb-1.5 truncate">
        {row.timestamp ? fmtTs(row.timestamp) : `row ${row.__ri}`}
      </p>
      {(sensors ?? []).map((s) => (
        <div key={s} className="flex items-center gap-1.5 mb-0.5">
          <span className="w-2 h-2 rounded-full shrink-0" style={{ background: row.__color?.[s] ?? '#3b82f6' }} />
          <span className="text-muted-foreground truncate max-w-[130px]">{s}:</span>
          <span className="font-mono font-semibold text-foreground">{fmtNum(row[s])}</span>
          {row[`n:${s}`] !== undefined && (
            <span className="text-muted-foreground">(norm {fmtNum(row[`n:${s}`])})</span>
          )}
        </div>
      ))}
      {runViz && row.__score !== undefined && (
        <div className="mt-1 pt-1 border-t border-border">
          <span className="text-muted-foreground">Anomaly score:</span>{' '}
          <span className="font-mono font-semibold text-foreground">{fmtNum(row.__score)}</span>
          {runViz.threshold !== null && (
            <span className="text-muted-foreground"> / threshold {fmtNum(runViz.threshold)}</span>
          )}
        </div>
      )}
      {anomaly && (
        <div className="mt-1 pt-1 border-t border-border">
          <p style={{ color: severityColor(anomaly.severity) }} className="font-semibold">
            Detected: {anomaly.severity}
          </p>
          {anomaly.sensor && <p className="text-muted-foreground">Sensor: {anomaly.sensor}</p>}
          {anomaly.explanation && (
            <p className="text-muted-foreground mt-0.5">{anomaly.explanation}</p>
          )}
        </div>
      )}
      {row.__gt === 1 && (
        <p className="mt-1 text-muted-foreground">Ground-truth label: ATTACK</p>
      )}
    </div>
  )
}

// ── anomaly marker shapes ────────────────────────────────────────────────────
function anomalyShape(props: any) {
  const { cx, cy, payload } = props
  if (cx == null || cy == null || payload == null) return <g />
  const color = severityColor(payload.__sev)
  const isFault = (payload.__sev || '').toUpperCase().includes('FAULT')
  return (
    <g>
      <circle
        cx={cx} cy={cy} r={isFault ? 5 : 4}
        fill={color} stroke="#fff" strokeWidth={1} opacity={0.95}
      />
      {isFault && <circle cx={cx} cy={cy} r={7} fill="none" stroke={SEV_FAULT} strokeWidth={1} />}
    </g>
  )
}

function gtShape(props: any) {
  const { cx, cy } = props
  if (cx == null || cy == null) return <g />
  return (
    <rect
      x={cx - 3.5} y={cy - 3.5} width={7} height={7}
      fill={GT_COLOR} stroke="#fff" strokeWidth={0.8}
      transform={`rotate(45 ${cx} ${cy})`}
    />
  )
}

function timelineShape(props: any) {
  const { cx, cy, payload } = props
  if (cx == null || cy == null) return <g />
  const color = severityColor(payload?.sev)
  return (
    <rect
      x={Math.max(cx - 4, 0)} y={cy - 5} width={8} height={10} rx={2}
      fill={color} opacity={0.9}
    />
  )
}

// ── page ─────────────────────────────────────────────────────────────────────
export function ChartPage() {
  const [searchParams] = useSearchParams()
  const navigate = useNavigate()
  const urlDatasetId = searchParams.get('dataset_id')
  const urlRunId = searchParams.get('run_id')

  const [datasets, setDatasets] = useState<DatasetListItem[]>([])
  const [selectedDatasetId, setSelectedDatasetId] = useState<number | null>(
    urlDatasetId ? Number(urlDatasetId) : null,
  )
  const [viz, setViz] = useState<DatasetVisualization | null>(null)
  const [runViz, setRunViz] = useState<RunVisualization | null>(null)
  const [selectedRunId, setSelectedRunId] = useState<number | null>(
    urlRunId ? Number(urlRunId) : null,
  )
  const [chartKind, setChartKind] = useState<ChartKind>('sensor_line')
  const [appliedRecommendation, setAppliedRecommendation] = useState(true)
  const [selectedSensors, setSelectedSensors] = useState<string[]>([])
  const [showAnomalies, setShowAnomalies] = useState(true)
  const [showGroundTruth, setShowGroundTruth] = useState(true)
  const [showScores, setShowScores] = useState(false)
  const [showNormalRange, setShowNormalRange] = useState(true)
  const [zoom, setZoom] = useState<{ start: number; end: number } | null>(null)
  const [loading, setLoading] = useState(false)
  const [loadingRun, setLoadingRun] = useState(false)
  const [error, setError] = useState('')
  const [openSensors, setOpenSensors] = useState(false)
  const chartHostRef = useRef<HTMLDivElement | null>(null)

  // ── dataset list ──────────────────────────────────────────────────────────
  useEffect(() => {
    api.listDatasets(1, 100).then(({ items }) => {
      setDatasets(items)
      if (!selectedDatasetId && items.length > 0) setSelectedDatasetId(items[0].id)
    }).catch(() => {})
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // ── dataset visualization payload ──────────────────────────────────────────
  const loadVisualization = useCallback(async (id: number) => {
    setLoading(true)
    setError('')
    setViz(null)
    setRunViz(null)
    setZoom(null)
    try {
      const data = await api.getDatasetVisualization(id)
      setViz(data)
      setSelectedSensors(
        data.recommendation.primary_sensors.length
          ? data.recommendation.primary_sensors
          : data.feature_columns.slice(0, 3),
      )
      const runId = urlRunId ? Number(urlRunId) : data.latest_run_id
      setSelectedRunId(runId ?? null)
      setAppliedRecommendation(true)
      setChartKind(data.recommendation.chart_type as ChartKind)
      if (data.recommendation.chart_type === 'ground_truth') setShowGroundTruth(true)
    } catch (err: any) {
      setError(err.message || 'Failed to load dataset visualization')
    } finally {
      setLoading(false)
    }
  }, [urlRunId])

  useEffect(() => {
    if (selectedDatasetId) loadVisualization(selectedDatasetId)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedDatasetId])

  // ── run overlay payload ────────────────────────────────────────────────────
  useEffect(() => {
    if (!selectedRunId) { setRunViz(null); return }
    let cancelled = false
    setLoadingRun(true)
    api.getRunVisualization(selectedRunId)
      .then((data) => { if (!cancelled) setRunViz(data) })
      .catch(() => { if (!cancelled) setRunViz(null) })
      .finally(() => { if (!cancelled) setLoadingRun(false) })
    return () => { cancelled = true }
  }, [selectedRunId])

  // ── derived data ───────────────────────────────────────────────────────────
  const sensorByName = useMemo(() => {
    const m = new Map<string, SensorSummary>()
    viz?.sensors.forEach((s) => m.set(s.name, s))
    return m
  }, [viz])

  const anomalyByRow = useMemo(() => {
    const m = new Map<number, AlignedAnomaly>()
    runViz?.anomalies.forEach((a) => { if (a.row_index !== null) m.set(a.row_index, a) })
    return m
  }, [runViz])

  const scoreByRow = useMemo(() => {
    const m = new Map<number, number>()
    runViz?.scores.rows.forEach((r) => m.set(r.row_index, r.score))
    return m
  }, [runViz])

  const shownSensors = useMemo(
    () => selectedSensors.filter((s) => viz?.feature_columns.includes(s) ?? false),
    [selectedSensors, viz],
  )

  const visibleRows = useMemo(() => {
    const rows = viz?.series.rows ?? []
    if (!zoom) return rows
    const { start, end } = zoom
    return rows.slice(start, end + 1)
  }, [viz, zoom])

  // Enrich rows with normalized values, overlay markers, ground-truth markers,
  // severity and score context. Keys with prefixes survive recharts dataKey use.
  const enrichedRows = useMemo(() => {
    const sensors = viz?.feature_columns ?? []
    const stats = new Map(sensors.map((s) => [s, sensorByName.get(s)]))
    return visibleRows.map((row) => {
      const ri = row.row_index
      const anomaly = anomalyByRow.get(ri)
      const out: any = {
        __ri: ri,
        timestamp: row.timestamp,
        __sev: anomaly?.severity,
        __score: showScores ? scoreByRow.get(ri) : undefined,
        __gt: row.__label ?? undefined,
        __color: {} as Record<string, string>,
      }
      sensors.forEach((col) => {
        out[col] = row[col] ?? null
        const st = stats.get(col)
        if (st && st.range > 0) {
          const v = typeof row[col] === 'number' ? (row[col] as number) : null
          out[`n:${col}`] = v === null ? null : Number(((v - st.median) / (st.range || 1)).toFixed(6))
          if (anomaly && (!anomaly.sensor || anomaly.sensor === col)) {
            out[`ov:${col}`] = v
            out[`nov:${col}`] = out[`n:${col}`]
          }
          if (row.__label === 1) {
            out[`gt:${col}`] = v
            out[`ngt:${col}`] = out[`n:${col}`]
          }
        }
      })
      shownSensors.forEach((col, i) => {
        out.__color[col] = LINE_COLORS[i % LINE_COLORS.length]
      })
      return out
    })
  }, [visibleRows, viz, sensorByName, anomalyByRow, scoreByRow, shownSensors, showScores])

  const scoreRows = useMemo(() => {
    if (!runViz) return []
    const rows = runViz.scores.rows.map((r) => {
      const anomaly = runViz.anomalies.find((a) => a.row_index === r.row_index)
      return {
        ...r,
        __sev: anomaly?.severity,
        __exceed: r.flag ? r.score : undefined,
      }
    })
    if (!zoom) return rows
    // Zoom maps to dataset-row indices; score rows share the same row_index key.
    const lo = visibleRows.length ? visibleRows[0].row_index : -1
    const hi = visibleRows.length ? visibleRows[visibleRows.length - 1].row_index : -1
    return rows.filter((r) => r.row_index >= lo && r.row_index <= hi)
  }, [runViz, zoom, visibleRows])

  const timelineRows = useMemo(() => {
    if (!runViz) return []
    const rows = runViz.anomalies.map((a) => ({
      timestamp: a.row_index !== null ? String(a.row_index) : a.timestamp,
      lane: a.is_sensor_fault ? 2 : (a.severity.toUpperCase().includes('CRITICAL') ? 3 : 1),
      sev: a.severity,
    }))
    if (!zoom) return rows
    const lo = visibleRows.length ? visibleRows[0].row_index : Number.NEGATIVE_INFINITY
    const hi = visibleRows.length ? visibleRows[visibleRows.length - 1].row_index : Number.POSITIVE_INFINITY
    return rows.filter((r) => {
      const ri = Number(r.timestamp)
      return Number.isFinite(ri) ? ri >= lo && ri <= hi : true
    })
  }, [runViz, zoom, visibleRows])

  const sensorStats = useMemo(
    () => shownSensors.map((s) => sensorByName.get(s)).filter((s): s is SensorSummary => !!s),
    [shownSensors, sensorByName],
  )

  const hasScores = !!runViz?.has_scores
  const hasRun = !!runViz
  const hasLabels = !!(viz?.label.present)

  const effectiveKind: ChartKind = useMemo(() => {
    if (chartKind === 'score' && !hasScores) {
      return hasRun ? 'sensor_line' : 'overview'
    }
    if (chartKind === 'timeline' && !hasRun) {
      return 'overview'
    }
    if (chartKind === 'ground_truth' && !hasLabels) {
      return hasRun ? 'sensor_line' : 'overview'
    }
    return chartKind
  }, [chartKind, hasRun, hasScores, hasLabels])
  const toggleSensor = (col: string) => {
    setSelectedSensors((prev) => {
      const has = prev.includes(col)
      const next = has ? prev.filter((c) => c !== col) : [...prev, col]
      return next.length ? next : prev
    })
  }

  const exportCSV = () => {
    if (!viz) return
    const cols = ['row_index', 'timestamp', ...shownSensors]
    if (viz.label.present) cols.push(`label(${viz.label.column ?? 'label'})`)
    if (runViz) { cols.push('severity'); if (showScores) cols.push('anomaly_score') }
    const header = cols.join(',')
    const body = enrichedRows.map((r: any) => cols.map((c) => {
      if (c === 'timestamp') return String(r.timestamp ?? '')
      if (c.startsWith('label(')) return r.__gt ?? 0
      if (c === 'anomaly_score') return r.__score ?? ''
      if (c === 'severity') return r.__sev ?? ''
      return r[c] ?? ''
    }).join(',')).join('\n')
    const blob = new Blob([header + '\n' + body], { type: 'text/csv' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `dataset_${viz.dataset_id}_chart.csv`
    document.body.appendChild(a); a.click(); a.remove()
    URL.revokeObjectURL(url)
    toast({ description: 'Analyzed chart data exported as CSV.' })
  }

  const exportPNG = () => {
    const host = chartHostRef.current
    if (!host) return
    const svgs = Array.from(host.querySelectorAll('svg.recharts-surface')) as SVGSVGElement[]
    if (!svgs.length) { toast({ description: 'Nothing to export yet.' }); return }
    const serializer = new XMLSerializer()
    const images = svgs.map((svg) => {
      const clone = svg.cloneNode(true) as SVGSVGElement
      clone.setAttribute('xmlns', 'http://www.w3.org/2000/svg')
      const rect = svg.getBoundingClientRect()
      return {
        data: 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(serializer.serializeToString(clone)),
        w: Math.max(rect.width, 320),
        h: Math.max(rect.height, 200),
      }
    })
    const width = Math.max(...images.map((i) => i.w))
    const height = images.reduce((acc, i) => acc + i.h, 0)
    const canvas = document.createElement('canvas')
    canvas.width = Math.ceil(width * 2)
    canvas.height = Math.ceil(height * 2)
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    ctx.fillStyle = '#ffffff'
    ctx.fillRect(0, 0, canvas.width, canvas.height)
    let y = 0
    let pending = images.length
    images.forEach((img) => {
      const image = new Image()
      image.onload = () => {
        ctx.drawImage(image, 0, y * 2, img.w * 2, img.h * 2)
        y += img.h
        pending -= 1
        if (pending === 0) {
          const link = document.createElement('a')
          link.download = `tsad_chart_dataset_${viz?.dataset_id ?? 'x'}${runViz ? `_run_${runViz.run_id}` : ''}.png`
          link.href = canvas.toDataURL('image/png')
          document.body.appendChild(link); link.click(); link.remove()
          toast({ description: 'Chart exported as PNG.' })
        }
      }
      image.onerror = () => {
        pending -= 1
        if (pending === 0) toast({ description: 'PNG export failed in this browser.' })
      }
      image.src = img.data
    })
  }

  const optionEnabled = (kind: ChartKind): boolean => {
    if (kind === 'score') return hasScores
    if (kind === 'timeline') return hasRun
    if (kind === 'ground_truth') return hasLabels
    return true
  }

  // ── chart blocks ───────────────────────────────────────────────────────────
  const xKey = useMemo(
    () => ((viz?.series.rows.some((r) => r.timestamp)) ? 'timestamp' : '__ri'),
    [viz],
  )

  const axisProps = {
    tick: { fontSize: 10, fill: 'hsl(var(--muted-foreground))' },
    tickLine: false as const,
    axisLine: false as const,
  }

  const brushEl = (dataKey = 'timestamp') => (
    <Brush
      dataKey={dataKey}
      height={18}
      stroke="hsl(var(--border))"
      fill="hsl(var(--muted))"
      travellerWidth={6}
      onChange={(e: any) => {
        if (e && typeof e.startIndex === 'number' && typeof e.endIndex === 'number') {
          setZoom({ start: e.startIndex, end: e.endIndex })
        }
      }}
    />
  )

  const renderSensorChart = (sensor: string, withBrush: boolean) => {
    const st = sensorByName.get(sensor)
    const pad = st ? Math.max((st.max - st.min) * 0.08, 0.05 * Math.max(Math.abs(st.max), 1)) : 0
    const gt = effectiveKind === 'ground_truth' ? true : showGroundTruth && hasLabels
    const anomaliesOn = showAnomalies && hasRun && effectiveKind !== 'ground_truth'
    return (
      <div key={sensor} className="space-y-1">
        <div className="flex items-center justify-between px-1">
          <p className="text-xs font-semibold text-foreground truncate">{sensor}</p>
          {st && (
            <p className="text-[10px] text-muted-foreground font-mono">
              [{fmtNum(st.min)} … {fmtNum(st.max)}]
            </p>
          )}
        </div>
        <ResponsiveContainer width="100%" height={220}>
          <ComposedChart data={enrichedRows} margin={{ top: 6, right: 14, left: 0, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" vertical={false} />
            <XAxis dataKey={xKey} {...axisProps}
              tickFormatter={(v: string) => fmtTs(v)} interval="preserveStartEnd" minTickGap={28} />
            <YAxis {...axisProps} width={58}
              domain={st ? [st.min - pad, st.max + pad] : undefined}
              tickFormatter={(v: number) => fmtNum(v)} />
            <Tooltip content={<SmartTooltip sensors={[sensor]} runViz={runViz} />} />
            {st && showNormalRange && (
              <ReferenceArea
                y1={st.normal_low} y2={st.normal_high}
                fill="#10b981" fillOpacity={0.08} stroke="#10b981" strokeOpacity={0.18}
                ifOverflow="extendDomain"
              />
            )}
            {anomaliesOn && (
              <Scatter dataKey={`ov:${sensor}`} shape={anomalyShape} legendType="none" isAnimationActive={false} />
            )}
            {gt && (
              <Scatter dataKey={`gt:${sensor}`} shape={gtShape} legendType="none" isAnimationActive={false} />
            )}
            <Line type="monotone" dataKey={sensor} stroke="#3b82f6" strokeWidth={1.6} dot={false} connectNulls />
            {withBrush && brushEl(xKey)}
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    )
  }

  const renderNormalizedChart = () => (
    <ResponsiveContainer width="100%" height={380}>
      <ComposedChart data={enrichedRows} margin={{ top: 8, right: 16, left: 0, bottom: 0 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" vertical={false} />
        <XAxis dataKey={xKey} {...axisProps} tickFormatter={(v: string) => fmtTs(v)} interval="preserveStartEnd" minTickGap={28} />
        <YAxis {...axisProps} width={58} tickFormatter={(v: number) => fmtNum(v)}
          label={{ value: 'normalized (median-centred / range)', position: 'insideBottom', offset: -2, fontSize: 9 }} />
        <Tooltip content={<SmartTooltip sensors={shownSensors} runViz={runViz} />} />
        <Legend iconType="circle" wrapperStyle={{ fontSize: 11 }} />
        {shownSensors.map((col, i) => (
          <Line
            key={col} type="monotone" dataKey={`n:${col}`} name={col}
            stroke={LINE_COLORS[i % LINE_COLORS.length]} strokeWidth={1.5} dot={false} connectNulls
          />
        ))}
        {showAnomalies && hasRun && shownSensors.slice(0, 1).map((col) => (
          <Scatter key={`ov-${col}`} dataKey={`nov:${col}`} name="detected anomaly" shape={anomalyShape} isAnimationActive={false} />
        ))}
        {showGroundTruth && hasLabels && shownSensors.slice(0, 1).map((col) => (
          <Scatter key={`gt-${col}`} dataKey={`ngt:${col}`} name="ground-truth attack" shape={gtShape} isAnimationActive={false} />
        ))}
        {brushEl(xKey)}
      </ComposedChart>
    </ResponsiveContainer>
  )

  const renderScoreChart = () => (
    <ResponsiveContainer width="100%" height={380}>
      <ComposedChart data={scoreRows} margin={{ top: 8, right: 16, left: 0, bottom: 0 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" vertical={false} />
        <XAxis dataKey="timestamp" {...axisProps} tickFormatter={(v: string) => fmtTs(v)} interval="preserveStartEnd" minTickGap={28} />
        <YAxis {...axisProps} width={64} tickFormatter={(v: number) => fmtNum(v)}
          label={{ value: 'anomaly score (model)', position: 'insideBottom', offset: -2, fontSize: 9 }} />
        <Tooltip content={<SmartTooltip sensors={[]} runViz={runViz} />} />
        <Legend iconType="circle" wrapperStyle={{ fontSize: 11 }} />
        {runViz?.threshold !== null && runViz?.threshold !== undefined && (
          <ReferenceLine
            y={runViz.threshold} stroke={SEV_CRITICAL} strokeDasharray="5 4"
            label={{ value: `threshold ${fmtNum(runViz.threshold)}`, fontSize: 10, fill: SEV_CRITICAL, position: 'insideTopRight' }}
          />
        )}
        <Scatter dataKey="__exceed" name="flagged point" shape={anomalyShape} isAnimationActive={false} />
        <Line type="monotone" dataKey="score" name="anomaly score" stroke="#6366f1" strokeWidth={1.6} dot={false} connectNulls />
        {brushEl('timestamp')}
      </ComposedChart>
    </ResponsiveContainer>
  )

  const renderTimelineChart = () => (
    <ResponsiveContainer width="100%" height={260}>
      <ComposedChart data={timelineRows} margin={{ top: 8, right: 16, left: 0, bottom: 0 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" vertical={false} />
        <XAxis dataKey="timestamp" {...axisProps} interval="preserveStartEnd" minTickGap={28}
          tickFormatter={(v: string) => (Number.isFinite(Number(v)) ? `row ${v}` : fmtTs(v))} />
        <YAxis {...axisProps} width={110} domain={[-0.4, 3.6]}
          ticks={[0, 1, 2, 3]}
          tickFormatter={(v: number) => ['', 'WARNING', 'SENSOR FAULT', 'CRITICAL'][v] ?? ''} />
        <Tooltip
          content={({ active, payload }: any) => {
            if (!active || !payload?.length) return null
            const p = payload[0]?.payload ?? {}
            return (
              <div className="bg-background border border-border rounded-lg shadow-lg p-2.5 text-xs">
                <p className="font-medium">{p.timestamp ? fmtTs(p.timestamp) : `row ${p.timestamp}`}</p>
                <p style={{ color: severityColor(p.sev) }} className="font-semibold">{p.sev}</p>
              </div>
            )
          }}
        />
        <ReferenceLine y={0} stroke="#10b981" strokeWidth={3} opacity={0.5}
          label={{ value: 'normal operation', fontSize: 10, fill: '#10b981', position: 'insideBottomLeft' }} />
        <Scatter dataKey="lane" shape={timelineShape} legendType="none" isAnimationActive={false} />
        {brushEl('timestamp')}
      </ComposedChart>
    </ResponsiveContainer>
  )

  const renderCharts = () => {
    if (!viz) return null
    if (effectiveKind === 'score') {
      return (
        <div className="space-y-3">
          {renderScoreChart()}
          {runViz?.score_note && (
            <p className="text-xs text-amber-600 dark:text-amber-400">{runViz.score_note}</p>
          )}
          <p className="text-[11px] text-muted-foreground">
            Anomaly scores are model outputs and are plotted on their own axis, separate from sensor readings.
          </p>
        </div>
      )
    }
    if (effectiveKind === 'timeline') {
      return (
        <div className="space-y-3">
          {renderTimelineChart()}
          <div className="flex flex-wrap items-center gap-3 text-xs text-muted-foreground">
            <span className="flex items-center gap-1"><span className="w-3 h-0.5 bg-green-500 inline-block" /> Normal periods</span>
            <span className="flex items-center gap-1"><span className="w-2 h-2 rounded-sm bg-amber-500 inline-block" /> Warning</span>
            <span className="flex items-center gap-1"><span className="w-2 h-2 rounded-sm bg-red-500 inline-block" /> Critical</span>
            <span className="flex items-center gap-1"><span className="w-2 h-2 rounded-sm bg-violet-500 inline-block" /> Sensor fault candidate</span>
          </div>
        </div>
      )
    }
    if (effectiveKind === 'normalized') {
      return renderNormalizedChart()
    }
    // sensor_line | ground_truth | small_multiples | overview -> per-sensor charts
    return (
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
        {shownSensors.map((s, i) => renderSensorChart(s, i === 0))}
      </div>
    )
  }

  const recommendation = viz?.recommendation

  // ── render ─────────────────────────────────────────────────────────────────
  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight flex items-center gap-2">
            <TrendingUp className="w-6 h-6 text-blue-500" />
            Dataset Chart Explorer
          </h1>
          <p className="text-muted-foreground">
            Intelligent visualization for industrial sensor time series — recommended charts, anomaly overlays, and model scores.
          </p>
        </div>
        <div className="flex items-center gap-2 flex-wrap">
          <Button variant="outline" size="sm" onClick={exportPNG} disabled={!viz}>
            <ImageDown className="w-3 h-3 mr-1" /> Export PNG
          </Button>
          <Button variant="outline" size="sm" onClick={exportCSV} disabled={!viz}>
            <Download className="w-3 h-3 mr-1" /> Export CSV
          </Button>
          {runViz && (
            <Button variant="outline" size="sm" onClick={() => api.downloadAnomaliesCsv(runViz.run_id)}>
              <FileJson className="w-3 h-3 mr-1" /> Anomaly CSV
            </Button>
          )}
          <Button variant="outline" size="sm"
            onClick={() => selectedDatasetId && loadVisualization(selectedDatasetId)} disabled={loading}>
            <RefreshCw className={`w-3 h-3 mr-1 ${loading ? 'animate-spin' : ''}`} /> Refresh
          </Button>
        </div>
      </div>

      {/* Recommendation banner */}
      {recommendation && (
        <Card className="border-blue-500/40 bg-blue-500/5">
          <CardContent className="p-4 space-y-2">
            <div className="flex flex-wrap items-center gap-2">
              <Badge className="bg-blue-600 text-white gap-1">
                <Sparkles className="w-3 h-3" /> Recommended Visualization
              </Badge>
              <span className="text-sm font-semibold text-foreground">{recommendation.label}</span>
              {!appliedRecommendation && (
                <button
                  className="text-xs text-blue-500 hover:underline"
                  onClick={() => {
                    setChartKind(recommendation.chart_type as ChartKind)
                    setAppliedRecommendation(true)
                  }}
                >
                  Apply recommendation
                </button>
              )}
            </div>
            <p className="text-sm text-muted-foreground">{recommendation.reason}</p>
            {(recommendation.reasons.length > 1) && (
              <ul className="text-xs text-muted-foreground list-disc pl-5 space-y-0.5">
                {recommendation.reasons.slice(1).map((r, i) => <li key={i}>{r}</li>)}
              </ul>
            )}
            <div className="flex flex-wrap gap-1.5 pt-1">
              {recommendation.available_types.map((t) => (
                <button
                  key={t.type}
                  title={t.reason}
                  onClick={() => {
                    setChartKind(t.type as ChartKind)
                    setAppliedRecommendation(t.type === recommendation.chart_type)
                  }}
                  className={`text-[11px] px-2 py-1 rounded-full border transition-colors
                    ${effectiveKind === t.type
                      ? 'bg-blue-600 text-white border-blue-600'
                      : 'border-border text-muted-foreground hover:bg-accent'}`}
                >
                  {t.label}
                </button>
              ))}
            </div>
            {recommendation.label_note && (
              <p className="text-xs text-amber-600 dark:text-amber-400">{recommendation.label_note}</p>
            )}
            {recommendation.model_note && (
              <p className="text-xs text-muted-foreground">{recommendation.model_note}</p>
            )}
          </CardContent>
        </Card>
      )}

      {/* Controls */}
      <Card>
        <CardContent className="p-4 space-y-4">
          <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
            {/* Dataset */}
            <div className="flex flex-col gap-1.5">
              <label className="text-xs font-medium text-muted-foreground uppercase tracking-wider">Dataset</label>
              <select
                value={selectedDatasetId ?? ''}
                onChange={(e) => setSelectedDatasetId(Number(e.target.value))}
                className="h-10 px-3 rounded-md border border-input bg-background text-sm focus:outline-none focus:ring-2 focus:ring-ring"
              >
                <option value="">Select dataset…</option>
                {datasets.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.filename} ({d.row_count.toLocaleString()} rows)
                  </option>
                ))}
              </select>
            </div>

            {/* Model run */}
            <div className="flex flex-col gap-1.5">
              <label className="text-xs font-medium text-muted-foreground uppercase tracking-wider">Model Run</label>
              <select
                value={selectedRunId ?? ''}
                onChange={(e) => setSelectedRunId(e.target.value ? Number(e.target.value) : null)}
                className="h-10 px-3 rounded-md border border-input bg-background text-sm focus:outline-none focus:ring-2 focus:ring-ring"
              >
                <option value="">No model overlay</option>
                {(viz?.runs ?? []).map((r) => (
                  <option key={r.id} value={r.id}>
                    #{r.id} · {r.algorithm ?? r.model_name ?? 'model'} · {r.status}
                    {r.anomaly_count ? ` · ${r.anomaly_count} anomalies` : ''}
                  </option>
                ))}
              </select>
            </div>

            {/* Sensor picker */}
            <div className="flex flex-col gap-1.5">
              <label className="text-xs font-medium text-muted-foreground uppercase tracking-wider">
                Sensors ({shownSensors.length}/{viz?.feature_columns.length ?? 0})
              </label>
              <div className="relative">
                <button
                  onClick={() => setOpenSensors((v) => !v)}
                  className="w-full h-10 px-3 flex items-center justify-between rounded-md border border-input bg-background text-sm text-muted-foreground hover:bg-accent transition-colors"
                >
                  <span className="truncate">
                    {shownSensors.length
                      ? `${shownSensors.slice(0, 2).join(', ')}${shownSensors.length > 2 ? ` +${shownSensors.length - 2}` : ''}`
                      : 'Select sensors…'}
                  </span>
                  <ChevronDown className={`w-4 h-4 shrink-0 transition-transform ${openSensors ? 'rotate-180' : ''}`} />
                </button>
                {openSensors && (
                  <div className="absolute top-11 left-0 right-0 z-50 bg-background border border-border rounded-lg shadow-lg p-2 max-h-64 overflow-y-auto">
                    {(viz?.feature_columns ?? []).map((col) => {
                      const isPrimary = viz?.primary_sensors.includes(col)
                      const isAnomalous = viz?.anomalous_sensors.includes(col)
                      const idx = viz?.feature_columns.indexOf(col) ?? 0
                      return (
                        <label key={col} className="flex items-center gap-2 px-2 py-1.5 rounded hover:bg-accent cursor-pointer text-sm">
                          <input
                            type="checkbox"
                            checked={selectedSensors.includes(col)}
                            onChange={() => toggleSensor(col)}
                            className="rounded"
                          />
                          <span className="w-2.5 h-2.5 rounded-full shrink-0"
                            style={{ background: LINE_COLORS[idx % LINE_COLORS.length] }} />
                          <span className="truncate">{col}</span>
                          {isPrimary && <Badge className="text-[9px] ml-auto">focus</Badge>}
                          {isAnomalous && <span title="contains strong deviations" className="text-[10px] text-red-500">▲</span>}
                        </label>
                      )
                    })}
                  </div>
                )}
              </div>
            </div>

            {/* Zoom */}
            <div className="flex flex-col gap-1.5">
              <label className="text-xs font-medium text-muted-foreground uppercase tracking-wider">Zoom</label>
              <div className="flex gap-2">
                <div className="flex-1 h-10 px-3 flex items-center rounded-md border border-input bg-background text-xs text-muted-foreground truncate">
                  {zoom
                    ? `${zoom.end - zoom.start + 1} of ${viz?.series.points ?? 0} points`
                    : `${viz?.series.points ?? 0} points${viz?.series.downsampled ? ` (of ${viz.series.total_rows.toLocaleString()} rows)` : ''}`}
                </div>
                <Button variant="outline" size="sm" className="h-10" disabled={!zoom}
                  onClick={() => setZoom(null)}>
                  <Maximize2 className="w-3 h-3 mr-1" /> Reset
                </Button>
              </div>
            </div>
          </div>

          {/* Chart kinds + toggles */}
          <div className="flex flex-col lg:flex-row gap-4 lg:items-end justify-between">
            <div className="flex flex-col gap-1.5">
              <label className="text-xs font-medium text-muted-foreground uppercase tracking-wider">Chart Type</label>
              <div className="flex flex-wrap gap-1">
                {CHART_OPTIONS.map(({ kind, label, icon: Icon }) => {
                  const enabled = optionEnabled(kind)
                  return (
                    <button
                      key={kind}
                      disabled={!enabled}
                      title={enabled ? label : `${label} — unavailable for this dataset/run`}
                      onClick={() => { setChartKind(kind); setAppliedRecommendation(kind === recommendation?.chart_type) }}
                      className={`flex items-center justify-center gap-1 px-2.5 h-9 rounded-md border text-xs font-medium transition-all
                        ${effectiveKind === kind
                          ? 'bg-blue-600 text-white border-blue-600'
                          : enabled
                            ? 'bg-background border-input text-muted-foreground hover:bg-accent'
                            : 'bg-background border-input text-muted-foreground/40 cursor-not-allowed'}`}
                    >
                      <Icon className="w-3.5 h-3.5" />
                      <span className="hidden sm:inline">{label}</span>
                    </button>
                  )
                })}
              </div>
            </div>

            <div className="flex flex-wrap gap-2">
              {([
                { on: showAnomalies && hasRun, set: () => setShowAnomalies((v) => !v), label: 'Anomaly overlay', disabled: !hasRun },
                { on: showGroundTruth && hasLabels, set: () => setShowGroundTruth((v) => !v), label: 'Ground truth', disabled: !hasLabels },
                { on: showScores, set: () => setShowScores((v) => !v), label: 'Score column', disabled: !hasScores },
                { on: showNormalRange, set: () => setShowNormalRange((v) => !v), label: 'Normal range', disabled: false },
              ] as const).map(({ on, set, label, disabled }) => (
                <button
                  key={label}
                  disabled={disabled}
                  onClick={set}
                  title={disabled ? `${label} — not available for this selection` : `Toggle ${label.toLowerCase()}`}
                  className={`h-9 px-3 flex items-center gap-1.5 rounded-md border text-xs font-medium transition-colors
                    ${disabled
                      ? 'border-input text-muted-foreground/40 cursor-not-allowed'
                      : on
                        ? 'bg-blue-50 dark:bg-blue-950 border-blue-300 text-blue-600'
                        : 'border-input text-muted-foreground hover:bg-accent'}`}
                >
                  {on ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
                  {label}
                </button>
              ))}
            </div>
          </div>
        </CardContent>
      </Card>

      {/* Run summary strip */}
      {runViz && (
        <div className="grid grid-cols-2 md:grid-cols-6 gap-2 text-xs">
          {[
            { label: 'Run', value: `#${runViz.run_id} ${runViz.algorithm ?? ''}` },
            { label: 'Status', value: runViz.status },
            { label: 'Anomalies', value: `${runViz.anomaly_count}` },
            { label: 'Share of rows', value: runViz.anomaly_percentage !== null ? `${runViz.anomaly_percentage.toFixed(2)}%` : '—' },
            { label: 'Threshold', value: runViz.threshold !== null ? fmtNum(runViz.threshold) : '—' },
            { label: 'Scores', value: runViz.has_scores ? `${runViz.scores.points} pts` : 'not persisted' },
          ].map(({ label, value }) => (
            <div key={label} className="bg-muted/50 rounded p-2 border border-border">
              <p className="text-muted-foreground">{label}</p>
              <p className="font-mono font-semibold text-foreground truncate">{value}</p>
            </div>
          ))}
        </div>
      )}
      {runViz && Object.keys(runViz.severity_counts).length > 0 && (
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span className="text-muted-foreground">Detected classes:</span>
          {Object.entries(runViz.severity_counts).map(([sev, count]) => (
            <span key={sev} className="px-2 py-1 rounded-full border font-medium"
              style={{ color: severityColor(sev), borderColor: severityColor(sev) + '55', background: severityColor(sev) + '12' }}>
              {sev} · {count}
            </span>
          ))}
        </div>
      )}

      {/* Charts */}
      <Card>
        <CardHeader className="pb-2">
          <div className="flex items-center justify-between gap-2">
            <CardTitle className="text-sm flex items-center gap-2">
              <Activity className="w-4 h-4 text-blue-500" />
              {CHART_OPTIONS.find((c) => c.kind === effectiveKind)?.label ?? 'Chart'}
              {viz?.timestamp_column && (
                <span className="text-muted-foreground font-normal text-xs">— x: {viz.timestamp_column}</span>
              )}
            </CardTitle>
            {loadingRun && <span className="text-xs text-muted-foreground animate-pulse">loading run overlay…</span>}
          </div>
        </CardHeader>
        <CardContent>
          <div ref={chartHostRef}>
            {loading ? (
              <div className="space-y-2">
                <Skeleton className="h-6 w-48" />
                <Skeleton className="h-[360px] w-full" />
              </div>
            ) : error ? (
              <div className="flex flex-col items-center justify-center h-64 text-muted-foreground gap-3">
                <AlertTriangle className="w-10 h-10 opacity-30" />
                <p className="text-sm">{error}</p>
                <Button variant="outline" size="sm" onClick={() => selectedDatasetId && loadVisualization(selectedDatasetId)}>
                  Retry
                </Button>
              </div>
            ) : !viz ? (
              <div className="flex flex-col items-center justify-center h-64 text-muted-foreground gap-3">
                <TrendingUp className="w-10 h-10 opacity-30" />
                <p className="text-sm">Select a dataset to render its chart.</p>
                <Button variant="outline" size="sm" onClick={() => navigate('/upload')}>
                  Upload a dataset
                </Button>
              </div>
            ) : (
              renderCharts()
            )}
          </div>

          {/* Legend */}
          {viz && (
            <div className="flex flex-wrap items-center gap-3 mt-3 text-xs text-muted-foreground">
              <span className="flex items-center gap-1"><span className="w-3 h-0.5 bg-blue-500 inline-block" /> Sensor reading</span>
              {showNormalRange && <span className="flex items-center gap-1"><span className="w-3 h-2 bg-green-500/20 border border-green-500/40 inline-block" /> Estimated normal range</span>}
              {showAnomalies && hasRun && <span className="flex items-center gap-1"><span className="w-2 h-2 rounded-full bg-red-500 inline-block" /> Detected critical</span>}
              {showAnomalies && hasRun && <span className="flex items-center gap-1"><span className="w-2 h-2 rounded-full bg-amber-500 inline-block" /> Detected warning</span>}
              {runViz?.has_sensor_faults && <span className="flex items-center gap-1"><span className="w-2 h-2 rounded-full bg-violet-500 inline-block" /> Sensor fault candidate</span>}
              {hasLabels && showGroundTruth && (
                <span className="flex items-center gap-1">
                  <span className="w-2 h-2 rotate-45 bg-red-900 inline-block" /> Ground-truth attack label
                </span>
              )}
              {hasScores && showScores && <span className="flex items-center gap-1"><span className="w-3 h-0.5 bg-indigo-500 inline-block" /> Anomaly score axis view</span>}
            </div>
          )}

          {/* Chart-view captions */}
          {viz && effectiveKind === 'overview' && !hasRun && (
            <p className="mt-3 text-xs text-muted-foreground border border-border rounded-md p-2 bg-muted/40">
              Model-based anomaly detection has not been executed for this dataset yet. The charts above show
              raw sensor behaviour only. Start an analysis to overlay detected anomalies and scores.
            </p>
          )}
          {viz && effectiveKind === 'ground_truth' && (
            <p className="mt-3 text-xs text-muted-foreground border border-border rounded-md p-2 bg-muted/40">
              Dark-red diamonds mark ground-truth labels from the uploaded file. They are dataset labels, not
              model predictions; run a model to compare detections against them.
            </p>
          )}
          {viz && hasRun && !runViz?.has_scores && effectiveKind === 'score' && (
            <p className="mt-3 text-xs text-amber-600 dark:text-amber-400">
              No anomaly score series is available for this run; scores are never fabricated.
            </p>
          )}
        </CardContent>
      </Card>

      {/* Dataset quality notes */}
      {viz && viz.quality.notes.length > 0 && (
        <Card>
          <CardHeader className="pb-2">
            <CardTitle className="text-sm">Dataset Quality & Sampling</CardTitle>
          </CardHeader>
          <CardContent className="pt-0">
            <ul className="text-xs text-muted-foreground list-disc pl-5 space-y-1">
              {viz.quality.notes.map((n, i) => <li key={i}>{n}</li>)}
            </ul>
          </CardContent>
        </Card>
      )}

      {/* Sensor statistics */}
      {sensorStats.length > 0 && (
        <div className="space-y-3">
          <h2 className="text-sm font-semibold text-muted-foreground uppercase tracking-wider">
            Sensor Statistics (full dataset)
          </h2>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {sensorStats.map((s) => (
              <Card key={s.name} className="border-border">
                <CardHeader className="pb-2">
                  <CardTitle className="text-xs flex items-center gap-2">
                    <span className="w-2.5 h-2.5 rounded-full bg-blue-500 shrink-0" />
                    {s.name}
                    {s.missing > 0 && (
                      <Badge variant="warning" className="text-[9px]">{s.missing} missing</Badge>
                    )}
                  </CardTitle>
                </CardHeader>
                <CardContent className="pt-0">
                  <div className="grid grid-cols-3 md:grid-cols-4 gap-2 text-xs">
                    {[
                      { label: 'Min', value: fmtNum(s.min) },
                      { label: 'Max', value: fmtNum(s.max) },
                      { label: 'Mean', value: fmtNum(s.mean) },
                      { label: 'Std Dev', value: fmtNum(s.std) },
                      { label: 'Normal band', value: `${fmtNum(s.normal_low)} … ${fmtNum(s.normal_high)}` },
                      { label: 'Max robust z', value: fmtNum(s.max_robust_z) },
                      { label: 'Level shift (robust σ)', value: fmtNum(s.level_shift_z) },
                      { label: 'Missing', value: String(s.missing) },
                    ].map(({ label, value }) => (
                      <div key={label} className="bg-muted/50 rounded p-2 border border-border">
                        <p className="text-muted-foreground">{label}</p>
                        <p className="font-mono font-semibold text-foreground truncate">{value}</p>
                      </div>
                    ))}
                  </div>
                </CardContent>
              </Card>
            ))}
          </div>
        </div>
      )}

      {/* Anomaly events table */}
      {runViz && runViz.anomalies.length > 0 && (
        <Card>
          <CardHeader>
            <CardTitle className="text-sm flex items-center gap-2">
              <AlertTriangle className="w-4 h-4 text-red-500" />
              Detected Anomaly Events (run #{runViz.run_id})
              <Badge variant="danger" className="ml-1">{runViz.anomaly_count}</Badge>
            </CardTitle>
          </CardHeader>
          <CardContent className="p-0">
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse">
                <thead>
                  <tr className="border-b border-border">
                    {['Row', 'Timestamp', 'Score', 'Severity', 'Sensor', 'Model'].map((h) => (
                      <th key={h} className="px-4 pb-3 pt-4 text-xs font-medium text-muted-foreground">{h}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {runViz.anomalies.slice(0, 50).map((a) => (
                    <tr key={`${a.row_index}-${a.timestamp}`} className="border-b border-border/50 hover:bg-accent">
                      <td className="px-4 py-2.5 text-xs font-mono text-muted-foreground">{a.row_index ?? '—'}</td>
                      <td className="px-4 py-2.5 text-xs font-mono text-muted-foreground">
                        {fmtTs(a.timestamp)}
                      </td>
                      <td className="px-4 py-2.5 text-xs font-mono font-semibold text-foreground">
                        {a.anomaly_score.toFixed(4)}
                      </td>
                      <td className="px-4 py-2.5">
                        <Badge
                          variant={a.severity === 'CRITICAL' ? 'danger' : a.severity.includes('FAULT') ? 'secondary' : 'warning'}
                          className="text-[10px]"
                          style={{ color: severityColor(a.severity) }}
                        >
                          {a.severity}
                        </Badge>
                      </td>
                      <td className="px-4 py-2.5 text-xs text-muted-foreground">{a.sensor ?? '—'}</td>
                      <td className="px-4 py-2.5 text-xs text-muted-foreground">{a.model_name ?? '—'}</td>
                    </tr>
                  ))}
                  {runViz.anomalies.length > 50 && (
                    <tr>
                      <td colSpan={6} className="px-4 py-3 text-xs text-muted-foreground text-center">
                        Showing first 50 of {runViz.anomalies.length} aligned events.
                        <button className="ml-2 text-blue-500 hover:underline"
                          onClick={() => navigate(`/anomalies?run_id=${runViz.run_id}`)}>
                          View all →
                        </button>
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </CardContent>
        </Card>
      )}
    </div>
  )
}
