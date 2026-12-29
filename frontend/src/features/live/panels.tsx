import { memo, useEffect, useState } from 'react'
import { Area, AreaChart, ResponsiveContainer, YAxis } from 'recharts'
import { Cpu, HardDrive, MemoryStick, Network, Play, Maximize, RotateCw, ShieldCheck, Square, Thermometer } from 'lucide-react'
import { Card } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { cn } from '@/lib/utils'
import { last, clock, fmt, METRICS, RULES, withGaps, type MetricId, type Series } from './config'
import { live, type LiveState } from './store'
import type { Alert, ProcessUsage, RuleKey, Sample } from './types'

const ICONS = { cpu: Cpu, memory: MemoryStick, disk: HardDrive, network: Network, temperature: Thermometer }

const TONE = {
  normal: 'text-electric bg-electric/10 border-electric/30',
  warning: 'text-amber-400 bg-amber-500/10 border-amber-500/30',
  critical: 'text-red-400 bg-red-500/10 border-red-500/30',
  neutral: 'text-slate-400 bg-slate-500/10 border-slate-500/30',
}

const Pill = ({ tone, children }: { tone: keyof typeof TONE; children: React.ReactNode }) => (
  <span className={cn('rounded-sm border px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wider whitespace-nowrap', TONE[tone])}>{children}</span>
)

export function MonitorHeader({ state }: { state: LiveState }) {
  const [now, setNow] = useState(Date.now())
  useEffect(() => {
    const id = window.setInterval(() => setNow(Date.now()), 1000)
    return () => window.clearInterval(id)
  }, [])
  const latest = last(state.history)
  const isLive = state.status === 'live'
  const label = { idle: 'Idle', connecting: 'Connecting', live: 'Connected', reconnecting: 'Reconnecting', stopped: 'Stopped' }[state.status]

  return (
    <header className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
      <div>
        <div className="flex flex-wrap items-center gap-3">
          <h1 className="text-xl md:text-2xl font-bold tracking-tight">LIVE INDUSTRIAL HEALTH MONITOR</h1>
          <span className={cn('inline-flex items-center gap-2 rounded-sm border px-3 py-1 text-xs font-bold', isLive ? TONE.normal : state.status === 'reconnecting' ? TONE.warning : TONE.neutral)}>
            <span className={cn('h-2 w-2 rounded-full bg-current', isLive && 'animate-pulse')} />
            {isLive ? 'LIVE' : 'NOT LIVE'}
          </span>
        </div>
        <p className="text-xs text-muted-foreground">Real-time telemetry monitoring and intelligent anomaly observation.</p>
      </div>
      <div className="flex flex-wrap items-center gap-3">
        <div className="text-right text-xs">
          <p className="font-medium">{label}{latest ? ` · ${latest.host} (${latest.platform})` : ''}</p>
          <p className="font-mono text-muted-foreground">{new Date(now).toLocaleDateString()} {clock(now)}</p>
        </div>
        <Button onClick={state.running ? live.stop : live.start} variant={state.running ? 'outline' : 'default'}>
          {state.running ? <Square className="w-4 h-4 mr-1.5" /> : <Play className="w-4 h-4 mr-1.5" />}
          {state.running ? 'Stop Monitoring' : 'Start Monitoring'}
        </Button>
        <Button variant="outline" size="icon" onClick={live.reconnect} aria-label="Reconnect"><RotateCw className="w-4 h-4" /></Button>
        <Button
          variant="outline" size="icon" aria-label="Toggle full screen" title="Full screen"
          onClick={() => void (document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen())}
        >
          <Maximize className="w-4 h-4" />
        </Button>
      </div>
    </header>
  )
}

const Spark = memo(function Spark({ history, series, percent, height }: { history: Sample[]; series: Series[]; percent: boolean; height: number }) {
  return (
    <div style={{ height }}>
      <ResponsiveContainer width="100%" height="100%">
        <AreaChart data={withGaps(history.slice(-60))} margin={{ top: 4, bottom: 0, left: 0, right: 0 }}>
          <YAxis hide domain={percent ? [0, 100] : [0, (max: number) => Math.max(max, 1)]} />
          {series.map((s) => (
            <Area key={s.key} dataKey={s.key} type="monotone" stroke={s.color} fill={s.color} fillOpacity={0.12} strokeWidth={1.8} isAnimationActive={false} />
          ))}
        </AreaChart>
      </ResponsiveContainer>
    </div>
  )
})

const total = (s: Sample | undefined, series: Series[]) => {
  const values = series.map((x) => s?.[x.key]).filter((v): v is number => v != null)
  return values.length ? values.reduce((a, b) => a + b, 0) : null
}

export function SummaryCards({ state, selected, onSelect }: { state: LiveState; selected: string; onSelect: (id: MetricId) => void }) {
  const latest = last(state.history)
  const previous = last(state.history, 2)
  const stale = state.status !== 'live'

  return (
    <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
      {(['cpu', 'memory', 'disk', 'network'] as const).map((id) => {
        const m = METRICS[id]
        const Icon = ICONS[id]
        const value = total(latest, m.series)
        const before = total(previous, m.series)
        const delta = value != null && before != null ? value - before : null
        const alert = state.alerts.find((a) => a.endedAt === null && RULES[a.key].metric === id)
        const tone = stale || value == null ? 'neutral' : alert ? alert.severity : id === 'cpu' || id === 'memory' ? 'normal' : 'neutral'
        const status = value == null ? 'No data' : stale ? 'Last reading' : alert ? alert.severity : tone === 'normal' ? 'Normal' : 'Measuring'
        return (
          <button key={id} onClick={() => onSelect(id)} className="text-left">
            <Card className={cn('p-4 h-full transition-colors duration-300 hover:border-electric/50', selected === id && 'border-electric/60', alert?.severity === 'critical' && 'border-red-500/70', alert?.severity === 'warning' && 'border-amber-500/70', stale && 'opacity-60')}>
              <div className="flex items-center justify-between">
                <span className="flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-muted-foreground"><Icon className="w-4 h-4" />{m.label}</span>
                <Pill tone={tone}>{status}</Pill>
              </div>
              <p className="mt-2 text-4xl font-bold tabular-nums">
                {fmt(value, m.unit)}<span className="ml-1 text-base font-medium text-muted-foreground">{m.unit}</span>
              </p>
              <p className="text-xs text-muted-foreground tabular-nums h-4">
                {m.series.length > 1
                  ? m.series.map((s) => `${s.label.replace('Disk ', '')} ${fmt(latest?.[s.key], m.unit)}`).join(' · ')
                  : delta != null && `${delta >= 0 ? '▲' : '▼'} ${Math.abs(delta).toFixed(1)} pts vs previous`}
                {id === 'memory' && latest && ` · ${latest.memory_used_gb.toFixed(1)} / ${latest.memory_total_gb.toFixed(1)} GB`}
              </p>
              <Spark history={state.history} series={m.series} percent={m.percent} height={48} />
            </Card>
          </button>
        )
      })}
    </div>
  )
}

export function ResourceTrends({ history, selected, onSelect }: { history: Sample[]; selected: string; onSelect: (id: MetricId) => void }) {
  const latest = last(history)
  return (
    <section>
      <h2 className="text-xs font-semibold uppercase tracking-wider text-muted-foreground mb-3">System resource overview <span className="text-xs font-normal text-muted-foreground">last 60 samples · click to enlarge</span></h2>
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3 2xl:grid-cols-5">
        {(Object.keys(METRICS) as MetricId[]).map((id) => {
          const m = METRICS[id]
          const missing = id === 'temperature' && latest?.temperature_c == null
          return (
            <button key={id} disabled={missing} onClick={() => onSelect(id)} className="text-left">
              <Card className={cn('p-3', selected === id && 'border-electric/60')}>
                <div className="flex justify-between text-xs">
                  <span className="text-muted-foreground">{m.label}</span>
                  <span className="font-mono tabular-nums">{m.series.map((s) => fmt(latest?.[s.key], m.unit)).join(' / ')} {m.unit}</span>
                </div>
                {missing ? (
                  <div className="h-[90px] grid place-items-center text-xs text-muted-foreground text-center">
                    {latest ? 'Not available on this system' : 'Waiting for data'}
                  </div>
                ) : (
                  <Spark history={history} series={m.series} percent={m.percent} height={90} />
                )}
              </Card>
            </button>
          )
        })}
      </div>
    </section>
  )
}

export function AlertPanel({ alerts, monitoring, onInspect }: { alerts: Alert[]; monitoring: boolean; onInspect: (a: Alert) => void }) {
  const active = alerts.filter((a) => a.endedAt === null).length
  return (
    <Card className="p-4 flex flex-col max-h-[540px]">
      <div className="flex items-center justify-between mb-3">
        <h2 className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">Live alerts</h2>
        <Pill tone={active ? 'warning' : monitoring ? 'normal' : 'neutral'}>{active ? `${active} active` : monitoring ? 'No active alerts' : 'Not monitoring'}</Pill>
      </div>
      {alerts.length === 0 ? (
        <div className="flex-1 grid place-items-center text-center py-10 text-sm text-muted-foreground">
          <div>
            <ShieldCheck className={cn('w-10 h-10 mx-auto mb-3', monitoring && 'text-emerald-500')} />
            <p>No alerts this session.</p>
            <p className="text-xs mt-1">
              {(Object.keys(RULES) as RuleKey[]).map((k) => `${RULES[k].metric.toUpperCase()} ≥ ${RULES[k].warning}${RULES[k].unit}`).join(' · ')}
            </p>
          </div>
        </div>
      ) : (
        <ul className="space-y-2 overflow-y-auto">
          {alerts.map((a) => (
            <li key={a.id} className={cn('rounded-sm border p-3 border-l-4', a.severity === 'critical' ? 'border-l-red-500' : 'border-l-amber-500', a.endedAt !== null && 'opacity-60')}>
              <div className="flex items-center justify-between gap-2">
                <Pill tone={a.severity}>{a.severity}</Pill>
                <span className="font-mono text-xs text-muted-foreground">{clock(a.t)}{a.endedAt !== null && ' · ended'}</span>
              </div>
              <p className="mt-2 text-sm font-medium">{RULES[a.key].label}: {a.value.toFixed(1)}{RULES[a.key].unit}</p>
              <div className="flex items-end justify-between gap-2">
                <p className="text-xs text-muted-foreground">Threshold rule: limit {a.limit}{RULES[a.key].unit}</p>
                <Button size="sm" variant="outline" className="h-7" onClick={() => onInspect(a)}>Inspect</Button>
              </div>
            </li>
          ))}
        </ul>
      )}
    </Card>
  )
}

export function ActivityTimeline({ state }: { state: LiveState }) {
  const dot = { info: 'bg-electric', ok: 'bg-emerald-500', warning: 'bg-amber-500', critical: 'bg-red-500' }
  return (
    <Card className="p-4">
      <div className="flex justify-between mb-3">
        <h2 className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">Monitoring activity</h2>
        <span className="text-xs text-muted-foreground tabular-nums">{state.history.length} samples held</span>
      </div>
      <ol className="space-y-2.5 max-h-64 overflow-y-auto">
        {state.events.map((e) => (
          <li key={e.id} className="flex gap-3 text-sm">
            <span className={cn('mt-1.5 h-2 w-2 shrink-0 rounded-sm', dot[e.kind])} />
            <span className="font-mono text-xs text-muted-foreground mt-0.5">{clock(e.t)}</span>
            <span>{e.text}</span>
          </li>
        ))}
      </ol>
    </Card>
  )
}

export function ProcessTable({ processes }: { processes: ProcessUsage[] }) {
  return (
    <Card className="p-4">
      <h2 className="text-xs font-semibold uppercase tracking-wider text-muted-foreground mb-3">Top processes</h2>
      {processes.length === 0 ? (
        <p className="text-sm text-muted-foreground">No process data yet.</p>
      ) : (
        <table className="w-full text-sm table-fixed">
          <thead className="text-xs text-muted-foreground">
            <tr><th className="text-left font-medium pb-2 w-1/2">Process</th><th className="text-right font-medium pb-2">CPU</th><th className="text-right font-medium pb-2">Memory</th></tr>
          </thead>
          <tbody>
            {processes.map((p) => (
              <tr key={p.pid} className="border-t border-border">
                <td className="py-1.5 truncate">{p.name}</td>
                <td className="py-1.5 text-right font-mono">{p.cpu_percent.toFixed(1)}%</td>
                <td className="py-1.5 text-right font-mono">{p.memory_percent.toFixed(1)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </Card>
  )
}
