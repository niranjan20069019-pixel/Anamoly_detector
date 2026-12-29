import { useEffect } from 'react'
import { Area, AreaChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { ArrowLeft } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { last, clock, HOLD_SAMPLES, METRICS, RULES, withGaps } from './config'
import type { Alert, Sample } from './types'

export function EventDrawer({ alert, history, onClose }: { alert: Alert; history: Sample[]; onClose: () => void }) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  const rule = RULES[alert.key]
  const nearby = history.filter((s) => s.t >= alert.t - 60_000 && s.t <= alert.t + 60_000)
  const trend = nearby.some((s) => s.t === alert.t) ? nearby : alert.context
  const reading = last(history)?.[alert.key]
  const rows: Array<[string, string]> = [
    ['Affected sensor', rule.label],
    ['Severity', alert.severity.toUpperCase()],
    ['Triggered', new Date(alert.t).toLocaleString()],
    ['Ended', alert.endedAt ? clock(alert.endedAt) : 'Still active'],
    ['Value at trigger', `${alert.value.toFixed(1)} ${rule.unit}`],
    ['Peak', `${alert.peak.toFixed(1)} ${rule.unit}`],
    ['Latest reading', reading != null ? `${reading.toFixed(1)} ${rule.unit}` : 'Not available'],
    ['Limit', `${alert.limit} ${rule.unit}`],
    ['Detection source', 'Threshold rule'],
    ['ML anomaly score / model', 'Not available for live telemetry'],
  ]

  return (
    <div className="fixed inset-0 z-50" role="dialog" aria-modal="true" aria-label="Event details">
      <div className="absolute inset-0 bg-black/60" onClick={onClose} />
      <aside className="absolute right-0 top-0 h-full w-full max-w-md overflow-y-auto border-l border-border bg-card p-5 animate-in slide-in-from-right">
        <Button variant="ghost" size="sm" onClick={onClose} autoFocus><ArrowLeft className="w-4 h-4 mr-1.5" />Back to monitor</Button>
        <h2 className="mt-3 text-lg font-bold">{rule.label} {alert.severity}</h2>
        <p className="text-sm text-muted-foreground mt-1">
          Raised after {HOLD_SAMPLES} consecutive samples over the alert limit, at or above the {alert.severity} limit of {alert.limit} {rule.unit}.
        </p>
        <div className="h-44 mt-4">
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart data={withGaps(trend)} margin={{ left: -20, right: 8, top: 8 }}>
              <XAxis dataKey="t" type="number" domain={['dataMin', 'dataMax']} tickFormatter={clock} fontSize={10} stroke="#64748b" />
              <YAxis domain={[0, 100]} fontSize={10} stroke="#64748b" />
              <Tooltip labelFormatter={(t) => clock(Number(t))} contentStyle={{ background: 'hsl(var(--popover))', border: '1px solid hsl(var(--border))', borderRadius: 6, fontSize: 12 }} />
              <ReferenceLine y={alert.limit} stroke="#f59e0b" strokeDasharray="4 4" />
              <Area dataKey={alert.key} name={rule.label} stroke={METRICS[rule.metric].series[0].color} fill={METRICS[rule.metric].series[0].color} fillOpacity={0.15} isAnimationActive={false} />
            </AreaChart>
          </ResponsiveContainer>
        </div>
        <dl className="mt-4 divide-y divide-border text-sm">
          {rows.map(([k, v]) => (
            <div key={k} className="flex justify-between gap-4 py-2"><dt className="text-muted-foreground">{k}</dt><dd className="text-right font-medium">{v}</dd></div>
          ))}
        </dl>
      </aside>
    </div>
  )
}
