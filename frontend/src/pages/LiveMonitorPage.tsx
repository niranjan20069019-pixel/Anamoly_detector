import { useCallback, useEffect, useState } from 'react'
import { last } from '@/features/live/config'
import { useLive, live } from '@/features/live/store'
import { ActivityTimeline, AlertPanel, MonitorHeader, ProcessTable, ResourceTrends, SummaryCards } from '@/features/live/panels'
import { TelemetryChart, type ChartView } from '@/features/live/TelemetryChart'
import { EventDrawer } from '@/features/live/EventDrawer'

export function LiveMonitorPage() {
  const state = useLive()
  const [view, setView] = useState<ChartView>('cpu')
  const [selectedId, setSelectedId] = useState<number | null>(null)

  useEffect(() => live.attach(), [])

  const selected = state.alerts.find((a) => a.id === selectedId)
  const latest = last(state.history)
  const close = useCallback(() => setSelectedId(null), [])

  return (
    <div className="mx-auto max-w-[1800px] space-y-5">
      <MonitorHeader state={state} />
      {state.status === 'reconnecting' && (
        <div role="alert" className="rounded-lg border border-amber-500/40 bg-amber-500/10 px-4 py-3 text-sm text-amber-300">
          Cannot read telemetry ({state.error}). Retrying automatically; values shown are the last ones received.
        </div>
      )}
      <SummaryCards state={state} selected={view} onSelect={setView} />
      <div className="grid gap-5 lg:grid-cols-[minmax(0,1fr)_340px]">
        <TelemetryChart
          history={state.history} alerts={state.alerts} view={view} onView={setView}
          onInspect={(a) => setSelectedId(a.id)} hasTemperature={latest?.temperature_c != null}
        />
        <AlertPanel alerts={state.alerts} monitoring={state.status === 'live'} onInspect={(a) => setSelectedId(a.id)} />
      </div>
      <ResourceTrends history={state.history} selected={view} onSelect={setView} />
      <div className="grid gap-5 lg:grid-cols-2">
        <ActivityTimeline state={state} />
        <ProcessTable processes={latest?.processes ?? []} />
      </div>
      {selected && <EventDrawer alert={selected} history={state.history} onClose={close} />}
    </div>
  )
}
