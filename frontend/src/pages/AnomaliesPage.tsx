import { useCallback, useEffect, useMemo, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { api } from '@/services/api'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { ShieldAlert, RefreshCw, Search } from 'lucide-react'
import { toast } from '@/hooks/use-toast'
import type { AnomalyEvent } from '@/types'
import { TSADStatusBadge } from '@/components/dashboard/TSADAlertCard'

const SEVERITY_ORDER: Record<string, number> = { critical: 0, warning: 1, low: 2 }

export function AnomaliesPage() {
  const [searchParams] = useSearchParams()
  const urlRunId = searchParams.get('run_id') ?? ''
  const [runId, setRunId] = useState(urlRunId)
  const [anomalies, setAnomalies] = useState<AnomalyEvent[]>([])
  const [total, setTotal] = useState(0)
  const [loading, setLoading] = useState(false)
  const [sortBy, setSortBy] = useState<'anomaly_score' | 'timestamp' | 'severity'>('anomaly_score')
  const [sortDir, setSortDir] = useState<'asc' | 'desc'>('desc')
  const [severityFilter, setSeverityFilter] = useState<'all' | 'critical' | 'warning' | 'low'>('all')

  const loadAnomalies = useCallback(async (id: number) => {
    setLoading(true)
    try {
      const data = await api.listAnomalies(id)
      setAnomalies(data.items)
      setTotal(data.total)
    } catch (err: any) {
      toast({ description: err.message || 'Failed to load anomalies', variant: 'destructive' })
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    if (runId) {
      loadAnomalies(Number(runId))
    }
  }, [runId, loadAnomalies])

  const filtered = useMemo(() => {
    let list = [...anomalies]
    if (severityFilter !== 'all') {
      list = list.filter((a) => a.severity === severityFilter)
    }
    list.sort((a, b) => {
      let cmp = 0
      if (sortBy === 'anomaly_score') cmp = a.anomaly_score - b.anomaly_score
      else if (sortBy === 'timestamp') cmp = new Date(a.timestamp).getTime() - new Date(b.timestamp).getTime()
      else cmp = SEVERITY_ORDER[a.severity] - SEVERITY_ORDER[b.severity]
      return sortDir === 'desc' ? -cmp : cmp
    })
    return list
  }, [anomalies, severityFilter, sortBy, sortDir])

  const toggleSeverity = (val: 'all' | 'critical' | 'warning' | 'low') => () => setSeverityFilter(val)

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        <div>
          <h1 className="text-xl md:text-2xl font-bold tracking-tight">Anomalies</h1>
          <p className="text-xs text-muted-foreground">
            View and filter detected anomaly events from analysis runs.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Button variant="outline" size="sm" onClick={() => loadAnomalies(Number(runId))} disabled={!runId || loading}>
            <RefreshCw className="w-3 h-3" /> Refresh
          </Button>
        </div>
      </div>

      <Card className="rounded-xl border">
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <Search className="w-4 h-4" />
            Load Anomalies
          </CardTitle>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
            <div className="flex flex-col gap-2">
              <label className="text-xs font-medium text-muted-foreground uppercase tracking-wider">
                Run ID
              </label>
              <input
                type="number"
                placeholder="Run ID"
                value={runId}
                onChange={(e) => setRunId(e.target.value)}
                className="h-10 px-3 rounded-sm border border-input bg-background text-sm outline-none focus:ring-2 focus:ring-ring focus:ring-offset-2"
              />
            </div>
            <div className="flex flex-col gap-2">
              <label className="text-xs font-medium text-muted-foreground uppercase tracking-wider">
                Severity
              </label>
              <select
                value={severityFilter}
                onChange={(e) => setSeverityFilter(e.target.value as any)}
                className="h-10 px-3 rounded-sm border border-input bg-background text-sm outline-none focus:ring-2 focus:ring-ring focus:ring-offset-2"
              >
                <option value="all">All</option>
                <option value="critical">Critical</option>
                <option value="warning">Warning</option>
                <option value="low">Low</option>
              </select>
            </div>
            <div className="flex items-end col-span-1 md:col-span-2">
              <Button
                onClick={() => {
                  if (runId) loadAnomalies(Number(runId))
                  else toast({ description: 'Enter a Run ID', variant: 'destructive' })
                }}
                disabled={loading}
                className="w-full md:w-auto bg-electric text-white rounded-sm font-semibold hover:bg-electric/90 disabled:opacity-50 px-6 py-3"
              >
                {loading ? (
                  <div className="w-4 h-4 border-2 border-white/50 border-t-transparent rounded-full animate-spin" />
                ) : (
                  <>
                    <ShieldAlert className="w-4 h-4 mr-2" />
                    Load
                  </>
                )}
              </Button>
            </div>
          </div>
        </CardContent>
      </Card>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <Card className="lg:col-span-2 rounded-xl border">
          <CardHeader className="flex flex-row items-center justify-between pb-3">
            <CardTitle className="text-xs">Anomaly Events ({total} total)</CardTitle>
            <div className="flex items-center gap-1">
              <Button variant="outline" size="sm" onClick={toggleSeverity('all')} className={severityFilter === 'all' ? 'bg-electric text-primary-foreground' : ''}>All</Button>
              <Button variant="outline" size="sm" onClick={toggleSeverity('critical')} className={severityFilter === 'critical' ? 'bg-red-500 text-white' : ''}>Critical</Button>
              <Button variant="outline" size="sm" onClick={toggleSeverity('warning')} className={severityFilter === 'warning' ? 'bg-amber-500 text-white' : ''}>Warning</Button>
              <Button variant="outline" size="sm" onClick={toggleSeverity('low')} className={severityFilter === 'low' ? 'bg-emerald-500 text-white' : ''}>Low</Button>
            </div>
          </CardHeader>
          <CardContent className="p-0 pt-3">
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse">
                <thead>
                  <tr className="border-b border-border">
                    <th className="pb-3 text-left text-xs font-medium text-muted-foreground cursor-pointer select-none" onClick={() => {
                      setSortBy('timestamp')
                      setSortDir(sortBy === 'timestamp' && sortDir === 'desc' ? 'asc' : 'desc')
                    }}>
                      Timestamp
                    </th>
                    <th className="pb-3 text-left text-xs font-medium text-muted-foreground cursor-pointer select-none" onClick={() => {
                      setSortBy('anomaly_score')
                      setSortDir(sortBy === 'anomaly_score' && sortDir === 'desc' ? 'asc' : 'desc')
                    }}>
                      Score
                    </th>
                    <th className="pb-3 text-left text-xs font-medium text-muted-foreground cursor-pointer select-none" onClick={() => {
                      setSortBy('severity')
                      setSortDir(sortBy === 'severity' && sortDir === 'desc' ? 'asc' : 'desc')
                    }}>
                      Severity
                    </th>
                    <th className="pb-3 text-left text-xs font-medium text-muted-foreground">Sensor</th>
                    <th className="pb-3 text-left text-xs font-medium text-muted-foreground">Model</th>
                    <th className="pb-3 text-left text-xs font-medium text-muted-foreground">Threshold</th>
                  </tr>
                </thead>
                <tbody>
                  {filtered.length === 0 ? (
                    <tr>
                      <td colSpan={6} className="py-12 text-center text-muted-foreground">
                        <ShieldAlert className="w-8 h-8 mx-auto mb-3 opacity-40" />
                        <p>No anomalies found.</p>
                        <p className="text-[10px]">Try loading a different run ID.</p>
                      </td>
                    </tr>
                  ) : (
                    filtered.map((a) => (
                      <tr key={a.id} className="border-b border-border/50 hover:bg-secondary transition-colors">
                        <td className="py-3 text-sm text-foreground font-mono">
                          {new Date(a.timestamp).toLocaleString()}
                        </td>
                        <td className="py-3 text-sm font-mono text-foreground">
                          {a.anomaly_score.toFixed(4)}
                        </td>
                        <td className="py-3 text-sm">
                          <TSADStatusBadge status={a.severity} />
                        </td>
                        <td className="py-3 text-sm font-mono text-muted-foreground">
                          {a.sensor || '—'}
                        </td>
                        <td className="py-3 text-sm text-muted-foreground truncate max-w-[120px]">
                          {a.model_name || '—'}
                        </td>
                        <td className="py-3 text-sm font-mono text-muted-foreground">
                          {a.threshold.toFixed(4)}
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </CardContent>
        </Card>

        <Card className="rounded-xl border">
          <CardHeader>
            <CardTitle className="text-xs">Summary</CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="grid grid-cols-2 gap-3">
              <div className="rounded-sm border border-border p-3 bg-card">
                <p className="text-[10px] font-medium text-muted-foreground uppercase tracking-wider">Total</p>
                <p className="text-sm font-bold text-foreground">{total}</p>
              </div>
              <div className="rounded-sm border border-red-500/30 bg-red-500/10 p-3">
                <p className="text-[10px] font-medium text-destructive uppercase tracking-wider">Critical</p>
                <p className="text-sm font-bold text-destructive">{anomalies.filter((a) => a.severity === 'critical').length}</p>
              </div>
              <div className="rounded-sm border border-warning/30 bg-warning/10 p-3">
                <p className="text-[10px] font-medium text-warning uppercase tracking-wider">Warning</p>
                <p className="text-sm font-bold text-warning">{anomalies.filter((a) => a.severity === 'warning').length}</p>
              </div>
              <div className="rounded-sm border border-success/30 bg-success/10 p-3">
                <p className="text-[10px] font-medium text-success uppercase tracking-wider">Low</p>
                <p className="text-sm font-bold text-success">{anomalies.filter((a) => a.severity === 'low').length}</p>
              </div>
            </div>
            <div className="pt-3 border-t border-border">
              <p className="text-xs font-medium text-muted-foreground uppercase tracking-wider mb-2">Run ID</p>
              <p className="text-sm font-mono text-foreground truncate">{runId || '—'}</p>
            </div>
            {total > 0 && (
              <div className="pt-3 border-t border-border">
                <p className="text-xs font-medium text-muted-foreground uppercase tracking-wider mb-2">Avg Score</p>
                <p className="text-sm font-mono font-bold text-foreground">
                  {(anomalies.reduce((s, a) => s + a.anomaly_score, 0) / anomalies.length).toFixed(4)}
                </p>
              </div>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  )
}
