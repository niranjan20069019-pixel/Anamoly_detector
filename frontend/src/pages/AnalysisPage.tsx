import { useEffect, useRef, useState } from 'react'
import { useParams, useNavigate } from 'react-router-dom'
import { api } from '@/services/api'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { Separator } from '@/components/ui/separator'
import { Activity, Play, ShieldAlert, Cpu, Clock, RefreshCw } from 'lucide-react'
import { usePolling } from '@/hooks/use-polling'
import { toast } from '@/hooks/use-toast'
import type { AnalysisRunDetail, DatasetListItem } from '@/types'

const STATUS_COLORS: Record<string, string> = {
  pending: 'bg-amber-50 text-amber-700 border-amber-100',
  running: 'bg-blue-50 text-blue-700 border-blue-100',
  completed: 'bg-emerald-50 text-emerald-700 border-emerald-100',
  failed: 'bg-rose-50 text-rose-700 border-rose-100',
}

export function AnalysisPage() {
  const { runId } = useParams<{ runId?: string }>()
  const navigate = useNavigate()
  const [datasets, setDatasets] = useState<DatasetListItem[]>([])
  const [selectedDatasetId, setSelectedDatasetId] = useState<number | null>(null)
  const [algorithm, setAlgorithm] = useState('lstm_autoencoder')
  const [run, setRun] = useState<AnalysisRunDetail | null>(null)
  const [loading, setLoading] = useState(true)
  const [starting, setStarting] = useState(false)
  const pollIntervalRef = useRef<number | null>(null)

  const stopPolling = () => {
    if (pollIntervalRef.current !== null) {
      window.clearInterval(pollIntervalRef.current)
      pollIntervalRef.current = null
    }
  }

  const startPolling = () => {
    stopPolling()
    if (runId) {
      pollIntervalRef.current = window.setInterval(() => loadRun(Number(runId)), 3000)
    }
  }

  const { data: runsData, refetch: refetchRuns } = usePolling<any[]>(
    async () => {
      const { items } = await api.listAnalysisRuns()
      return items
    },
    { interval: 5000, enabled: true }
  )

  useEffect(() => {
    loadDatasets()
    if (runId) {
      loadRun(Number(runId))
    }
  }, [runId])

  useEffect(() => {
    if (run && (run.status === 'pending' || run.status === 'running')) {
      startPolling()
    } else {
      stopPolling()
    }
    return stopPolling
  }, [run, runId])

  useEffect(() => {
    return () => stopPolling()
  }, [])

  async function loadDatasets() {
    try {
      const { items } = await api.listDatasets()
      setDatasets(items)
      if (items.length > 0 && !selectedDatasetId) {
        setSelectedDatasetId(items[0].id)
      }
    } catch (err) {
      console.error(err)
    }
  }

  async function loadRun(id: number) {
    try {
      const data = await api.getAnalysisRun(id)
      setRun(data)
    } catch (err: any) {
      console.error(err)
    } finally {
      setLoading(false)
    }
  }

  async function startNewAnalysis() {
    if (!selectedDatasetId) {
      toast({ description: 'Please select a dataset first.', variant: 'destructive' })
      return
    }
    setStarting(true)
    try {
      const data = await api.startAnalysis(selectedDatasetId, undefined, algorithm)
      setRun(data as unknown as AnalysisRunDetail)
      navigate(`/analysis/${data.id}`)
      toast({ description: 'Analysis started. Running in background…' })
    } catch (err: any) {
      toast({ description: err.message || 'Failed to start analysis', variant: 'destructive' })
    } finally {
      setStarting(false)
    }
  }

  const getStatusBadge = (status: string) => (
    <Badge variant={(status === 'completed' ? 'success' : status === 'failed' ? 'danger' : 'warning') as any} className="text-xs">
      {status}
    </Badge>
  )

  if (loading && !run) {
    return (
      <div className="flex items-center justify-center min-h-[400px]">
        <div className="flex flex-col items-center gap-3">
          <div className="w-10 h-10 rounded-full border-4 border-indigo-200 border-t-indigo-600 animate-spin" />
          <p className="text-sm text-muted-foreground">Loading analysis…</p>
        </div>
      </div>
    )
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">Analysis Runs</h1>
          <p className="text-muted-foreground">
            Train models and detect anomalies in your time-series data.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Button variant="outline" size="sm" onClick={() => refetchRuns()}>
            <RefreshCw className="w-3 h-3" /> Refresh
          </Button>
        </div>
      </div>

      <Card>
        <CardHeader>
          <CardTitle className="text-sm">Start New Analysis</CardTitle>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
            <div className="flex flex-col gap-2">
              <label className="text-xs font-medium text-muted-foreground uppercase tracking-wider">
                Dataset
              </label>
              <select
                value={selectedDatasetId ?? ''}
                onChange={(e) => setSelectedDatasetId(Number(e.target.value))}
                className="h-10 px-3 rounded-md border border-input bg-background text-sm outline-none focus:ring-2 focus:ring-ring focus:ring-offset-2 disabled:opacity-50 disabled:cursor-not-allowed"
                disabled={datasets.length === 0}
              >
                <option value="">Select a dataset</option>
                {datasets.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.filename} ({d.row_count} rows)
                  </option>
                ))}
              </select>
              {datasets.length === 0 && (
                <p className="text-[10px] text-muted-foreground">
                  No datasets. Upload one first.
                </p>
              )}
            </div>
            <div className="flex flex-col gap-2">
              <label className="text-xs font-medium text-muted-foreground uppercase tracking-wider">
                Algorithm
              </label>
              <select
                value={algorithm}
                onChange={(e) => setAlgorithm(e.target.value)}
                className="h-10 px-3 rounded-md border border-input bg-background text-sm outline-none focus:ring-2 focus:ring-ring focus:ring-offset-2 disabled:opacity-50 disabled:cursor-not-allowed"
              >
                <option value="lstm_autoencoder">LSTM Autoencoder</option>
                <option value="isolation_forest">Isolation Forest</option>
                <option value="robust_zscore">Robust Z-Score</option>
                <option value="ensemble">Ensemble</option>
              </select>
            </div>
            <div className="flex items-end col-span-1 md:col-span-2">
              <Button
                onClick={startNewAnalysis}
                disabled={starting || !selectedDatasetId || datasets.length === 0}
                className="w-full md:w-auto bg-indigo-600 text-white rounded-lg font-semibold hover:bg-indigo-700 disabled:opacity-50 disabled:cursor-not-allowed transition-colors px-6 py-3"
              >
                {starting ? (
                  <>
                    <div className="w-4 h-4 border-2 border-white/50 border-t-transparent rounded-full animate-spin mr-2" />
                    Starting…
                  </>
                ) : (
                  <>
                    <Play className="w-4 h-4 mr-2" />
                    Start Analysis
                  </>
                )}
              </Button>
            </div>
          </div>
        </CardContent>
      </Card>

      {run ? (
        <div className="grid grid-cols-1 md:grid-cols-4 gap-6">
          <MetricCard
            title="Run ID"
            value={run.id}
            icon={<Activity className="w-4 h-4" />}
            color="bg-blue-50 text-blue-600 border-blue-100"
          />
          <MetricCard
            title="Status"
            value={run.status}
            icon={
              run.status === 'completed' ? (
                <ShieldAlert className="w-4 h-4" />
              ) : (
                <Clock className="w-4 h-4" />
              )
            }
            color={STATUS_COLORS[run.status] || 'bg-gray-50 text-gray-600 border-gray-100'}
          />
          <MetricCard
            title="Anomalies"
            value={run.anomaly_count}
            icon={<ShieldAlert className="w-4 h-4" />}
            color="bg-rose-50 text-rose-600 border-rose-100"
          />
          <MetricCard
            title="Duration"
            value={run.duration_seconds ? run.duration_seconds.toFixed(2) + 's' : '—'}
            icon={<Clock className="w-4 h-4" />}
            color="bg-indigo-50 text-indigo-600 border-indigo-100"
          />
        </div>
      ) : (
        <div className="bg-card border border-border rounded-xl p-12 text-center">
          <Activity className="w-10 h-10 text-muted-foreground mx-auto mb-4 opacity-50" />
          <h3 className="font-semibold text-foreground mb-2">No analysis run selected</h3>
          <p className="text-sm text-muted-foreground">
            Select a dataset above and start a new analysis run.
          </p>
        </div>
      )}

      <Separator />

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <Card className="lg:col-span-2">
          <CardHeader className="flex flex-row items-center justify-between pb-3">
            <CardTitle className="text-sm">All Runs</CardTitle>
          </CardHeader>
          <CardContent className="p-0 pt-3">
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse">
                <thead>
                  <tr className="border-b border-border">
                    <th className="pb-3 text-left text-xs font-medium text-muted-foreground">ID</th>
                    <th className="pb-3 text-left text-xs font-medium text-muted-foreground">Dataset</th>
                    <th className="pb-3 text-left text-xs font-medium text-muted-foreground">Algorithm</th>
                    <th className="pb-3 text-left text-xs font-medium text-muted-foreground">Status</th>
                    <th className="pb-3 text-left text-xs font-medium text-muted-foreground">Anomalies</th>
                    <th className="pb-3 text-left text-xs font-medium text-muted-foreground">Started</th>
                  </tr>
                </thead>
                <tbody>
                  {runsData?.map((r) => (
                    <tr
                      key={r.id}
                      className="border-b border-border/50 hover:bg-accent transition-colors cursor-pointer group"
                      onClick={() => navigate(`/analysis/${r.id}`)}
                    >
                      <td className="py-3 text-sm font-mono text-muted-foreground">{r.id}</td>
                      <td className="py-3 text-sm text-foreground truncate max-w-[150px]">{r.dataset_filename}</td>
                      <td className="py-3 text-sm text-muted-foreground capitalize">{r.model_name ?? '—'}</td>
                      <td className="py-3 text-sm">{getStatusBadge(r.status)}</td>
                      <td className="py-3 text-sm font-mono text-foreground">{r.anomaly_count}</td>
                      <td className="py-3 text-sm text-muted-foreground">
                        {r.started_at ? new Date(r.started_at).toLocaleTimeString() : '—'}
                      </td>
                    </tr>
                  ))}
                  {!runsData?.length && (
                    <tr>
                      <td colSpan={6} className="py-8 text-center text-muted-foreground">
                        No analysis runs yet.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="text-sm">Run Details</CardTitle>
          </CardHeader>
          <CardContent className="space-y-5">
            {run ? (
              <>
                <div className="space-y-3">
                  <div className="flex items-center justify-between text-sm">
                    <span className="text-muted-foreground">Algorithm</span>
                    <span className="font-medium text-foreground capitalize">
                      {(run.metrics as any)?.algorithm ?? 'lstm_autoencoder'}
                    </span>
                  </div>
                  <div className="flex items-center justify-between text-sm">
                    <span className="text-muted-foreground">Threshold</span>
                    <span className="font-mono text-sm text-foreground">
                      {typeof run.metrics?.threshold === 'number' ? run.metrics.threshold.toFixed(4) : '—'}
                    </span>
                  </div>
                  <div className="flex items-center justify-between text-sm">
                    <span className="text-muted-foreground">Window Size</span>
                    <span className="font-mono text-sm text-foreground">
                      {(run.metrics as any)?.window_size ?? '—'}
                    </span>
                  </div>
                  <div className="flex items-center justify-between text-sm">
                    <span className="text-muted-foreground">Total Rows</span>
                    <span className="font-mono text-sm text-foreground">{run.total_rows}</span>
                  </div>
                </div>

                {run.metrics && (
                  <div className="pt-3 border-t border-border">
                    <p className="text-xs font-medium text-muted-foreground uppercase tracking-wider mb-3">
                      Evaluation Metrics
                    </p>
                    <div className="grid grid-cols-2 gap-3">
                      <MiniMetric label="Precision" value={(run.metrics as any)?.evaluation?.precision ?? 'N/A'} />
                      <MiniMetric label="Recall" value={(run.metrics as any)?.evaluation?.recall ?? 'N/A'} />
                      <MiniMetric label="F1 Score" value={(run.metrics as any)?.evaluation?.f1_score ?? 'N/A'} />
                      <MiniMetric label="False Alarms/Day" value={(run.metrics as any)?.evaluation?.false_alarms_per_day ?? 'N/A'} />
                    </div>
                  </div>
                )}

                <div className="flex items-center justify-between pt-3 border-t border-border">
                  <Button
                    variant="outline"
                    size="sm"
                    onClick={() => navigate(`/anomalies?run_id=${run.id}`)}
                    className="w-full"
                  >
                    <ShieldAlert className="w-3 h-3 mr-1.5" />
                    View Anomalies
                  </Button>
                  <Button
                    variant="outline"
                    size="sm"
                    onClick={() => navigate('/models')}
                    className="w-full"
                  >
                    <Cpu className="w-3 h-3 mr-1.5" />
                    Browse Models
                  </Button>
                </div>
              </>
            ) : null}
          </CardContent>
        </Card>
      </div>
    </div>
  )
}

function MetricCard({ title, value, icon, color }: { title: string; value: string | number; icon: React.ReactNode; color: string }) {
  return (
    <Card>
      <CardContent className="p-4">
        <div className="flex items-center justify-between">
          <div>
            <p className="text-xs font-medium text-muted-foreground uppercase tracking-wider">{title}</p>
            <p className="text-2xl font-bold text-foreground">{value}</p>
          </div>
          <div className={`w-9 h-9 rounded-lg flex items-center justify-center ${color}`}>
            {icon}
          </div>
        </div>
      </CardContent>
    </Card>
  )
}

function MiniMetric({ label, value }: { label: string; value: number | string }) {
  return (
    <div className="bg-muted/50 rounded-lg p-3">
      <p className="text-[10px] text-muted-foreground uppercase tracking-wider">{label}</p>
      <p className="text-sm font-mono font-bold text-foreground">
        {typeof value === 'number' ? value.toFixed(3) : value}
      </p>
    </div>
  )
}
