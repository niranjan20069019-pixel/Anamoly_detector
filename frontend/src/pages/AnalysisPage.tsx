import { useEffect, useRef, useState } from 'react'
import { useParams, useNavigate } from 'react-router-dom'
import { api } from '@/services/api'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { Separator } from '@/components/ui/separator'
import {
  Activity, Play, ShieldAlert, Clock, RefreshCw, Download,
  CheckCircle2, XCircle, Brain, BarChart3, Zap, ChevronDown, ChevronUp,
} from 'lucide-react'
import { usePolling } from '@/hooks/use-polling'
import { toast } from '@/hooks/use-toast'
import type { AnalysisRunDetail, DatasetListItem, ModelResult, ModelSelectionResult, DatasetProfile } from '@/types'
import { SUPPORTED_ALGORITHMS } from '@/types'

const STATUS_COLORS: Record<string, string> = {
  pending: 'bg-amber-50 text-amber-700 border-amber-100',
  running: 'bg-blue-50 text-blue-700 border-blue-100',
  completed: 'bg-emerald-50 text-emerald-700 border-emerald-100',
  failed: 'bg-rose-50 text-rose-700 border-rose-100',
}

// Ordered list of stages and their human-readable labels
const STAGE_LABELS: Record<string, string> = {
  queued: 'Queued',
  validating: 'Validating dataset',
  profiling: 'Analysing dataset characteristics',
  selecting_model: 'Selecting optimal model',
  preprocessing: 'Preprocessing data',
  running_model: 'Running anomaly detection',
  generating_results: 'Generating results',
  complete: 'Complete',
}

const STAGE_ORDER = [
  'queued', 'validating', 'profiling', 'selecting_model',
  'preprocessing', 'running_model', 'generating_results', 'complete',
]

function StageProgress({ stage, status }: { stage: string | null; status: string }) {
  const currentIdx = stage ? STAGE_ORDER.indexOf(stage) : -1
  const isFailed = status === 'failed'

  return (
    <div className="space-y-2">
      <p className="text-xs font-medium text-muted-foreground uppercase tracking-wider mb-3">
        Processing Stages
      </p>
      <div className="flex flex-col gap-1.5">
        {STAGE_ORDER.filter(s => s !== 'queued').map((s, idx) => {
          const realIdx = idx + 1 // skip 'queued' at index 0
          const done = currentIdx > realIdx || (s === 'complete' && status === 'completed')
          const active = currentIdx === realIdx && status === 'running'
          const failed = isFailed && currentIdx === realIdx
          return (
            <div key={s} className={`flex items-center gap-2.5 px-3 py-2 rounded-lg text-xs transition-all
              ${done ? 'bg-emerald-50 text-emerald-700' : ''}
              ${active ? 'bg-blue-50 text-blue-700 font-medium' : ''}
              ${failed ? 'bg-rose-50 text-rose-700' : ''}
              ${!done && !active && !failed ? 'text-muted-foreground' : ''}
            `}>
              {done && <CheckCircle2 className="w-3.5 h-3.5 shrink-0 text-emerald-500" />}
              {active && <div className="w-3.5 h-3.5 shrink-0 border-2 border-blue-500 border-t-transparent rounded-full animate-spin" />}
              {failed && <XCircle className="w-3.5 h-3.5 shrink-0 text-rose-500" />}
              {!done && !active && !failed && <div className="w-3.5 h-3.5 shrink-0 rounded-full border border-muted-foreground/30" />}
              <span>{STAGE_LABELS[s] || s}</span>
            </div>
          )
        })}
      </div>
    </div>
  )
}

function ModelSelectionCard({ selection, profile }: {
  selection: ModelSelectionResult | null
  profile: DatasetProfile | null
}) {
  const [expanded, setExpanded] = useState(false)
  if (!selection) return null

  const selectedAlgo = selection.selected_algorithm || selection.primary_model
  const costColor = selection.estimated_cost === 'low'
    ? 'text-emerald-600' : selection.estimated_cost === 'high'
    ? 'text-rose-600' : 'text-amber-600'

  return (
    <Card className="border-indigo-200 bg-indigo-50/30">
      <CardHeader className="pb-3">
        <CardTitle className="flex items-center gap-2 text-sm text-indigo-800">
          <Brain className="w-4 h-4 text-indigo-600" />
          Intelligent Model Selection
          {selection.fallback_used && (
            <Badge variant="secondary" className="text-xs ml-2 bg-amber-100 text-amber-700">Fallback used</Badge>
          )}
        </CardTitle>
      </CardHeader>
      <CardContent className="space-y-4">
        <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
          <div className="bg-white rounded-lg p-3 border border-indigo-100">
            <p className="text-xs text-muted-foreground">Selected Model</p>
            <p className="text-sm font-bold text-indigo-700 capitalize mt-0.5">
              {selectedAlgo.replace(/_/g, ' ')}
            </p>
          </div>
          <div className="bg-white rounded-lg p-3 border border-indigo-100">
            <p className="text-xs text-muted-foreground">Compatibility Score</p>
            <p className="text-sm font-bold text-foreground mt-0.5">
              {selection.compatibility_score?.toFixed(0)}<span className="text-xs text-muted-foreground">/100</span>
            </p>
          </div>
          <div className="bg-white rounded-lg p-3 border border-indigo-100">
            <p className="text-xs text-muted-foreground">Computational Cost</p>
            <p className={`text-sm font-bold mt-0.5 capitalize ${costColor}`}>
              {selection.estimated_cost}
            </p>
          </div>
          {profile && (
            <div className="bg-white rounded-lg p-3 border border-indigo-100">
              <p className="text-xs text-muted-foreground">Dataset Type</p>
              <p className="text-sm font-bold text-foreground mt-0.5">
                {profile.is_univariate ? 'Univariate' : 'Multivariate'}
              </p>
            </div>
          )}
        </div>

        {/* Selection reason */}
        <div className="bg-white rounded-lg p-3 border border-indigo-100">
          <p className="text-xs text-muted-foreground mb-1">Selection Reason</p>
          <p className="text-sm text-foreground">{selection.selection_reason}</p>
          {selection.note && (
            <p className="text-xs text-indigo-600 mt-1">{selection.note}</p>
          )}
        </div>

        {/* Profile summary */}
        {profile && (
          <div className="grid grid-cols-2 md:grid-cols-4 gap-2 text-xs">
            {[
              { label: 'Rows', value: profile.n_rows.toLocaleString() },
              { label: 'Features', value: profile.n_numeric_features },
              { label: 'Missing %', value: `${profile.missing_value_pct.toFixed(1)}%` },
              { label: 'Autocorrelation', value: profile.autocorrelation_strength.toFixed(3) },
              { label: 'Has Trend', value: profile.has_trend ? 'Yes' : 'No' },
              { label: 'Has Seasonality', value: profile.has_seasonality ? 'Yes' : 'No' },
              { label: 'Sampling', value: profile.sampling_irregular ? 'Irregular' : 'Regular' },
              { label: 'Extreme Outliers', value: profile.has_extreme_outliers ? 'Yes' : 'No' },
            ].map(({ label, value }) => (
              <div key={label} className="bg-white rounded p-2 border border-indigo-100">
                <p className="text-muted-foreground">{label}</p>
                <p className="font-semibold text-foreground">{value}</p>
              </div>
            ))}
          </div>
        )}

        {/* Alternative models */}
        {selection.alternative_models && selection.alternative_models.length > 0 && (
          <div>
            <p className="text-xs text-muted-foreground mb-1.5">Alternative Models</p>
            <div className="flex flex-wrap gap-1.5">
              {selection.alternative_models.map((m) => (
                <Badge key={m} variant="secondary" className="text-xs">
                  {m.replace(/_/g, ' ')}
                </Badge>
              ))}
            </div>
          </div>
        )}

        {/* Expandable per-model scores */}
        {selection.all_scores && selection.all_scores.length > 0 && (
          <div>
            <button
              onClick={() => setExpanded(!expanded)}
              className="flex items-center gap-1 text-xs text-indigo-600 hover:text-indigo-800"
            >
              {expanded ? <ChevronUp className="w-3 h-3" /> : <ChevronDown className="w-3 h-3" />}
              {expanded ? 'Hide' : 'Show'} detailed model scores
            </button>
            {expanded && (
              <div className="mt-2 grid grid-cols-1 md:grid-cols-2 gap-2">
                {selection.all_scores.map((s) => (
                  <div key={s.model} className={`p-2 rounded border text-xs ${
                    s.compatible ? 'bg-white border-border' : 'bg-muted/30 border-muted'
                  }`}>
                    <div className="flex items-center justify-between mb-1">
                      <span className="font-medium capitalize">{s.model.replace(/_/g, ' ')}</span>
                      <span className={`font-mono font-bold ${s.compatible ? 'text-indigo-600' : 'text-muted-foreground'}`}>
                        {s.score.toFixed(0)}/100
                      </span>
                    </div>
                    {s.reasons.length > 0 && (
                      <p className="text-emerald-700 text-[10px]">✓ {s.reasons[0]}</p>
                    )}
                    {s.disqualifiers.length > 0 && (
                      <p className="text-rose-600 text-[10px]">✗ {s.disqualifiers[0]}</p>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </CardContent>
    </Card>
  )
}

function ResultsSummaryCard({ run }: { run: AnalysisRunDetail }) {
  const metrics = run.metrics as any
  if (!metrics || run.status !== 'completed') return null

  const anomalyPct = run.total_rows > 0
    ? ((run.anomaly_count / run.total_rows) * 100).toFixed(2)
    : '0.00'
  const normalCount = run.total_rows - run.anomaly_count
  const timing = metrics.timing || {}

  return (
    <Card className="border-emerald-200 bg-emerald-50/20">
      <CardHeader className="pb-3">
        <CardTitle className="flex items-center gap-2 text-sm text-emerald-800">
          <BarChart3 className="w-4 h-4 text-emerald-600" />
          Analysis Results
        </CardTitle>
      </CardHeader>
      <CardContent className="space-y-4">
        <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
          {[
            { label: 'Total Records', value: run.total_rows.toLocaleString(), color: 'text-blue-600' },
            { label: 'Anomalies', value: run.anomaly_count.toLocaleString(), color: 'text-rose-600' },
            { label: 'Normal', value: normalCount.toLocaleString(), color: 'text-emerald-600' },
            { label: 'Anomaly %', value: `${anomalyPct}%`, color: 'text-amber-600' },
            { label: 'Duration', value: run.duration_seconds ? `${run.duration_seconds.toFixed(1)}s` : '—', color: 'text-indigo-600' },
          ].map(({ label, value, color }) => (
            <div key={label} className="bg-white rounded-lg p-3 border border-emerald-100">
              <p className="text-xs text-muted-foreground">{label}</p>
              <p className={`text-lg font-bold mt-0.5 ${color}`}>{value}</p>
            </div>
          ))}
        </div>

        {/* Timing breakdown */}
        {Object.keys(timing).length > 1 && (
          <div>
            <p className="text-xs text-muted-foreground mb-2">Stage Timing</p>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-2 text-xs">
              {[
                { key: 'load_seconds', label: 'Load' },
                { key: 'profiling_seconds', label: 'Profile' },
                { key: 'selection_seconds', label: 'Select' },
                { key: 'model_seconds', label: 'Model' },
                { key: 'result_generation_seconds', label: 'Results' },
                { key: 'total_seconds', label: 'Total' },
              ].filter(({ key }) => timing[key] != null).map(({ key, label }) => (
                <div key={key} className="bg-white rounded p-2 border border-emerald-100">
                  <p className="text-muted-foreground">{label}</p>
                  <p className="font-semibold font-mono">{timing[key].toFixed(3)}s</p>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Evaluation metrics if available */}
        {metrics.evaluation && (
          <div>
            <p className="text-xs text-muted-foreground mb-2">Detection Quality</p>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-2 text-xs">
              {[
                { label: 'Precision', key: 'precision' },
                { label: 'Recall', key: 'recall' },
                { label: 'F1 Score', key: 'f1_score' },
                { label: 'ROC AUC', key: 'roc_auc' },
              ].filter(({ key }) => metrics.evaluation[key] != null).map(({ label, key }) => (
                <div key={key} className="bg-white rounded p-2 border border-emerald-100">
                  <p className="text-muted-foreground">{label}</p>
                  <p className="font-semibold">{metrics.evaluation[key].toFixed(3)}</p>
                </div>
              ))}
            </div>
          </div>
        )}
      </CardContent>
    </Card>
  )
}

export function AnalysisPage() {
  const { runId } = useParams<{ runId?: string }>()
  const navigate = useNavigate()
  const [datasets, setDatasets] = useState<DatasetListItem[]>([])
  const [selectedDatasetId, setSelectedDatasetId] = useState<number | null>(null)
  const [algorithm, setAlgorithm] = useState('auto')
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

  const startPolling = (id: number) => {
    stopPolling()
    // Use lightweight status endpoint while running, full detail when done
    pollIntervalRef.current = window.setInterval(async () => {
      try {
        const updated = await api.getAnalysisRun(id)
        setRun(updated)
        if (updated.status === 'completed' || updated.status === 'failed') {
          stopPolling()
        }
      } catch (e) {
        console.error(e)
      }
    }, 2500)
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
      setLoading(true)
      api.getAnalysisRun(Number(runId))
        .then(setRun)
        .catch(console.error)
        .finally(() => setLoading(false))
    } else {
      setLoading(false)
    }
  }, [runId])

  useEffect(() => {
    if (run && (run.status === 'pending' || run.status === 'running')) {
      startPolling(run.id)
    } else {
      stopPolling()
    }
    return stopPolling
  }, [run?.id, run?.status])

  async function loadDatasets() {
    try {
      const { items } = await api.listDatasets()
      setDatasets(items)
      if (items.length > 0 && !selectedDatasetId) {
        setSelectedDatasetId(items[0].id)
      }
    } catch {}
  }

  async function startNewAnalysis() {
    if (!selectedDatasetId) {
      toast({ description: 'Please select a dataset first.', variant: 'destructive' })
      return
    }
    setStarting(true)
    try {
      const data = await api.startAnalysis(selectedDatasetId, algorithm)
      toast({
        description: algorithm === 'auto'
          ? `Analysis started — profiling dataset and selecting best model…`
          : `Analysis started with ${algorithm}. Running in background…`
      })
      navigate(`/analysis/${data.id}`)
    } catch (err: any) {
      toast({ description: err.message || 'Failed to start analysis', variant: 'destructive' })
    } finally {
      setStarting(false)
    }
  }

  const getStatusBadge = (status: string) => (
    <Badge
      variant={(status === 'completed' ? 'success' : status === 'failed' ? 'danger' : 'warning') as any}
      className="text-xs"
    >
      {status}
    </Badge>
  )

  const modelResults = (run?.metrics as any)?.model_results as Record<string, ModelResult> | undefined
  const isActive = run && (run.status === 'pending' || run.status === 'running')

  if (loading) {
    return (
      <div className="flex items-center justify-center min-h-[400px]">
        <div className="flex flex-col items-center gap-3">
          <div className="w-10 h-10 rounded-full border-4 border-indigo-200 border-t-indigo-600 animate-spin" />
          <p className="text-sm text-muted-foreground">Loading…</p>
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
            Upload a dataset and run intelligent anomaly detection.
          </p>
        </div>
        <Button variant="outline" size="sm" onClick={() => refetchRuns()}>
          <RefreshCw className="w-3 h-3 mr-1" /> Refresh
        </Button>
      </div>

      {/* New analysis card */}
      <Card>
        <CardHeader>
          <CardTitle className="text-sm flex items-center gap-2">
            <Zap className="w-4 h-4 text-indigo-500" />
            Start New Analysis
          </CardTitle>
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
                className="h-10 px-3 rounded-md border border-input bg-background text-sm outline-none focus:ring-2 focus:ring-ring"
                disabled={datasets.length === 0}
              >
                <option value="">Select a dataset</option>
                {datasets.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.filename} ({d.row_count.toLocaleString()} rows)
                  </option>
                ))}
              </select>
              {datasets.length === 0 && (
                <p className="text-[10px] text-muted-foreground">No datasets. Upload one first.</p>
              )}
            </div>

            <div className="flex flex-col gap-2 md:col-span-2">
              <label className="text-xs font-medium text-muted-foreground uppercase tracking-wider">
                Algorithm
              </label>
              <select
                value={algorithm}
                onChange={(e) => setAlgorithm(e.target.value)}
                className="h-10 px-3 rounded-md border border-input bg-background text-sm outline-none focus:ring-2 focus:ring-ring"
              >
                {SUPPORTED_ALGORITHMS.map((a) => (
                  <option key={a.value} value={a.value}>{a.label}</option>
                ))}
              </select>
              <p className="text-[10px] text-muted-foreground">
                {SUPPORTED_ALGORITHMS.find((a) => a.value === algorithm)?.description}
              </p>
            </div>

            <div className="flex items-end">
              <Button
                onClick={startNewAnalysis}
                disabled={starting || !selectedDatasetId}
                className="w-full bg-indigo-600 text-white hover:bg-indigo-700 disabled:opacity-50 px-6 py-3"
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

      {/* Current run */}
      {run && (
        <div className="space-y-4">
          {/* Status bar */}
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            <MetricCard title="Run ID" value={`#${run.id}`} icon={<Activity className="w-4 h-4" />} color="bg-blue-50 text-blue-600 border-blue-100" />
            <MetricCard title="Status" value={run.status} icon={<Clock className="w-4 h-4" />} color={STATUS_COLORS[run.status] || 'bg-gray-50 text-gray-600'} />
            <MetricCard title="Anomalies" value={run.anomaly_count} icon={<ShieldAlert className="w-4 h-4" />} color="bg-rose-50 text-rose-600 border-rose-100" />
            <MetricCard
              title="Duration"
              value={run.duration_seconds ? `${run.duration_seconds.toFixed(1)}s` : isActive ? '…' : '—'}
              icon={<Clock className="w-4 h-4" />}
              color="bg-indigo-50 text-indigo-600 border-indigo-100"
            />
          </div>

          {/* Stage progress (while running) */}
          {isActive && (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <Card className="border-blue-200 bg-blue-50/40">
                <CardContent className="p-4">
                  <div className="flex items-center gap-3 mb-4">
                    <div className="w-5 h-5 border-2 border-blue-400 border-t-transparent rounded-full animate-spin shrink-0" />
                    <div>
                      <p className="text-sm font-medium text-blue-800">Analysis in progress…</p>
                      <p className="text-xs text-blue-600">
                        {run.stage ? (STAGE_LABELS[run.stage] || run.stage) : 'Processing…'}
                      </p>
                    </div>
                  </div>
                  <StageProgress stage={run.stage} status={run.status} />
                </CardContent>
              </Card>

              {/* Show model selection as it arrives */}
              {run.model_selection && (
                <div>
                  <ModelSelectionCard
                    selection={run.model_selection}
                    profile={run.profile_result}
                  />
                </div>
              )}
            </div>
          )}

          {/* Completed: model selection + results */}
          {run.status === 'completed' && (
            <>
              <ModelSelectionCard selection={run.model_selection} profile={run.profile_result} />
              <ResultsSummaryCard run={run} />
            </>
          )}

          {/* Failed */}
          {run.status === 'failed' && (
            <Card className="border-rose-200 bg-rose-50/40">
              <CardContent className="p-4">
                <p className="text-sm font-medium text-rose-800">Analysis failed</p>
                <p className="text-xs text-rose-600 mt-1">
                  {(run.metrics as any)?.error || 'An unexpected error occurred.'}
                </p>
              </CardContent>
            </Card>
          )}

          {/* Per-model results (ensemble) */}
          {modelResults && (
            <Card>
              <CardHeader>
                <CardTitle className="text-sm">Per-Model Results</CardTitle>
              </CardHeader>
              <CardContent>
                <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
                  {Object.entries(modelResults).map(([model, result]) => (
                    <div key={model} className={`p-3 rounded-lg border ${result.available ? 'bg-muted/30 border-border' : 'bg-rose-50/50 border-rose-200'}`}>
                      <div className="flex items-center gap-2 mb-1">
                        {result.available
                          ? <CheckCircle2 className="w-4 h-4 text-emerald-500 shrink-0" />
                          : <XCircle className="w-4 h-4 text-rose-500 shrink-0" />}
                        <span className="text-xs font-semibold capitalize">{model.replace(/_/g, ' ')}</span>
                      </div>
                      {result.available ? (
                        <div className="space-y-1 text-xs text-muted-foreground">
                          <div className="flex justify-between">
                            <span>Anomalies:</span>
                            <span className="font-mono font-bold text-foreground">{result.n_anomalies}</span>
                          </div>
                          <div className="flex justify-between">
                            <span>Threshold:</span>
                            <span className="font-mono">{result.threshold?.toFixed(4)}</span>
                          </div>
                          {result.evaluation?.f1_score != null && (
                            <div className="flex justify-between">
                              <span>F1:</span>
                              <span className="font-mono">{result.evaluation.f1_score.toFixed(3)}</span>
                            </div>
                          )}
                        </div>
                      ) : (
                        <p className="text-[10px] text-rose-700 mt-1">
                          {result.reason || result.error || 'Unavailable'}
                        </p>
                      )}
                    </div>
                  ))}
                </div>
              </CardContent>
            </Card>
          )}

          {/* Download buttons */}
          {run.status === 'completed' && (
            <Card>
              <CardHeader>
                <CardTitle className="text-sm">Download Reports</CardTitle>
              </CardHeader>
              <CardContent className="flex flex-wrap gap-3">
                <Button variant="outline" size="sm" onClick={() => api.downloadAnomaliesCsv(run.id).catch(() => toast({ description: 'Download failed', variant: 'destructive' }))}>
                  <Download className="w-3 h-3 mr-1" /> Anomalies CSV
                </Button>
                <Button variant="outline" size="sm" onClick={() => api.downloadSummaryJson(run.id).catch(() => toast({ description: 'Download failed', variant: 'destructive' }))}>
                  <Download className="w-3 h-3 mr-1" /> Summary JSON
                </Button>
                <Button variant="outline" size="sm" onClick={() => api.downloadModelMetricsCsv(run.id).catch(() => toast({ description: 'Download failed', variant: 'destructive' }))}>
                  <Download className="w-3 h-3 mr-1" /> Model Metrics CSV
                </Button>
                {(run.metrics as any)?.algorithm === 'lstm_forecasting' && (
                  <Button variant="outline" size="sm" onClick={() => navigate(`/analysis/${run.id}/forecast`)}>
                    View Forecast →
                  </Button>
                )}
                <Button variant="outline" size="sm" onClick={() => navigate(`/anomalies?run_id=${run.id}`)}>
                  <ShieldAlert className="w-3 h-3 mr-1" /> View Anomalies
                </Button>
              </CardContent>
            </Card>
          )}
        </div>
      )}

      <Separator />

      {/* All runs table */}
      <Card>
        <CardHeader>
          <CardTitle className="text-sm">All Runs</CardTitle>
        </CardHeader>
        <CardContent className="p-0 pt-3">
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-border">
                  {['ID', 'Dataset', 'Algorithm', 'Status', 'Stage', 'Anomalies', 'Duration', 'Started'].map((h) => (
                    <th key={h} className="pb-3 px-4 text-xs font-medium text-muted-foreground">{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {runsData?.map((r) => (
                  <tr
                    key={r.id}
                    className="border-b border-border/50 hover:bg-accent cursor-pointer"
                    onClick={() => navigate(`/analysis/${r.id}`)}
                  >
                    <td className="py-3 px-4 text-sm font-mono text-muted-foreground">{r.id}</td>
                    <td className="py-3 px-4 text-sm truncate max-w-[150px]">{r.dataset_filename}</td>
                    <td className="py-3 px-4 text-sm text-muted-foreground capitalize">{r.model_name ?? '—'}</td>
                    <td className="py-3 px-4 text-sm">{getStatusBadge(r.status)}</td>
                    <td className="py-3 px-4 text-xs text-muted-foreground">
                      {r.stage ? (STAGE_LABELS[r.stage] || r.stage) : '—'}
                    </td>
                    <td className="py-3 px-4 text-sm font-mono">{r.anomaly_count}</td>
                    <td className="py-3 px-4 text-sm font-mono text-muted-foreground">—</td>
                    <td className="py-3 px-4 text-sm text-muted-foreground">
                      {r.started_at ? new Date(r.started_at).toLocaleTimeString() : '—'}
                    </td>
                  </tr>
                ))}
                {!runsData?.length && (
                  <tr>
                    <td colSpan={8} className="py-8 text-center text-muted-foreground">No analysis runs yet.</td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </CardContent>
      </Card>
    </div>
  )
}

function MetricCard({ title, value, icon, color }: {
  title: string; value: string | number; icon: React.ReactNode; color: string
}) {
  return (
    <Card>
      <CardContent className="p-4">
        <div className="flex items-center justify-between">
          <div>
            <p className="text-xs font-medium text-muted-foreground uppercase tracking-wider">{title}</p>
            <p className="text-xl font-bold text-foreground capitalize">{value}</p>
          </div>
          <div className={`w-9 h-9 rounded-lg flex items-center justify-center ${color}`}>{icon}</div>
        </div>
      </CardContent>
    </Card>
  )
}
