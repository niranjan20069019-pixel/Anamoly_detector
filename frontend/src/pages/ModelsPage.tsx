import { useEffect, useState } from 'react'
import { RefreshCw, CheckCircle2, XCircle, Cpu, Database, AlertCircle } from 'lucide-react'
import { api } from '@/services/api'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import type { ModelStatusResponse, ModelMetricsResponse, ModelVersionSummary } from '@/types'

const TYPE_COLORS: Record<string, string> = {
  statistical:   'bg-electric/10 text-electric border-electric/30',
  unsupervised:  'bg-electric/10 text-electric border-electric/30',
  deep_learning: 'bg-electric/10 text-electric border-electric/30',
  supervised:    'bg-electric/10 text-electric border-electric/30',
  forecasting:   'bg-electric/10 text-electric border-electric/30',
}

const MODEL_DISPLAY_NAMES: Record<string, string> = {
  robust_zscore:    'Robust Z-Score',
  isolation_forest: 'Isolation Forest',
  lstm_autoencoder: 'LSTM Autoencoder',
  usad:             'USAD',
  random_forest:    'Random Forest',
  lstm_forecasting: 'LSTM Forecasting',
}

export function ModelsPage() {
  const [status, setStatus] = useState<ModelStatusResponse | null>(null)
  const [metrics, setMetrics] = useState<ModelMetricsResponse | null>(null)
  const [versions, setVersions] = useState<ModelVersionSummary[]>([])
  const [loading, setLoading] = useState(true)
  const [refreshing, setRefreshing] = useState(false)

  async function loadAll() {
    try {
      const [s, m, v] = await Promise.all([
        api.getModelsStatus(),
        api.getModelsMetrics(),
        api.listModels(),
      ])
      setStatus(s)
      setMetrics(m)
      setVersions(v)
    } catch (err) {
      console.error(err)
    } finally {
      setLoading(false)
      setRefreshing(false)
    }
  }

  useEffect(() => { loadAll() }, [])

  const handleRefresh = () => {
    setRefreshing(true)
    loadAll()
  }

  if (loading) {
    return (
      <div className="flex items-center justify-center min-h-[400px]">
        <div className="w-8 h-8 border-4 border-electric/30 border-t-electric rounded-full animate-spin" />
      </div>
    )
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        <div>
          <h1 className="text-xl md:text-2xl font-bold tracking-tight">Model Registry</h1>
          <p className="text-xs text-muted-foreground">
            Training status, availability, and performance metrics for all 6 ML models.
          </p>
        </div>
        <Button variant="outline" size="sm" onClick={handleRefresh} disabled={refreshing}>
          <RefreshCw className={`w-3 h-3 mr-1 ${refreshing ? 'animate-spin' : ''}`} />
          Refresh
        </Button>
      </div>

      {status && (
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          <SummaryCard
            label="Total Models"
            value={status.total_models}
            icon={<Cpu className="w-4 h-4" />}
            color="bg-electric/10 text-electric border-electric/30"
          />
          <SummaryCard
            label="Trained"
            value={status.trained_models}
            icon={<CheckCircle2 className="w-4 h-4" />}
            color="bg-emerald-500/10 text-emerald-500 border-emerald-500/30"
          />
          <SummaryCard
            label="Available"
            value={status.available_models}
            icon={<Database className="w-4 h-4" />}
            color="bg-electric/10 text-electric border-electric/30"
          />
          <SummaryCard
            label="Ensemble Ready"
            value={status.ensemble_ready ? 'Yes' : 'No'}
            icon={<AlertCircle className="w-4 h-4" />}
            color={status.ensemble_ready ? 'bg-emerald-500/10 text-emerald-500 border-emerald-500/30' : 'bg-amber-500/10 text-amber-500 border-amber-500/30'}
          />
        </div>
      )}

      {status && (
        <Card className={`border ${status.ensemble_ready ? 'border-emerald-500/30 bg-emerald-500/10' : 'border-amber-500/30 bg-amber-500/10'}`}>
          <CardContent className="p-4 flex items-start gap-3">
            {status.ensemble_ready
              ? <CheckCircle2 className="w-5 h-5 text-emerald-500 shrink-0 mt-0.5" />
              : <AlertCircle className="w-5 h-5 text-amber-500 shrink-0 mt-0.5" />}
            <div>
              <p className="text-sm font-medium text-foreground">Ensemble Status</p>
              <p className="text-xs text-muted-foreground mt-0.5">{status.ensemble_message}</p>
              <p className="text-xs text-muted-foreground mt-1">
                Artifact directory: <code className="font-mono text-xs bg-secondary px-1 rounded-sm">{status.model_dir}</code>
              </p>
            </div>
          </CardContent>
        </Card>
      )}

      {status && (
        <div>
          <h2 className="text-xs font-semibold uppercase tracking-wider text-muted-foreground mb-3">
            Model Status &amp; Availability
          </h2>
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
            {Object.entries(status.models).map(([key, model]) => (
              <Card key={key} className={`border ${model.available ? 'border-border' : 'border-amber-500/30'}`}>
                <CardHeader className="pb-2">
                  <div className="flex items-center justify-between">
                    <CardTitle className="text-sm font-semibold">
                      {MODEL_DISPLAY_NAMES[key] ?? key}
                    </CardTitle>
                    {model.available
                      ? <CheckCircle2 className="w-4 h-4 text-emerald-500" />
                      : <XCircle className="w-4 h-4 text-amber-500" />}
                  </div>
                  <div className="flex items-center gap-2 mt-1">
                    <span className={`text-[10px] px-2 py-0.5 rounded-sm border font-medium ${TYPE_COLORS[model.type] ?? 'bg-secondary text-muted-foreground border-border'}`}>
                      {model.type}
                    </span>
                    {model.requires_labels && (
                      <span className="text-[10px] px-2 py-0.5 rounded-sm border bg-amber-500/10 text-amber-500 border-amber-500/30">
                        requires labels
                      </span>
                    )}
                  </div>
                </CardHeader>
                <CardContent className="pt-0 space-y-2">
                  <p className="text-xs text-muted-foreground">{model.description}</p>
                  <div className="text-xs">
                    <span className={`font-medium ${model.available ? 'text-emerald-400' : 'text-amber-400'}`}>
                      {model.status_message}
                    </span>
                  </div>
                  {model.artifacts_found.length > 0 && (
                    <div className="text-[10px] text-muted-foreground">
                      <span className="text-emerald-400">✓</span> {model.artifacts_found.join(', ')}
                    </div>
                  )}
                  {model.artifacts_missing.length > 0 && (
                    <div className="text-[10px] text-amber-400">
                      Missing: {model.artifacts_missing.join(', ')}
                    </div>
                  )}
                </CardContent>
              </Card>
            ))}
          </div>
        </div>
      )}

      {metrics && metrics.models.length > 0 && (
        <div>
          <h2 className="text-xs font-semibold uppercase tracking-wider text-muted-foreground mb-3">
            Run Performance Metrics
          </h2>
          <Card>
            <CardContent className="p-0">
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse">
                  <thead>
                    <tr className="border-b border-border">
                      {['Model', 'Runs', 'Anomalies', 'Avg Duration', 'Avg Precision', 'Avg Recall', 'Avg F1', 'Last Run'].map((h) => (
                        <th key={h} className="px-4 pb-3 pt-4 text-xs font-medium text-muted-foreground whitespace-nowrap">{h}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {metrics.models.map((m) => (
                      <tr key={m.model_name} className="border-b border-border/50 hover:bg-secondary transition-colors">
                        <td className="px-4 py-3 text-sm font-medium capitalize">
                          {MODEL_DISPLAY_NAMES[m.model_name] ?? m.model_name}
                        </td>
                        <td className="px-4 py-3 text-sm font-mono">{m.run_count}</td>
                        <td className="px-4 py-3 text-sm font-mono">{m.total_anomalies_detected.toLocaleString()}</td>
                        <td className="px-4 py-3 text-sm font-mono">{m.avg_duration_seconds.toFixed(1)}s</td>
                        <td className="px-4 py-3 text-sm font-mono">
                          {m.avg_precision != null ? m.avg_precision.toFixed(3) : <span className="text-muted-foreground text-xs">N/A*</span>}
                        </td>
                        <td className="px-4 py-3 text-sm font-mono">
                          {m.avg_recall != null ? m.avg_recall.toFixed(3) : <span className="text-muted-foreground text-xs">N/A*</span>}
                        </td>
                        <td className="px-4 py-3 text-sm font-mono">
                          {m.avg_f1_score != null ? m.avg_f1_score.toFixed(3) : <span className="text-muted-foreground text-xs">N/A*</span>}
                        </td>
                        <td className="px-4 py-3 text-sm text-muted-foreground">
                          {m.latest_run_id ? `#${m.latest_run_id}` : '—'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <p className="text-[10px] text-muted-foreground px-4 py-2">
                  * Precision/Recall/F1 require a labelled dataset with an is_anomaly column.
                  Unsupervised models report N/A unless ground truth was present.
                </p>
              </div>
            </CardContent>
          </Card>
        </div>
      )}

      {versions.length > 0 && (
        <div>
          <h2 className="text-xs font-semibold uppercase tracking-wider text-muted-foreground mb-3">
            Trained Model Versions (Database)
          </h2>
          <Card>
            <CardContent className="p-0">
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse">
                  <thead>
                    <tr className="border-b border-border">
                      {['ID', 'Algorithm', 'Features', 'Window Size', 'Threshold', 'Created'].map((h) => (
                        <th key={h} className="px-4 pb-3 pt-4 text-xs font-medium text-muted-foreground">{h}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {versions.map((v) => (
                      <tr key={v.id} className="border-b border-border/50 hover:bg-secondary transition-colors">
                        <td className="px-4 py-3 text-sm font-mono text-muted-foreground">{v.id}</td>
                        <td className="px-4 py-3 text-sm capitalize">{MODEL_DISPLAY_NAMES[v.algorithm] ?? v.algorithm}</td>
                        <td className="px-4 py-3 text-sm text-muted-foreground">{v.feature_schema.length} cols</td>
                        <td className="px-4 py-3 text-sm font-mono">{v.window_size ?? '—'}</td>
                        <td className="px-4 py-3 text-sm font-mono">{v.threshold != null ? v.threshold.toFixed(4) : '—'}</td>
                        <td className="px-4 py-3 text-sm text-muted-foreground">
                          {new Date(v.created_at).toLocaleString()}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </CardContent>
          </Card>
        </div>
      )}

      {versions.length === 0 && metrics?.models.length === 0 && (
        <Card className="p-12 text-center">
          <Cpu className="w-10 h-10 text-muted-foreground mx-auto mb-4 opacity-50" />
          <h3 className="font-semibold text-foreground mb-2">No runs yet</h3>
          <p className="text-sm text-muted-foreground">
            Upload a dataset and start an analysis run to train models.
          </p>
        </Card>
      )}
    </div>
  )
}

function SummaryCard({ label, value, icon, color }: {
  label: string; value: number | string; icon: React.ReactNode; color: string
}) {
  return (
    <Card>
      <CardContent className="p-4 flex items-center gap-3">
        <div className={`w-9 h-9 rounded-sm flex items-center justify-center shrink-0 ${color}`}>
          {icon}
        </div>
        <div>
          <p className="text-xs text-muted-foreground">{label}</p>
          <p className="text-xl font-bold text-foreground">{value}</p>
        </div>
      </CardContent>
    </Card>
  )
}
