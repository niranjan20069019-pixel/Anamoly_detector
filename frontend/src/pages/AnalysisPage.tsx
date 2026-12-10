import { useEffect, useState } from 'react'
import { useParams, useNavigate } from 'react-router-dom'
import { api } from '@/services/api'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui'
import { Activity, Play, ShieldAlert, Cpu } from 'lucide-react'
import type { AnalysisRunDetail } from '@/types'

export function AnalysisPage() {
  const { runId } = useParams<{ runId?: string }>()
  const navigate = useNavigate()
  const [run, setRun] = useState<AnalysisRunDetail | null>(null)
  const [loading, setLoading] = useState(true)
  const [running, setRunning] = useState(false)

  useEffect(() => {
    if (runId) {
      loadRun(Number(runId))
    }
  }, [runId])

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
    setRunning(true)
    try {
      const data = await api.startAnalysis(1)
      setRun(data as unknown as AnalysisRunDetail)
      navigate(`/analysis/${data.id}`)
    } catch (err: any) {
      alert(err.message || 'Failed to start analysis')
    } finally {
      setRunning(false)
    }
  }

  if (loading) {
    return (
      <div className="flex items-center justify-center min-h-[400px]">
        <div className="flex flex-col items-center gap-2 animate-pulse">
          <div className="w-16 h-16 rounded-full border-4 border-indigo-200 border-t-indigo-600 animate-spin" />
          <p className="text-gray-500">Loading analysis run...</p>
        </div>
      </div>
    )
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-gray-900">Analysis Runs</h1>
          <p className="text-gray-500">
            Train models and detect anomalies in your time-series data.
          </p>
        </div>
        <div className="flex items-center gap-3">
          <button
            onClick={startNewAnalysis}
            disabled={running}
            className="flex items-center gap-2 px-4 py-2 bg-indigo-600 text-white rounded-lg font-medium hover:bg-indigo-700 disabled:opacity-60 disabled:cursor-not-allowed transition-colors"
          >
            {running ? (
              <div className="w-4 h-4 border-2 border-white/50 border-t-transparent rounded-full animate-spin" />
            ) : (
              <Play className="w-4 h-4" />
            )}
            {running ? 'Running...' : 'Start Analysis'}
          </button>
        </div>
      </div>

      {run ? (
        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          <Card>
            <CardHeader>
              <CardTitle className="text-sm">Run ID</CardTitle>
            </CardHeader>
            <CardContent className="text-lg font-mono text-gray-900">{run.id}</CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle className="text-sm">Status</CardTitle>
            </CardHeader>
            <CardContent className="flex items-center gap-2">
              <span className={`w-2 h-2 rounded-full ${run.status === 'completed' ? 'bg-green-500' : run.status === 'failed' ? 'bg-red-500' : 'bg-yellow-500 animate-pulse'}`} />
              <span className="font-medium text-gray-900 capitalize">{run.status}</span>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle className="text-sm">Anomalies</CardTitle>
            </CardHeader>
            <CardContent className="text-2xl font-bold text-red-600">{run.anomaly_count}</CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle className="text-sm">Duration</CardTitle>
            </CardHeader>
            <CardContent className="text-lg font-mono text-gray-900">
              {run.duration_seconds ? run.duration_seconds.toFixed(2) + 's' : '—'}
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle className="text-sm">Algorithm</CardTitle>
            </CardHeader>
            <CardContent className="text-sm text-gray-600 capitalize">
              {String((run.metrics as Record<string, unknown> | undefined)?.algorithm ?? 'lstm_autoencoder')}
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle className="text-sm">Threshold</CardTitle>
            </CardHeader>
            <CardContent className="text-lg font-mono text-gray-900">
              {typeof run.metrics?.threshold === 'number' ? run.metrics.threshold.toFixed(4) : '—'}
            </CardContent>
          </Card>
        </div>
      ) : (
        <div className="bg-white rounded-xl border border-gray-200 p-8 text-center">
          <Activity className="w-12 h-12 text-gray-400 mx-auto mb-4" />
          <h3 className="font-semibold text-gray-900 mb-2">No analysis run selected</h3>
          <p className="text-gray-500 mb-6">
            Start a new analysis run to train a model and detect anomalies.
          </p>
          <button
            onClick={startNewAnalysis}
            className="px-6 py-3 bg-indigo-600 text-white rounded-lg font-medium hover:bg-indigo-700 transition-colors"
          >
            Start Analysis
          </button>
        </div>
      )}

      {run && run.metrics && (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          <Card>
            <CardHeader>
              <CardTitle>Training Metrics</CardTitle>
            </CardHeader>
            <CardContent className="space-y-3">
              <div className="flex justify-between text-sm">
                <span className="text-gray-500">Best Val Loss</span>
                <span className="font-mono text-gray-900">
                  {(() => {
                    const m = run.metrics as Record<string, unknown> | undefined
                    const v = m?.best_val_loss
                    return typeof v === 'number' ? v.toFixed(6) : '—'
                  })()}
                </span>
              </div>
              <div className="flex justify-between text-sm">
                <span className="text-gray-500">Epochs Trained</span>
                <span className="font-mono text-gray-900">
                  {(() => {
                    const m = run.metrics as Record<string, unknown> | undefined
                    const meta = m?.metadata as Record<string, unknown> | undefined
                    return String(meta?.epochs_trained ?? '—')
                  })()}
                </span>
              </div>
              <div className="flex justify-between text-sm">
                <span className="text-gray-500">Threshold Method</span>
                <span className="font-mono text-gray-900">
                  {(() => {
                    const m = run.metrics as Record<string, unknown> | undefined
                    return (m?.threshold_method as string | undefined) ?? 'percentile_99.0'
                  })()}
                </span>
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Evaluation Metrics</CardTitle>
            </CardHeader>
            <CardContent className="space-y-3">
              {(() => {
                const evalResult = (run.metrics as Record<string, unknown>)?.evaluation as Record<string, unknown> | undefined
                if (!evalResult) {
                  return (
                    <p className="text-xs text-gray-500">
                      No ground-truth labels available. Evaluation metrics require an
                      &quot;is_anomaly&quot; column in the dataset.
                    </p>
                  )
                }
                return (
                  <>
                    <div className="flex justify-between text-sm">
                      <span className="text-gray-500">Precision</span>
                      <span className="font-mono text-gray-900">
                        {typeof evalResult.precision === 'number' ? evalResult.precision.toFixed(3) : 'N/A'}
                      </span>
                    </div>
                    <div className="flex justify-between text-sm">
                      <span className="text-gray-500">Recall</span>
                      <span className="font-mono text-gray-900">
                        {typeof evalResult.recall === 'number' ? evalResult.recall.toFixed(3) : 'N/A'}
                      </span>
                    </div>
                    <div className="flex justify-between text-sm">
                      <span className="text-gray-500">F1 Score</span>
                      <span className="font-mono text-gray-900">
                        {typeof evalResult.f1_score === 'number' ? evalResult.f1_score.toFixed(3) : 'N/A'}
                      </span>
                    </div>
                  </>
                )
              })()}
            </CardContent>
          </Card>
        </div>
      )}

      {run && (
        <div className="mt-8">
          <h3 className="font-semibold text-gray-900 mb-4">Next Steps</h3>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <button
              onClick={() => navigate(`/anomalies?run_id=${run.id}`)}
              className="px-4 py-2 bg-white border border-gray-300 rounded-lg text-gray-700 hover:bg-gray-50 transition-colors"
            >
              <ShieldAlert className="w-4 h-4 mr-2" />
              View Anomalies
            </button>
            <button
              onClick={() => navigate('/models')}
              className="px-4 py-2 bg-white border border-gray-300 rounded-lg text-gray-700 hover:bg-gray-50 transition-colors"
            >
              <Cpu className="w-4 h-4 mr-2" />
              Browse Models
            </button>
          </div>
        </div>
      )}
    </div>
  )
}
