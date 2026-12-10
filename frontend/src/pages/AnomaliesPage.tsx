import { useEffect, useState } from 'react'
import { api } from '@/services/api'
import { CardContent, CardHeader, CardTitle } from '@/components/ui'
import { ShieldAlert, RefreshCw } from 'lucide-react'
import type { AnomalyEvent } from '@/types'

export function AnomaliesPage() {
  const [runId, setRunId] = useState('')
  const [anomalies, setAnomalies] = useState<AnomalyEvent[]>([])
  const [total, setTotal] = useState(0)
  const [loading, setLoading] = useState(false)

  useEffect(() => {
    if (runId) {
      loadAnomalies(Number(runId))
    }
  }, [runId])

  async function loadAnomalies(id: number) {
    setLoading(true)
    try {
      const data = await api.listAnomalies(id)
      setAnomalies(data.items)
      setTotal(data.total)
    } catch (err: any) {
      alert(err.message || 'Failed to load anomalies')
    } finally {
      setLoading(false)
    }
  }

  const severityColor = (severity: string) => {
    switch (severity) {
      case 'high': return 'bg-red-100 text-red-700'
      case 'medium': return 'bg-yellow-100 text-yellow-700'
      case 'low': return 'bg-green-100 text-green-700'
      default: return 'bg-gray-100 text-gray-700'
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-gray-900">Anomalies</h1>
          <p className="text-gray-500">
            View detected anomaly events from analysis runs.
          </p>
        </div>
        <div className="flex items-center gap-3">
          <input
            type="number"
            placeholder="Run ID"
            value={runId}
            onChange={(e) => setRunId(e.target.value)}
            className="px-3 py-2 border border-gray-300 rounded-lg text-sm focus:ring-2 focus:ring-blue-500 focus:border-blue-500 outline-none w-32"
          />
          <button
            onClick={() => {
              if (runId) loadAnomalies(Number(runId))
            }}
            className="px-4 py-2 bg-blue-600 text-white rounded-lg font-medium hover:bg-blue-700 transition-colors"
          >
            <RefreshCw className="w-4 h-4 mr-2" />
            Load
          </button>
        </div>
      </div>

      {loading ? (
        <div className="flex items-center justify-center min-h-[400px]">
          <div className="w-8 h-8 border-4 border-indigo-200 border-t-indigo-600 rounded-full animate-spin" />
        </div>
      ) : anomalies.length === 0 ? (
        <div className="bg-white rounded-xl border border-gray-200 p-8 text-center">
          <ShieldAlert className="w-12 h-12 text-gray-400 mx-auto mb-4" />
          <h3 className="font-semibold text-gray-900 mb-2">No anomalies found</h3>
          <p className="text-gray-500">
            Enter a run ID above to view detected anomalies, or start a new
            analysis run first.
          </p>
        </div>
      ) : (
        <div className="bg-white rounded-xl border border-gray-200 overflow-hidden">
          <CardHeader className="pb-4">
            <CardTitle>Anomaly Events ({total} total)</CardTitle>
          </CardHeader>
          <CardContent>
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse">
                <thead>
                  <tr className="border-b border-gray-200">
                    <th className="pb-3 text-left text-xs font-medium text-gray-500">Timestamp</th>
                    <th className="pb-3 text-left text-xs font-medium text-gray-500">Score</th>
                    <th className="pb-3 text-left text-xs font-medium text-gray-500">Threshold</th>
                    <th className="pb-3 text-left text-xs font-medium text-gray-500">Severity</th>
                  </tr>
                </thead>
                <tbody>
                  {anomalies.map((a) => (
                    <tr key={a.id} className="border-b border-gray-100 hover:bg-gray-50 transition-colors">
                      <td className="py-3 text-sm text-gray-900">
                        {new Date(a.timestamp).toLocaleString()}
                      </td>
                      <td className="py-3 text-sm font-mono text-gray-900">
                        {a.anomaly_score.toFixed(4)}
                      </td>
                      <td className="py-3 text-sm font-mono text-gray-600">
                        {a.threshold.toFixed(4)}
                      </td>
                      <td className="py-3 text-sm">
                        <span className={`px-2 py-1 rounded-full text-xs font-medium ${severityColor(a.severity)}`}>
                          {a.severity}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </CardContent>
        </div>
      )}
    </div>
  )
}
