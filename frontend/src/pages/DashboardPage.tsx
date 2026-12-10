import { useEffect, useState } from 'react'
import {
  BarChart,
  Bar,
  PieChart,
  Pie,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { Activity, Upload, ShieldAlert, Bot, TrendingUp } from 'lucide-react'
import { StatCard } from '@/components/ui/stat-card'
import { api } from '@/services/api'
import type { DashboardStats } from '@/types'

// COLORS reserved for future chart theming
export function DashboardPage() {
  const [stats, setStats] = useState<DashboardStats | null>(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    api.getDashboardStats()
      .then((s) => setStats(s))
      .catch(console.error)
      .finally(() => setLoading(false))
  }, [])

  if (loading) {
    return (
      <div className="flex items-center justify-center min-h-[400px]">
        <div className="flex flex-col items-center gap-2 animate-pulse">
          <div className="w-24 h-24 rounded-full border-4 border-blue-200 border-t-blue-600 animate-spin" />
          <p className="text-gray-500">Loading dashboard...</p>
        </div>
      </div>
    )
  }

  if (!stats) {
    return null
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-gray-900">Dashboard</h1>
          <p className="text-gray-500">
            Overview of datasets, analysis runs, and detected anomalies.
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
        <StatCard
          title="Datasets"
          value={stats.total_datasets}
          icon={Upload}
          color="bg-blue-50 text-blue-600 border-blue-100"
        />
        <StatCard
          title="Analysis Runs"
          value={stats.total_analysis_runs}
          icon={Activity}
          color="bg-indigo-50 text-indigo-600 border-indigo-100"
        />
        <StatCard
          title="Anomalies Detected"
          value={stats.total_anomalies}
          icon={ShieldAlert}
          color="bg-red-50 text-red-600 border-red-100"
        />
        <StatCard
          title="Models"
          value={0}
          icon={Bot}
          color="bg-purple-50 text-purple-600 border-purple-100"
          subtitle="Model registry coming soon"
        />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white rounded-xl border border-gray-200 p-6 shadow-sm">
          <h3 className="font-semibold text-gray-900 mb-4 flex items-center gap-2">
            <TrendingUp className="w-4 h-4 text-blue-600" />
            Runs by Status
          </h3>
          <div className="h-64">
            <PieChart>
              <Pie
                data={Object.entries(stats.runs_by_status).map(([name, value]) => ({
                  name,
                  value,
                }))}
                cx="50%"
                cy="50%"
                outerRadius={80}
                dataKey="value"
              >
                <Tooltip />
              </Pie>
            </PieChart>
          </div>
        </div>

        <div className="bg-white rounded-xl border border-gray-200 p-6 shadow-sm">
          <h3 className="font-semibold text-gray-900 mb-4 flex items-center gap-2">
            <ShieldAlert className="w-4 h-4 text-red-600" />
            Anomaly Distribution
          </h3>
          <div className="h-64">
            <BarChart width={400} height={300} data={Object.entries(stats.anomaly_distribution).map(([name, value]) => ({
              name,
              value,
            }))}>
              <XAxis dataKey="name" />
              <YAxis />
              <Tooltip />
              <Bar dataKey="value" fill="#3b82f6" radius={[4, 4, 0, 0]} />
            </BarChart>
          </div>
        </div>
      </div>

      <div className="bg-white rounded-xl border border-gray-200 p-6 shadow-sm">
        <h3 className="font-semibold text-gray-900 mb-4 flex items-center gap-2">
          <Activity className="w-4 h-4 text-indigo-600" />
          Recent Activity
        </h3>
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-gray-200">
                <th className="pb-3 text-left text-xs font-medium text-gray-500">Dataset</th>
                <th className="pb-3 text-left text-xs font-medium text-gray-500">Status</th>
                <th className="pb-3 text-left text-xs font-medium text-gray-500">Anomalies</th>
                <th className="pb-3 text-left text-xs font-medium text-gray-500">Started At</th>
              </tr>
            </thead>
            <tbody>
              {stats.recent_activity.map((run) => (
                <tr key={run.id} className="border-b border-gray-100 hover:bg-gray-50 transition-colors">
                  <td className="py-3 text-sm text-gray-900">{run.dataset_filename}</td>
                  <td className="py-3 text-sm">
                    <span className={`px-2 py-1 rounded-full text-xs font-medium ${
                      run.status === 'completed'
                        ? 'bg-green-100 text-green-700'
                        : run.status === 'failed'
                          ? 'bg-red-100 text-red-700'
                          : 'bg-yellow-100 text-yellow-700'
                    }`}>
                      {run.status}
                    </span>
                  </td>
                  <td className="py-3 text-sm text-gray-900">{run.anomaly_count}</td>
                  <td className="py-3 text-sm text-gray-500">
                    {run.started_at ? new Date(run.started_at).toLocaleString() : '—'}
                  </td>
                </tr>
              ))}
              {stats.recent_activity.length === 0 && (
                <tr>
                  <td colSpan={4} className="py-6 text-center text-gray-500">
                    No recent activity. Upload a dataset and start an analysis run.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  )
}
