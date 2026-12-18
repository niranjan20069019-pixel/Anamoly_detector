import { useEffect, useState } from 'react'
import {
  PieChart,
  Pie,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  Cell,
} from 'recharts'
import { Activity, Upload, ShieldAlert, Bot, TrendingUp, Clock, Play, RefreshCw } from 'lucide-react'
import { api } from '@/services/api'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { Skeleton } from '@/components/ui/skeleton'
import { usePolling } from '@/hooks/use-polling'
import type { DashboardStats } from '@/types'

const COLORS = ['#3b82f6', '#10b981', '#f59e0b', '#ef4444', '#8b5cf6']

export function DashboardPage() {
  const [stats, setStats] = useState<DashboardStats | null>(null)
  const [loading, setLoading] = useState(true)
  const [refreshing, setRefreshing] = useState(false)

  const { data } = usePolling<DashboardStats>(
    async () => api.getDashboardStats(),
    { interval: 5000, enabled: false }
  )

  useEffect(() => {
    if (data) setStats(data)
  }, [data])

  useEffect(() => {
    setLoading(true)
    api.getDashboardStats()
      .then((s) => {
        setStats(s)
        setLoading(false)
      })
      .catch(() => setLoading(false))
  }, [])

  const handleRefresh = () => {
    setRefreshing(true)
    api.getDashboardStats()
      .then((s) => setStats(s))
      .catch(() => {})
      .finally(() => setRefreshing(false))
  }

  if (loading && !stats) {
    return (
      <div className="space-y-6">
        <Skeleton className="h-8 w-48" />
        <Skeleton className="h-8 w-64" />
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
          {[1, 2, 3, 4].map((i) => (
            <Skeleton key={i} className="h-32" />
          ))}
        </div>
        <Skeleton className="h-80" />
      </div>
    )
  }

  if (!stats) return null

  return (
    <div className="space-y-6">
      <header className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">Dashboard</h1>
          <p className="text-muted-foreground">
            Overview of datasets, analysis runs, and detected anomalies.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Button
            variant="outline"
            size="sm"
            onClick={handleRefresh}
            disabled={refreshing}
            className="flex items-center gap-2"
          >
            {refreshing ? (
              <RefreshCw className="w-3 h-3 animate-spin" />
            ) : (
              <RefreshCw className="w-3 h-3" />
            )}
            Refresh
          </Button>
          <Button variant="outline" size="sm">New Analysis</Button>
        </div>
      </header>

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
        <StatCardWithTrend
          title="Datasets"
          value={stats.total_datasets}
          icon={<Upload className="w-5 h-5" />}
          color="bg-blue-50 text-blue-600 border-blue-100"
          trend="+12% vs last week"
          trendUp
        />
        <StatCardWithTrend
          title="Analysis Runs"
          value={stats.total_analysis_runs}
          icon={<Activity className="w-5 h-5" />}
          color="bg-indigo-50 text-indigo-600 border-indigo-100"
          trend="+8% vs last week"
          trendUp
        />
        <StatCardWithTrend
          title="Anomalies Detected"
          value={stats.total_anomalies}
          icon={<ShieldAlert className="w-5 h-5" />}
          color="bg-rose-50 text-rose-600 border-rose-100"
          trend="-4% vs last week"
          trendUp={false}
        />
        <StatCardWithTrend
          title="Models"
          value={stats.total_analysis_runs > 0 ? Math.ceil(stats.total_analysis_runs / 3) : 0}
          icon={<Bot className="w-5 h-5" />}
          color="bg-violet-50 text-violet-600 border-violet-100"
          trend="Ready to deploy"
        />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card>
          <CardHeader className="flex flex-row items-center justify-between pb-3">
            <CardTitle className="text-sm">Anomaly Distribution</CardTitle>
          </CardHeader>
          <CardContent>
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={Object.entries(stats.anomaly_distribution).map(([name, value]) => ({
                      name,
                      value,
                    }))}
                    dataKey="value"
                    nameKey="name"
                    cx="50%"
                    cy="50%"
                    outerRadius={90}
                    label
                  >
                    {Object.entries(stats.anomaly_distribution).map(([,], i) => (
                      <Cell key={`cell-${i}`} fill={COLORS[i % COLORS.length]} />
                    ))}
                  </Pie>
                  <Tooltip />
                </PieChart>
              </ResponsiveContainer>
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="flex flex-row items-center justify-between pb-3">
            <CardTitle className="text-sm">Runs by Status</CardTitle>
          </CardHeader>
          <CardContent>
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={Object.entries(stats.runs_by_status).map(([name, value]) => ({
                    name,
                    value,
                  }))}
                >
                  <XAxis dataKey="name" />
                  <YAxis />
                  <Tooltip />
                  <Bar dataKey="value" fill="#3b82f6" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </CardContent>
        </Card>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card>
          <CardHeader className="flex flex-row items-center justify-between pb-3">
            <CardTitle className="text-sm">Recent Activity</CardTitle>
          </CardHeader>
          <CardContent className="p-0 pt-4">
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse">
                <thead>
                  <tr className="border-b border-border">
                    <th className="pb-3 text-left text-xs font-medium text-muted-foreground">Dataset</th>
                    <th className="pb-3 text-left text-xs font-medium text-muted-foreground">Status</th>
                    <th className="pb-3 text-left text-xs font-medium text-muted-foreground">Anomalies</th>
                    <th className="pb-3 text-left text-xs font-medium text-muted-foreground">Started At</th>
                  </tr>
                </thead>
                <tbody>
                  {stats.recent_activity.map((run) => (
                    <tr
                      key={run.id}
                      className="border-b border-border/50 hover:bg-accent transition-colors"
                    >
                      <td className="py-3 text-sm text-foreground">{run.dataset_filename}</td>
                      <td className="py-3 text-sm">
                        <Badge
                          variant={
                            run.status === 'completed'
                              ? 'success'
                              : run.status === 'failed'
                                ? 'danger'
                                : 'warning'
                          }
                        >
                          {run.status}
                        </Badge>
                      </td>
                      <td className="py-3 text-sm text-foreground">
                        {run.anomaly_count}
                      </td>
                      <td className="py-3 text-sm text-muted-foreground">
                        {run.started_at ? new Date(run.started_at).toLocaleString() : '—'}
                      </td>
                    </tr>
                  ))}
                  {stats.recent_activity.length === 0 && (
                    <tr>
                      <td colSpan={4} className="py-8 text-center text-muted-foreground">
                        <Clock className="w-5 h-5 mx-auto mb-2 opacity-50" />
                        <p>No recent activity. Upload a dataset and start an analysis run.</p>
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </CardContent>
          {stats.recent_activity.length > 0 && (
            <CardFooterBar>
              <Button variant="outline" size="sm" className="w-full">
                <Activity className="w-3 h-3 mr-1.5" />
                View all runs
              </Button>
            </CardFooterBar>
          )}
        </Card>

        <Card>
          <CardHeader className="flex flex-row items-center justify-between pb-3">
            <CardTitle className="text-sm">Quick Actions</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            <QuickActionRow icon={<Play className="w-4 h-4" />} label="Start New Analysis" />
            <QuickActionRow icon={<Upload className="w-4 h-4" />} label="Upload Dataset" />
            <QuickActionRow icon={<ShieldAlert className="w-4 h-4" />} label="Review Anomalies" />
          </CardContent>
        </Card>
      </div>
    </div>
  )
}

function StatCardWithTrend({
  title,
  value,
  icon,
  color = 'bg-blue-50 text-blue-600 border-blue-100',
  trend,
  trendUp,
}: {
  title: string
  value: number | string
  icon: React.ReactNode
  color?: string
  trend?: string
  trendUp?: boolean
}) {
  return (
    <Card>
      <CardContent className="p-5">
        <div className="flex items-center justify-between">
          <div>
            <p className="text-xs font-medium text-muted-foreground uppercase tracking-wider mb-1">
              {title}
            </p>
            <p className="text-2xl font-bold text-foreground">{value}</p>
            {trend && (
              <p className="text-xs font-medium mt-1 flex items-center gap-1">
                {trendUp ? <TrendingUp className="w-3 h-3" /> : <TrendingDownIcon className="w-3 h-3" />}
                {trend}
              </p>
            )}
          </div>
          <div className={`w-10 h-10 rounded-lg flex items-center justify-center ${color}`}>
            {icon}
          </div>
        </div>
      </CardContent>
    </Card>
  )
}

function TrendingDownIcon({ className }: { className?: string }) {
  return (
    <svg
      xmlns="http://www.w3.org/2000/svg"
      width="16"
      height="16"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
      className={className}
    >
      <path d="m9 6 6 6-6 6" />
    </svg>
  )
}

function CardFooterBar({ children }: { children: React.ReactNode }) {
  return <div className="pt-4 pb-6">{children}</div>
}

function QuickActionRow({ icon, label }: { icon: React.ReactNode; label: string }) {
  return (
    <Button
      className="w-full flex items-center justify-between text-left bg-blue-600 text-white hover:bg-blue-700 shadow-sm shadow-blue-500/20"
    >
      <span className="flex items-center gap-2">{icon} {label}</span>
      <ChevronRightSvg />
    </Button>
  )
}

function ChevronRightSvg() {
  return (
    <svg
      xmlns="http://www.w3.org/2000/svg"
      width="16"
      height="16"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
      className="w-4 h-4 opacity-50"
    >
      <path d="m9 18 6-6-6-6" />
    </svg>
  )
}
