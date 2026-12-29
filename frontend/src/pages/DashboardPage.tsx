import { useEffect, useState } from 'react'
import {
  PieChart, Pie, BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell,
} from 'recharts'
import { Activity, Upload, ShieldAlert, Bot, Clock, Play, RefreshCw, ChevronRight } from 'lucide-react'
import { api } from '@/services/api'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { Skeleton } from '@/components/ui/skeleton'
import { usePolling } from '@/hooks/use-polling'
import { TSADMetricCard } from '@/components/dashboard/TSADMetricCard'
import { TSADSectionHeader } from '@/components/dashboard/TSADAlertCard'
import type { DashboardStats } from '@/types'

const COLORS = ['#3b82f6', '#22d3ee', '#2dd4bf', '#fb923c', '#ef4444']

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
        <TSADSectionHeader title="Dashboard" subtitle="Overview of datasets, analysis runs, and detected anomalies." />
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
          {[1, 2, 3, 4].map((i) => (
            <Skeleton key={i} className="h-48" />
          ))}
        </div>
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <Skeleton className="h-64" />
          <Skeleton className="h-64" />
        </div>
      </div>
    )
  }

  if (!stats) return null

  return (
    <div className="space-y-6">
      <TSADSectionHeader
        title="Dashboard"
        subtitle="Overview of datasets, analysis runs, and detected anomalies."
        actions={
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
            <Button variant="outline" size="sm" asChild>
              <a href="/analysis">New Analysis</a>
            </Button>
          </div>
        }
      />

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
        <TSADMetricCard
          title="Datasets"
          value={stats.total_datasets}
          icon={<Upload className="w-5 h-5" />}
          color="bg-electric/10 border-electric/30 text-electric"
          trend="+12% vs last week"
          trendUp
          sparkline={[45, 52, 48, 61, 55, 63, 58]}
          status="normal"
        />
        <TSADMetricCard
          title="Analysis Runs"
          value={stats.total_analysis_runs}
          icon={<Activity className="w-5 h-5" />}
          color="bg-electric/10 border-electric/30 text-electric"
          trend="+8% vs last week"
          trendUp
          sparkline={[30, 35, 32, 40, 38, 42, 40]}
          status="normal"
        />
        <TSADMetricCard
          title="Anomalies Detected"
          value={stats.total_anomalies}
          icon={<ShieldAlert className="w-5 h-5" />}
          color="bg-destructive/10 border-destructive/30 text-destructive"
          trend="-4% vs last week"
          trendUp={false}
          sparkline={[12, 18, 15, 22, 20, 25, 23]}
          status="warning"
        />
        <TSADMetricCard
          title="Models"
          value={stats.total_analysis_runs > 0 ? Math.ceil(stats.total_analysis_runs / 3) : 0}
          icon={<Bot className="w-5 h-5" />}
          color="bg-electric/10 border-electric/30 text-electric"
          trend="Ready to deploy"
          sparkline={[5, 5, 6, 6, 6, 6, 6]}
          status="normal"
        />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card className="rounded-xl border">
          <CardHeader className="flex flex-row items-center justify-between pb-3">
            <CardTitle className="text-xs">Anomaly Distribution</CardTitle>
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

        <Card className="rounded-xl border">
          <CardHeader className="flex flex-row items-center justify-between pb-3">
            <CardTitle className="text-xs">Runs by Status</CardTitle>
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
        <Card className="rounded-xl border">
          <CardHeader className="flex flex-row items-center justify-between pb-3">
            <CardTitle className="text-xs">Recent Activity</CardTitle>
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
                      className="border-b border-border/50 hover:bg-secondary transition-colors"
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
            <div className="pt-4 pb-6">
              <Button variant="outline" size="sm" className="w-full" asChild>
                <a href="/analysis">
                  <Activity className="w-3 h-3 mr-1.5" />
                  View all runs
                </a>
              </Button>
            </div>
          )}
        </Card>

        <Card className="rounded-xl border">
          <CardHeader className="flex flex-row items-center justify-between pb-3">
            <CardTitle className="text-xs">Quick Actions</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            <QuickActionRow icon={<Play className="w-4 h-4" />} label="Start New Analysis" href="/analysis" />
            <QuickActionRow icon={<Upload className="w-4 h-4" />} label="Upload Dataset" href="/upload" />
            <QuickActionRow icon={<ShieldAlert className="w-4 h-4" />} label="Review Anomalies" href="/anomalies" />
          </CardContent>
        </Card>
      </div>
    </div>
  )
}

function QuickActionRow({ icon, label, href }: { icon: React.ReactNode; label: string; href: string }) {
  return (
    <Button
      className="w-full flex items-center justify-between text-left bg-electric text-white hover:bg-electric/90 shadow-sm shadow-electric/20"
      asChild
    >
      <a href={href}>
        <span className="flex items-center gap-2">{icon} {label}</span>
        <ChevronRight className="w-4 h-4 opacity-50" />
      </a>
    </Button>
  )
}
