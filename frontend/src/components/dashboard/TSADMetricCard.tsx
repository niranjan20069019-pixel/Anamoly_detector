import { cn } from '@/lib/utils'

interface TSADMetricCardProps {
  title: string
  value: string | number
  unit?: string
  icon: React.ReactNode
  color?: string
  trend?: string
  trendUp?: boolean
  sparkline?: number[]
  status?: 'normal' | 'warning' | 'critical' | 'unknown'
}

export function TSADMetricCard({
  title,
  value,
  unit,
  icon: Icon,
  color = 'bg-electric/10 border-electric/30 text-electric',
  trend,
  trendUp,
  sparkline,
  status = 'unknown',
}: TSADMetricCardProps) {
  const statusConfig: Record<string, string> = {
    normal: 'text-success border-success/30 bg-success/10',
    warning: 'text-warning border-warning/30 bg-warning/10',
    critical: 'text-destructive border-destructive/30 bg-destructive/10',
    unknown: 'text-muted-foreground border-border bg-secondary',
  }

  const iconColor = color.includes('electric')
    ? 'bg-electric/10 border-electric/30 text-electric'
    : color.includes('success')
      ? 'bg-success/10 border-success/30 text-success'
      : color.includes('warning')
        ? 'bg-warning/10 border-warning/30 text-warning'
        : color.includes('destructive')
          ? 'bg-destructive/10 border-destructive/30 text-destructive'
          : 'bg-secondary text-muted-foreground border-border'

  return (
    <div className={cn(
      'rounded-xl border p-4 bg-card text-foreground',
      statusConfig[status],
    )}>
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <div className={`w-8 h-8 rounded-sm flex items-center justify-center shrink-0 ${iconColor}`}>
            {Icon}
          </div>
          <p className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
            {title}
          </p>
        </div>
        <span className={cn(
          'rounded-sm border px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wider whitespace-nowrap',
          statusConfig[status],
        )}>
          {status}
        </span>
      </div>
      <p className="mt-2 text-2xl font-bold tabular-nums text-foreground">
        {value}{unit ? <span className="ml-1 text-base font-medium text-muted-foreground">{unit}</span> : null}
      </p>
      {trend && (
        <p className="text-xs font-medium mt-1 flex items-center gap-1">
          {trendUp ? (
            <span className="text-success">▲ {trend}</span>
          ) : (
            <span className="text-destructive">▼ {trend}</span>
          )}
        </p>
      )}
      {sparkline && sparkline.length > 0 && (
        <div className="mt-3 h-8 w-full">
          <TSADMiniSparkline data={sparkline} color={color.includes('electric') ? '#3b82f6' : '#22d3ee'} />
        </div>
      )}
    </div>
  )
}

function TSADMiniSparkline({ data, color }: { data: number[]; color: string }) {
  const max = Math.max(...data)
  const min = Math.min(...data)
  const range = max - min || 1
  const points = data.map((v, i) => {
    const x = (i / (data.length - 1)) * 100
    const y = 100 - ((v - min) / range) * 100
    return `${x},${y}`
  }).join(' ')

  return (
    <svg className="w-full h-full" viewBox="0 0 100 100" preserveAspectRatio="none">
      <polyline
        fill="none"
        stroke={color}
        strokeWidth="1.5"
        points={points}
      />
    </svg>
  )
}
