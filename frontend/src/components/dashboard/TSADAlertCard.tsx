import { cn } from '@/lib/utils'
import { ArrowRight } from 'lucide-react'

interface TSADAlertCardProps {
  severity: 'critical' | 'warning' | 'normal'
  sensor: string
  timestamp: string
  value: string
  score?: number
  description?: string
  onInspect?: () => void
}

const SEVERITY_CONFIG: Record<string, { color: string; bg: string; border: string }> = {
  critical: { color: 'text-destructive', bg: 'bg-destructive/10', border: 'border-destructive/30' },
  warning: { color: 'text-warning', bg: 'bg-warning/10', border: 'border-warning/30' },
  normal: { color: 'text-success', bg: 'bg-success/10', border: 'border-success/30' },
}

export function TSADAlertCard({
  severity,
  sensor,
  timestamp,
  value,
  score,
  description,
  onInspect,
}: TSADAlertCardProps) {
  const config = SEVERITY_CONFIG[severity]

  return (
    <div className={cn(
      'rounded-xl border p-4 bg-card text-foreground',
      config.border,
      config.bg,
    )}>
      <div className="flex items-start justify-between gap-3">
        <div className="flex-1 min-w-0">
          <div className="flex items-center gap-2 mb-2">
            <span className={cn(
              'rounded-sm border px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wider whitespace-nowrap',
              config.color,
              config.bg.replace('/10', '/20'),
              config.border.replace('/30', '/40'),
            )}>
              {severity.toUpperCase()}
            </span>
            <span className="text-[10px] text-muted-foreground font-mono">
              {new Date(timestamp).toLocaleTimeString([], { hour12: false })}
            </span>
          </div>
          <p className="text-sm font-medium text-foreground truncate">{sensor}</p>
          <p className="text-lg font-bold tabular-nums text-foreground mt-0.5">
            {value}
          </p>
          {score != null && (
            <p className="text-xs text-muted-foreground mt-1 font-mono">
              Anomaly score: {score.toFixed(3)}
            </p>
          )}
          {description && (
            <p className="text-xs text-muted-foreground mt-1.5 leading-relaxed line-clamp-2">
              {description}
            </p>
          )}
        </div>
        {onInspect && (
          <button
            onClick={onInspect}
            className="p-2 text-muted-foreground hover:text-foreground hover:bg-secondary rounded-sm transition-colors"
            aria-label="Inspect anomaly"
          >
            <ArrowRight className="w-4 h-4 opacity-50" />
          </button>
        )}
      </div>
    </div>
  )
}

interface TSADSectionHeaderProps {
  title: string
  subtitle?: string
  icon?: React.ReactNode
  actions?: React.ReactNode
}

export function TSADSectionHeader({
  title,
  subtitle,
  icon: Icon,
  actions,
}: TSADSectionHeaderProps) {
  return (
    <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
      <div className="flex items-center gap-2">
        {Icon}
        <div>
          <h2 className="text-xl font-bold tracking-tight text-foreground">{title}</h2>
          {subtitle && <p className="text-xs text-muted-foreground">{subtitle}</p>}
        </div>
      </div>
      {actions && <div className="ml-auto flex items-center gap-2">{actions}</div>}
    </div>
  )
}

interface TSADStatusBadgeProps {
  status: string
}

export function TSADStatusBadge({ status }: TSADStatusBadgeProps) {
  const s = String(status).toUpperCase()
  const config: Record<string, string> = {
    CRITICAL: 'text-destructive border-destructive/30 bg-destructive/10',
    WARNING: 'text-warning border-warning/30 bg-warning/10',
    NORMAL: 'text-success border-success/30 bg-success/10',
    COMPLETED: 'text-success border-success/30 bg-success/10',
    RUNNING: 'text-electric border-electric/30 bg-electric/10',
    PENDING: 'text-warning border-warning/30 bg-warning/10',
    FAILED: 'text-destructive border-destructive/30 bg-destructive/10',
    IDLE: 'text-muted-foreground border-border bg-secondary',
    STOPPED: 'text-muted-foreground border-border bg-secondary',
    CONNECTING: 'text-warning border-warning/30 bg-warning/10',
    RECONNECTING: 'text-warning border-warning/30 bg-warning/10',
    LIVE: 'text-success border-success/30 bg-success/10',
  }

  return (
    <span className={cn(
      'rounded-sm border px-2.5 py-0.5 text-[10px] font-semibold uppercase tracking-wider whitespace-nowrap',
      config[s] || config.IDLE,
    )}>
      {s}
    </span>
  )
}
