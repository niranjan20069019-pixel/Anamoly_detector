import { Power, Wifi, AlertTriangle } from 'lucide-react'

interface TSADDigitalTwinProps {
  anomalyCount: number
  criticalCount: number
  warningCount: number
  status: 'normal' | 'warning' | 'critical'
}

export function TSADDigitalTwin({
  anomalyCount,
  criticalCount,
  warningCount,
  status = 'normal',
}: TSADDigitalTwinProps) {

  const statusColor = status === 'critical' ? '#ef4444' : status === 'warning' ? '#f59e0b' : '#22d3ee'

  return (
    <div className="rounded-xl border border-border bg-card p-6">
      <div className="flex items-center justify-between mb-4">
        <h2 className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
          Industrial Digital Twin
        </h2>
        <div className="flex items-center gap-2">
          <div className={`w-2 h-2 rounded-full ${status === 'normal' ? 'bg-success animate-pulse' : status === 'warning' ? 'bg-warning' : 'bg-destructive'}`} />
          <span className="text-[10px] font-semibold text-muted-foreground uppercase">
            {status.toUpperCase()}
          </span>
        </div>
      </div>

      <div className="relative h-64 w-full flex items-end justify-center gap-2 overflow-hidden">
        {/* Ground platform */}
        <rect
          x="0" y="480" width="100%" height="120"
          fill="#0f172a"
          stroke="#1e293b"
        />

        {/* Plant buildings */}
        <svg
          width="100%"
          height="100%"
          viewBox="0 0 1000 600"
          className="absolute inset-0"
          preserveAspectRatio="none"
        >
          <defs>
            <filter id="glow" x="-50%" y="-50%" width="200%" height="200%">
              <feGaussianBlur stdDeviation="8" result="coloredBlur" />
              <feMerge>
                <feMergeNode in="coloredBlur" />
                <feMergeNode in="SourceGraphic" />
              </feMerge>
            </filter>
          </defs>

          {/* Main factory building */}
          <g fill="#1e293b" stroke="#334155" strokeWidth="2">
            <rect x="250" y="200" width="300" height="150" />
            <rect x="330" y="120" width="140" height="80" />
            <rect x="360" y="200" width="80" height="40" />
            <rect x="440" y="200" width="80" height="40" />
            <rect x="520" y="240" width="30" height="110" />
          </g>

          {/* Cooling towers */}
          <g fill="#1e293b" stroke="#334155" strokeWidth="2">
            <rect x="100" y="350" width="60" height="100" />
            <rect x="140" y="330" width="40" height="120" />
            <rect x="800" y="340" width="50" height="110" />
            <rect x="830" y="320" width="30" height="130" />
          </g>

          {/* Pipes */}
          <g stroke="#475569" strokeWidth="4" fill="none">
            <path d="M 250 275 L 150 275 L 150 350" />
            <path d="M 550 275 L 850 275 L 850 340" />
            <path d="M 400 200 L 400 275" />
          </g>

          {/* Status lights on building */}
          <circle cx="270" cy="230" r="6" fill={statusColor} filter="url(#glow)" />
          <circle cx="300" cy="230" r="6" fill="#22d3ee" filter="url(#glow)" opacity={0.8} />
          <circle cx="330" cy="230" r="6" fill="#22d3ee" filter="url(#glow)" opacity={0.6} />
          <circle cx="530" cy="230" r="6" fill="#22d3ee" filter="url(#glow)" opacity={0.9} />

          {/* Anomaly indicator if critical */}
          {status === 'critical' && (
            <g filter="url(#glow)">
              <circle cx="400" cy="230" r="10" fill="#ef4444" className="animate-pulse" />
            </g>
          )}

          {/* Conveyor belt */}
          <path d="M 150 450 L 850 450" stroke="#334155" strokeWidth="3" fill="none" />
          <rect x="150" y="446" width="700" height="8" fill="#0f172a" />
        </svg>

        {/* Status indicators overlay */}
        <div className="absolute bottom-6 left-6 flex flex-col gap-1">
          <div className="flex items-center gap-2">
            <Power className="w-3 h-3 text-electric" />
            <span className="text-[10px] text-muted-foreground">System Online</span>
          </div>
          <div className="flex items-center gap-2">
            <Wifi className="w-3 h-3 text-electric" />
            <span className="text-[10px] text-muted-foreground">Telemetry Active</span>
          </div>
        </div>

        <div className="absolute bottom-6 right-6 flex flex-col gap-1 text-right">
          <div className="flex items-center gap-2">
            <span className={`w-2 h-2 rounded-full ${status === 'critical' ? 'bg-destructive animate-pulse' : 'bg-success'}`} />
            <span className="text-[10px] font-semibold text-foreground">{anomalyCount} Active</span>
          </div>
          <div className="flex items-center gap-2">
            {criticalCount > 0 && (
              <>
                <AlertTriangle className="w-3 h-3 text-destructive" />
                <span className="text-[10px] font-semibold text-destructive">{criticalCount} Critical</span>
              </>
            )}
          </div>
          <div className="flex items-center gap-2">
            {warningCount > 0 && (
              <>
                <span className="w-1 h-1 rounded-full bg-warning" />
                <span className="text-[10px] font-semibold text-warning">{warningCount} Warning</span>
              </>
            )}
          </div>
        </div>
      </div>

      <div className="mt-4 flex justify-between text-xs text-muted-foreground">
        <span>Plant Status: {status.toUpperCase()}</span>
        <span>Last Sync: {new Date().toLocaleTimeString([], { hour12: false })}</span>
      </div>
    </div>
  )
}
