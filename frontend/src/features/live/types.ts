export interface ProcessUsage {
  pid: number
  name: string
  cpu_percent: number
  memory_percent: number
}

/** Response of GET /api/telemetry */
export interface Telemetry {
  timestamp: string
  host: string
  platform: string
  cpu_percent: number
  memory_percent: number
  memory_used_gb: number
  memory_total_gb: number
  disk_read_mbps: number | null
  disk_write_mbps: number | null
  net_up_mbps: number | null
  net_down_mbps: number | null
  temperature_c: number | null
  processes: ProcessUsage[]
}

export interface Sample extends Telemetry {
  t: number
}

export type NumericKey =
  | 'cpu_percent' | 'memory_percent' | 'disk_read_mbps' | 'disk_write_mbps'
  | 'net_up_mbps' | 'net_down_mbps' | 'temperature_c'

export type Status = 'idle' | 'connecting' | 'live' | 'reconnecting' | 'stopped'
export type Severity = 'warning' | 'critical'
export type RuleKey = 'cpu_percent' | 'memory_percent' | 'temperature_c'

export interface Alert {
  id: number
  key: RuleKey
  severity: Severity
  t: number
  value: number
  limit: number
  peak: number
  endedAt: number | null
  /** Samples leading up to the alert, kept after history rolls over. */
  context: Sample[]
}

export interface TimelineEvent {
  id: number
  t: number
  kind: 'info' | 'ok' | 'warning' | 'critical'
  text: string
}
