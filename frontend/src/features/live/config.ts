import type { NumericKey, RuleKey, Sample } from './types'

export interface Series { key: NumericKey; label: string; color: string }
export type MetricId = 'cpu' | 'memory' | 'disk' | 'network' | 'temperature'

export const METRICS: Record<MetricId, { label: string; unit: string; percent: boolean; series: Series[] }> = {
  cpu: { label: 'CPU utilization', unit: '%', percent: true, series: [{ key: 'cpu_percent', label: 'CPU', color: '#3b82f6' }] },
  memory: { label: 'Memory utilization', unit: '%', percent: true, series: [{ key: 'memory_percent', label: 'Memory', color: '#a78bfa' }] },
  disk: {
    label: 'Disk activity', unit: 'MB/s', percent: false,
    series: [
      { key: 'disk_read_mbps', label: 'Disk read', color: '#22d3ee' },
      { key: 'disk_write_mbps', label: 'Disk write', color: '#cbd5e1' },
    ],
  },
  network: {
    label: 'Network throughput', unit: 'MB/s', percent: false,
    series: [
      { key: 'net_down_mbps', label: 'Download', color: '#2dd4bf' },
      { key: 'net_up_mbps', label: 'Upload', color: '#f472b6' },
    ],
  },
  temperature: { label: 'CPU temperature', unit: '°C', percent: false, series: [{ key: 'temperature_c', label: 'Temperature', color: '#fb923c' }] },
}

/** Fixed limits for live alerts. Unrelated to the ML models' thresholds. */
export const RULES: Record<RuleKey, { metric: MetricId; label: string; unit: string; warning: number; critical: number }> = {
  cpu_percent: { metric: 'cpu', label: 'CPU utilization', unit: '%', warning: 75, critical: 90 },
  memory_percent: { metric: 'memory', label: 'Memory utilization', unit: '%', warning: 80, critical: 92 },
  temperature_c: { metric: 'temperature', label: 'CPU temperature', unit: '°C', warning: 80, critical: 90 },
}

export const HOLD_SAMPLES = 3
export const CLEAR_MARGIN = 5
export const GAP_MS = 3000

export const fmt = (v: number | null | undefined, unit: string) =>
  v == null ? '—' : unit === 'MB/s' ? v.toFixed(v < 10 ? 2 : 1) : v.toFixed(1)

export const clock = (t: number) => new Date(t).toLocaleTimeString([], { hour12: false })

/** Insert an empty point where samples are missing, so lines break instead of bridging. */
export function withGaps(samples: Sample[]): Array<Partial<Sample> & { t: number }> {
  return samples.flatMap((s, i) =>
    i > 0 && s.t - samples[i - 1].t > GAP_MS ? [{ t: samples[i - 1].t + 1 }, s] : [s],
  )
}

/** n-th item from the end (the project targets ES2020, which lacks Array.at). */
export const last = <T,>(items: T[], n = 1): T | undefined => items[items.length - n]
