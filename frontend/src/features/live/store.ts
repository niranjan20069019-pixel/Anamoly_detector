import { useSyncExternalStore } from 'react'
import { api } from '@/services/api'
import { toast } from '@/hooks/use-toast'
import { CLEAR_MARGIN, HOLD_SAMPLES, last, RULES } from './config'
import type { Alert, RuleKey, Sample, Severity, Status, TimelineEvent } from './types'

const POLL_MS = 1000
const HISTORY_MS = 15 * 60 * 1000

export interface LiveState {
  status: Status
  running: boolean
  history: Sample[]
  alerts: Alert[]
  events: TimelineEvent[]
  error: string | null
}

let state: LiveState = { status: 'idle', running: false, history: [], alerts: [], events: [], error: null }
const listeners = new Set<() => void>()

function set(patch: Partial<LiveState>) {
  state = { ...state, ...patch }
  listeners.forEach((l) => l())
}

const subscribe = (l: () => void) => {
  listeners.add(l)
  return () => { listeners.delete(l) }
}

export const useLive = () => useSyncExternalStore(subscribe, () => state)

let nextId = 1
function log(kind: TimelineEvent['kind'], text: string) {
  set({ events: [{ id: nextId++, t: Date.now(), kind, text }, ...state.events].slice(0, 100) })
}

// ── alert rules ─────────────────────────────────────────────────────────────
interface RuleState { active: Severity | null; up: number; down: number }
const fresh = (): RuleState => ({ active: null, up: 0, down: 0 })
let rules: Record<RuleKey, RuleState> = { cpu_percent: fresh(), memory_percent: fresh(), temperature_c: fresh() }
const rank = { warning: 1, critical: 2 }

function closeAlerts(key: RuleKey | null, t: number) {
  set({ alerts: state.alerts.map((a) => (a.endedAt === null && (key === null || a.key === key) ? { ...a, endedAt: t } : a)) })
}

function resetRules() {
  closeAlerts(null, last(state.history)?.t ?? Date.now())
  rules = { cpu_percent: fresh(), memory_percent: fresh(), temperature_c: fresh() }
}

function evaluate(sample: Sample) {
  for (const key of Object.keys(RULES) as RuleKey[]) {
    const value = sample[key]
    if (value === null) continue
    const rule = RULES[key]
    const r = rules[key]
    const level: Severity | null = value >= rule.critical ? 'critical' : value >= rule.warning ? 'warning' : null

    set({
      alerts: state.alerts.map((a) => (a.key === key && a.endedAt === null && value > a.peak ? { ...a, peak: value } : a)),
    })

    const rising = level !== null && (r.active === null || rank[level] > rank[r.active])
    r.up = rising ? r.up + 1 : 0
    const falling = r.active !== null && value < rule[r.active] - CLEAR_MARGIN
    r.down = falling ? r.down + 1 : 0

    if (rising && r.up >= HOLD_SAMPLES) {
      closeAlerts(key, sample.t)
      r.active = level
      r.up = r.down = 0
      const alert: Alert = {
        id: nextId++, key, severity: level, t: sample.t, value, peak: value,
        limit: rule[level], endedAt: null, context: state.history.slice(-60),
      }
      set({ alerts: [alert, ...state.alerts].slice(0, 50) })
      const text = `${rule.label} ${value.toFixed(1)}${rule.unit} crossed the ${level} limit of ${rule[level]}${rule.unit}`
      log(level, text)
      toast({ title: text, variant: level === 'critical' ? 'destructive' : 'default' })
    } else if (falling && r.down >= HOLD_SAMPLES) {
      closeAlerts(key, sample.t)
      r.active = null
      r.down = 0
      log('ok', `${rule.label} back below its limit`)
    }
  }
}

// ── polling loop ────────────────────────────────────────────────────────────
let generation = 0
let timer: number | undefined
let controller: AbortController | null = null

function halt() {
  generation++
  window.clearTimeout(timer)
  controller?.abort()
}

function loop() {
  halt()
  const mine = generation
  let failures = 0

  const tick = async () => {
    const started = Date.now()
    controller = new AbortController()
    try {
      const data = await api.getTelemetry(controller.signal)
      if (mine !== generation) return
      const sample: Sample = { ...data, t: Date.parse(data.timestamp) }
      if (state.status !== 'live') log('ok', failures > 1 ? 'Connection restored' : `Telemetry received from ${data.host}`)
      failures = 0
      const previous = last(state.history)
      if (!previous || sample.t > previous.t) {
        const history = [...state.history, sample].filter((s) => s.t >= sample.t - HISTORY_MS)
        set({ history, status: 'live', error: null })
        evaluate(sample)
      } else {
        set({ status: 'live', error: null })
      }
    } catch (err) {
      if (mine !== generation) return
      failures++
      if (failures === 2) {
        log('warning', 'Connection interrupted')
        resetRules()
      }
      if (failures >= 2) set({ status: 'reconnecting', error: (err as Error).message })
    }
    const wait = failures > 1 ? Math.min(1000 * 2 ** (failures - 1), 8000) : Math.max(POLL_MS - (Date.now() - started), 200)
    timer = window.setTimeout(tick, wait)
  }
  tick()
}

export const live = {
  start() {
    if (state.running) return
    set({ running: true, status: 'connecting', error: null })
    log('info', 'Monitoring started')
    loop()
  },
  stop() {
    halt()
    resetRules()
    set({ running: false, status: 'stopped', error: null })
    log('info', 'Monitoring stopped')
  },
  reconnect() {
    if (!state.running) return live.start()
    set({ status: 'connecting' })
    loop()
  },
  /** Called when the page opens. Returns the cleanup that stops all timers and requests. */
  attach() {
    if (state.status === 'idle') live.start()
    else if (state.running) {
      set({ status: 'connecting' })
      loop()
    }
    return () => {
      halt()
      // Skip the log before any telemetry (e.g. StrictMode's immediate remount).
      if (state.running && state.history.length > 0) {
        resetRules()
        log('info', 'Collection paused: left Live Monitor')
      }
    }
  },
}
