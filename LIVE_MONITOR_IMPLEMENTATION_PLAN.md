# Live System Health Anomaly Monitor: implementation plan

Status: the feature already existed in the repo. This plan records its design, the gaps found on 29 Dec 2026 and the fixes.

## A. Overview
`/live` shows real telemetry from the machine running the backend, beside the CSV/ML pages. Live alerts are fixed threshold rules, not ML predictions.

## B. Architecture
- Route `/live` in `App.tsx`; `AppLayout` applies the dark theme to this route only.
- `features/live/store.ts`: external store (`useSyncExternalStore`), 1 s polling, abort on leave, backoff up to 8 s, 15 min history.
- `LiveMonitorPage` composes header, summary cards, main chart + alerts, trends, timeline + processes, event drawer.
- Recharts for all charts. No new dependencies.

## C. UI design
Dark navy panels, blue accent, green/amber/red status. Big current values with sparklines, one large chart, alert rail on the right, side drawer for event details. Empty, loading, reconnecting and stopped states are labelled.

## D. Components
| Component | Parent | Responsibility / data | Interactions | Depends on |
|---|---|---|---|---|
| LiveMonitorPage | App | selected view and alert | select | store |
| MonitorHeader | Page | status, host, clock | start, stop, reconnect, full screen | store |
| SummaryCards | Page | CPU, memory, disk, network | select metric | Card, Recharts |
| TelemetryChart | Page | history, alerts | sensor, window, zoom, pan, pause, markers | Recharts |
| AlertPanel | Page | alerts | inspect | Button |
| ResourceTrends | Page | history incl. temperature | enlarge | Recharts |
| ActivityTimeline | Page | events | scroll | store |
| ProcessTable | Page | top processes | none | Card |
| EventDrawer | Page | alert, history | close, Esc | Recharts |
| Navbar | AppLayout | API health, active alert count | open monitor | store |

## E. Data contract
`GET /api/telemetry` (exists, `psutil`): timestamp, host, platform, cpu_percent, memory_percent, memory_used_gb, memory_total_gb, disk_read/write_mbps, net_up/down_mbps (MB/s, nullable), temperature_c (nullable), processes[{pid,name,cpu_percent,memory_percent}].
`GET /api/health` drives the navbar badge (10 s).

**Missing: ML scoring of live data.** Proposed, not implemented:
`POST /api/telemetry/score` with `{samples:[...]}` returning `{model, threshold, results:[{timestamp, metric, score, is_anomaly, explanation}]}`.
Until it exists the UI shows score and model as not available.

## F. Visualization
Time-series lines/areas with timestamp X axis. One unit per axis; "Compare trends" scales rates to their window peak. Gaps break the line. Markers show where a rule fired.

## G. Sequence
- [x] Inspect frontend and telemetry route
- [x] Route, navigation, store, charts, alerts, timeline, drawer (pre-existing)
- [x] Fix false "Collection paused" event on page open (React StrictMode)
- [x] Add full-screen button for the expo display
- [x] Stop near-zero disk/network noise filling sparklines
- [ ] ML scoring endpoint (backend, out of scope)

## H. Testing
Build with `npm run build`. Open `/live`, run `python scripts/cpu_load.py`, confirm alert, marker, drawer. Stop the backend to check reconnecting. Check a phone width and the other routes.

Done here: build, live telemetry, CPU alert, no overflow at 390 px, no page errors on any route. The test server ran only telemetry and health, so database-backed pages were not verified with data. Pause, zoom, drawer and recovery after reconnect were reviewed in code, not clicked through.

## I. Files
Modified: `frontend/src/features/live/store.ts`, `panels.tsx`. Added: this file. Reused: `services/api.ts`, `components/ui/*`, `scripts/cpu_load.py`, `backend/app/api/routes/telemetry.py`.
`frontend/dist` was not rebuilt in the patch.

## J. Acceptance
Real values update each second; status reflects the connection; alerts appear and end; no invented scores; timers stop on leave; other pages unchanged.
