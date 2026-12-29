# TSAD Frontend Redesign — Implementation Plan

## Project Overview
Redesign the TSAD (Time Series Anomaly Detector) frontend into a premium industrial AI analytics platform matching the "Live Industrial Health Monitor" reference image. Dark navy/black palette with electric blue highlights. All pages must share the same design language. No purple, no glassmorphism, no generic AI templates. Functional integration with existing backend APIs preserved.

---

## Step 1 & 2: Repository Inspection & Reference Study (COMPLETED)

### Existing Frontend Structure
- **Framework**: React 18 + TypeScript + Vite + Tailwind CSS
- **UI Library**: shadcn/ui primitives (Card, Button, Badge, Input, Separator, Skeleton, Toaster)
- **Charts**: recharts
- **State**: Zustand-like external store (live monitor), React hooks (use-polling, use-toast)
- **Routing**: react-router-dom
- **HTTP**: axios with `/api` proxy to `http://localhost:8000`

### Existing Pages
| Page | File | Function |
|------|------|----------|
| Home/Landing | `src/pages/LandingPage.tsx` | Hero, features bento, quick actions, model reference |
| Dashboard | `src/pages/DashboardPage.tsx` | Stats cards, anomaly distribution pie, runs bar, recent activity table |
| Upload | `src/pages/UploadPage.tsx` | CSV drag-drop upload, pipeline steps, auto-analysis |
| Analysis | `src/pages/AnalysisPage.tsx` | Start analysis, run status polling, results summary, download reports |
| Anomalies | `src/pages/AnomaliesPage.tsx` | Paginated anomaly list, filtering, summary stats |
| Charts | `src/pages/ChartPage.tsx` | Sensor time-series visualization, anomaly overlays, score charts, export |
| Models | `src/pages/ModelsPage.tsx` | Model status registry, metrics, trained versions |
| Live Monitor | `src/pages/LiveMonitorPage.tsx` | Real-time telemetry, alerts, timeline, process table |

### Existing Layout Components
- `src/components/layout/AppLayout.tsx` — Shell with Navbar + Sidebar + main content
- `src/components/layout/Sidebar.tsx` — Collapsible mobile sidebar
- `src/components/layout/Navbar.tsx` — Top header with nav, status, notifications

### Existing Live Monitor Features
- `src/features/live/store.ts` — Telemetry polling, alert rules, event logging
- `src/features/live/panels.tsx` — MonitorHeader, SummaryCards, ResourceTrends, AlertPanel, ActivityTimeline, ProcessTable
- `src/features/live/TelemetryChart.tsx` — Real-time chart with zoom/pan/pause
- `src/features/live/EventDrawer.tsx` — Alert detail drawer
- `src/features/live/config.ts` — Metric definitions, alert rules, formatters
- `src/features/live/types.ts` — Telemetry, Sample, Alert, TimelineEvent types

### Existing UI Components
- `src/components/ui/button.tsx`, `card.tsx`, `badge.tsx`, `input.tsx`, `separator.tsx`, `skeleton.tsx`, `toaster.tsx`
- `src/components/upload/FileUpload.tsx`
- `src/components/ui/ink-orbit-features.tsx` (landing features bento)

### Existing Backend APIs (integrated)
- `GET /health`, `GET /telemetry`
- `POST /datasets/upload`, `GET /datasets`, `GET /datasets/:id/{preview,inspect}`
- `POST /analysis/start`, `GET /analysis`, `GET /analysis/:id`, `GET /analysis/:id/status`, `GET /analysis/:id/forecast`
- `GET /anomalies?run_id=`
- `GET /models`, `GET /models/:id`, `GET /models/status`, `GET /models/metrics`
- `GET /dashboard/stats`
- `GET /reports/:run_id/anomalies`, `GET /reports/:run_id/summary`, `GET /reports/:run_id/models`
- `GET /explanation/:run_id`, `GET /reports/:run_id/incident-report`

---

## Step 3: TSAD Design System

### Color Palette (HSL)
| Token | HSL | Hex | Usage |
|-------|-----|-----|-------|
| `--background` | 222 84% 3% | #050810 | Main page background |
| `--sidebar` | 221 52% 7% | #071020 | Sidebar background |
| `--panel` | 222 84% 9% | #0B1220 | Panel/card container |
| `--card` | 221 39% 11% | #101A2B | Elevated card |
| `--border` | 217 30% 19% | #1E3352 | Card borders, dividers |
| `--primary` | 213 94% 60% | #2563EB | Primary brand blue |
| `--ring` | 213 94% 60% | #2563EB | Focus rings |
| `--muted-foreground` | 215 20% 65% | #94A3B8 | Secondary text |
| `--foreground` | 210 40% 98% | #F1F5F9 | Primary text |
| `--success` | 142 71% 45% | #22C55E | Normal status |
| `--warning` | 38 92% 50% | #F59E0B | Warning status |
| `--destructive` | 0 62.8% 30.6% | #EF4444 | Critical status |
| `--cyan` | 189 91% 56% | #22D3EE | Cyan accent |

### Typography
- Primary: System UI / Inter (clean, industrial)
- Mono: JetBrains Mono / SF Mono (for values, timestamps, scores)
- Headings: `tracking-tight`, font-semibold to bold
- Body: `text-sm` to `text-base`, leading-relaxed

### Spacing
- Cards: `p-4` to `p-6`, rounded-xl (`--radius: 0.5rem`)
- Borders: 1px `border-border`
- Shadows: `shadow-sm` only (subtle)
- Gaps: `gap-4` to `gap-6` between sections

### Component Specifications
- **MetricCard**: Dark card, metric name (text-xs muted), value (text-2xl font-bold), sparkline (h-8), trend indicator, status pill
- **AlertCard**: Border-left colored (red/amber/green), severity pill, sensor name, timestamp, reading, score, inspect button
- **StatusBadge**: Pill shape, colored by severity (green/amber/red)
- **Sparkline**: Area chart, 60px height, blue fill, dark background
- **SectionHeader**: `text-xs font-semibold uppercase tracking-wider text-muted-foreground`

---

## Step 4: Page-by-Page Redesign Plan

### A. AppLayout / Shell
- Fixed top Navbar (h-14) with TSAD logo, nav links, connection status, user controls
- Fixed left Sidebar (w-64) — always visible on desktop, collapsible on mobile
- Main content: `pt-[88px]` (below navbar), `lg:ml-64` (sidebar width), dark bg
- Sidebar active state: `bg-electric text-primary-foreground` with subtle blue glow
- Bottom of sidebar: TSAD branding + version

### B. LandingPage (/)
- Keep existing structure but restyle: dark bg, electric blue accents, no purple
- Replace InkOrbitFeatures bento with industrial feature cards
- Keep hero, quick actions, model reference — restyle cards to match design system
- CTA section with electric blue background

### C. DashboardPage (/dashboard)
- 4 metric cards: Datasets, Analysis Runs, Anomalies Detected, Models
- Anomaly distribution pie chart (dark theme)
- Runs by status bar chart (dark theme)
- Recent activity table (dark rows, severity badges)
- Quick actions panel

### D. UploadPage (/upload)
- Dark drag-drop zone with electric blue border on hover
- Pipeline stepper with electric blue active state
- Dataset info card with emerald success state
- Auto-detect button (electric blue primary)

### E. AnalysisPage (/analysis/:runId)
- Run status polling with stage progress indicator
- Results summary card (total rows, anomalies, normal count, anomaly %, duration)
- **Anomaly Explanation section**: pattern, observed, abnormal, difference, statistical evidence, possible reasons, recommendations
- **Download Incident Report (.TXT)** button — prominent
- Per-model results cards

### F. AnomaliesPage (/anomalies)
- Severity filter (Critical/Warning/Low)
- Anomaly table with sensor, timestamp, score, severity badge, model
- Summary stats
- Each row clickable to view details

### G. ChartPage (/chart)
- Dataset selector, model run selector, sensor picker
- Chart type selector (sensor_line, score, timeline, etc.)
- Dark chart theme with blue grid lines
- Anomaly overlay toggle, normal range toggle
- Export PNG/CSV buttons
- Sensor statistics cards below chart

### H. ModelsPage (/models)
- Model status cards (trained/available/ensemble ready)
- Model registry table with status, artifacts found/missing
- Performance metrics table
- No fake metrics

### I. LiveMonitorPage (/live) — PRIMARY TARGET
This page must closely match the reference image:

**Header:**
- LIVE indicator (pulsing dot)
- "LIVE INDUSTRIAL HEALTH MONITOR" title
- Subtitle: real-time telemetry monitoring
- Connection status + host/platform
- Current timestamp
- Start/Stop monitoring button
- Reconnect button
- Fullscreen button

**Top Metric Cards (4):**
1. CPU Utilization — Electric Blue
2. Memory Usage — Green
3. Disk Activity — Amber
4. Network Throughput — Cyan
Each: icon, name, reading, unit, trend, sparkline, status badge

**Main Chart (center, large):**
- Real-time telemetry line chart
- Sensor selector dropdown
- Time window buttons: 30s, 1m, 5m, 15m
- Anomaly overlay toggle, normal range toggle
- Zoom in/out, pause/resume, latest jump
- Interactive tooltip
- Dark chart bg, blue grid, blue trend line, red anomaly markers

**Right Alert Panel:**
- Live alerts count
- Alert cards: critical (red), warning (amber)
- Sensor name, timestamp, reading, threshold, inspect button
- View All → anomalies link

**Bottom Sensor Overview:**
- Compact rows: CPU, Memory, Disk I/O, Network In/Out, Temperature
- Each: icon, name, reading, mini sparkline, status badge

**System Activity Timeline:**
- Vertical timeline with dots (blue/green/red)
- Event name, timestamp, description

**Industrial Digital Twin Panel:**
- SVG-based industrial plant visualization
- Dark background, blue illuminated platform
- Small industrial buildings/machines
- Blue normal-state, red abnormal-state
- Live status indicator

---

## Step 5: Reusable Components to Create

| Component | File | Purpose |
|-----------|------|---------|
| TSADMetricCard | `src/components/dashboard/TSADMetricCard.tsx` | Metric card with sparkline |
| TSDAlertCard | `src/components/dashboard/TSADAlertCard.tsx` | Severity alert card |
| TSDSectionHeader | `src/components/layout/TSADSectionHeader.tsx` | Section title styling |
| TSDSparkline | `src/components/dashboard/TSDSparkline.tsx` | Mini area chart |
| TSADStatusBadge | `src/components/layout/TSADStatusBadge.tsx` | Severity/status pill |
| TSADDigitalTwin | `src/components/dashboard/TSADDigitalTwin.tsx` | SVG industrial plant |
| TSADTable | `src/components/layout/TSADTable.tsx` | Dark table wrapper |

---

## Step 6-10: Implementation Sequence

1. Update `index.css` — exact color tokens from reference
2. Update `tailwind.config.js` — add cyan color, adjust radius
3. Create reusable components
4. Update `AppLayout.tsx` — fixed sidebar + navbar shell
5. Update `Sidebar.tsx` — premium styling, active glow
6. Update `Navbar.tsx` — compact header, connection status
7. Redesign each page in order: Landing → Dashboard → Upload → Analysis → Anomalies → Charts → Models → Live Monitor
8. Add Digital Twin panel to Live Monitor
9. Wire all pages to existing backend APIs (no fake data)
10. TypeScript compile + test navigation

---

## Step 11-17: Testing & Polish

- Verify TypeScript compiles with `npx tsc --noEmit`
- Test all navigation items
- Test chart rendering with real data
- Test live monitor telemetry polling
- Verify responsive behavior on tablet/mobile
- Compare Live Monitor against reference image
- Polish spacing, typography, borders

---

## Constraints (STRICT)
- **No purple/violet gradients** anywhere
- **No glassmorphism** or excessive blur
- **No oversized rounded cards** — use rounded-xl max
- **No generic AI landing page** designs
- **No fake data** — all metrics from real backend APIs
- **No ML/backend changes** — frontend only
- **No separate demo** — integrate into existing repo