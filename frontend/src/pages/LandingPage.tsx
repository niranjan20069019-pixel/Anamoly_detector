import { useNavigate } from 'react-router-dom'
import { Upload, TrendingUp, Activity, Zap, ArrowRight, ShieldAlert } from 'lucide-react'
import { Button } from '@/components/ui/button'
import InkOrbitFeatures from '@/components/ui/ink-orbit-features'

export function LandingPage() {
  const navigate = useNavigate()

  return (
    <div className="-mx-4 md:-mx-6 lg:-mx-8 -mt-4 md:-mt-6 lg:-mt-8">
      {/* ── Hero ──────────────────────────────────────────────────────────── */}
      <section className="relative overflow-hidden bg-gradient-to-br from-slate-950 via-blue-950 to-indigo-950 px-6 py-20 md:py-32">
        {/* subtle grid */}
        <div
          className="absolute inset-0 opacity-20"
          style={{
            backgroundImage:
              'linear-gradient(rgba(255,255,255,.04) 1px,transparent 1px), linear-gradient(90deg,rgba(255,255,255,.04) 1px,transparent 1px)',
            backgroundSize: '40px 40px',
          }}
        />
        {/* glow blobs */}
        <div className="absolute top-20 left-1/4 w-72 h-72 bg-blue-500/20 rounded-full blur-3xl" />
        <div className="absolute bottom-10 right-1/4 w-96 h-96 bg-indigo-500/15 rounded-full blur-3xl" />

        <div className="relative max-w-4xl mx-auto text-center space-y-8">
          <div className="inline-flex items-center gap-2 px-3 py-1.5 rounded-full border border-blue-500/30 bg-blue-500/10 text-blue-300 text-xs font-medium">
            <Zap className="w-3 h-3" />
            6 ML Models · Auto-Selected · Real-Time Detection
          </div>

          <h1 className="text-4xl md:text-6xl font-bold text-white tracking-tight leading-tight">
            Industrial Time Series
            <br />
            <span className="text-transparent bg-clip-text bg-gradient-to-r from-blue-400 to-indigo-400">
              Anomaly Detection
            </span>
          </h1>

          <p className="text-lg text-slate-400 max-w-2xl mx-auto leading-relaxed">
            Upload any sensor CSV. TSAD profiles your data, picks the best model automatically,
            and delivers anomaly events, charts, and reports — in seconds.
          </p>

          <div className="flex flex-col sm:flex-row gap-3 justify-center">
            <Button
              onClick={() => navigate('/upload')}
              className="bg-blue-500 hover:bg-blue-400 text-white px-8 py-3 text-sm font-semibold shadow-lg shadow-blue-500/30 transition-all hover:shadow-blue-500/50"
            >
              <Upload className="w-4 h-4 mr-2" />
              Upload Dataset
            </Button>
            <Button
              variant="outline"
              onClick={() => navigate('/chart')}
              className="border-white/20 text-white hover:bg-white/10 px-8 py-3 text-sm font-semibold"
            >
              <TrendingUp className="w-4 h-4 mr-2" />
              Explore Charts
            </Button>
          </div>

          {/* mini stat strip */}
          <div className="grid grid-cols-3 gap-4 max-w-sm mx-auto pt-4">
            {[
              { label: 'Models', value: '6' },
              { label: 'Max Upload', value: '50 MB' },
              { label: 'Algorithms', value: 'Auto' },
            ].map(({ label, value }) => (
              <div key={label} className="text-center">
                <p className="text-2xl font-bold text-white">{value}</p>
                <p className="text-xs text-slate-400">{label}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* ── InkOrbit Features bento ───────────────────────────────────────── */}
      <InkOrbitFeatures
        theme="auto"
        brand="TSAD"
        tag="Platform Capabilities"
        title="Industrial *Anomaly*\nDetection at Scale"
        collaboration={{
          title: "Live Pipeline Monitoring",
          description: "Stream CSV sensor data through 6 ML models simultaneously. Watch stage-by-stage progress from profiling through detection in real time.",
        }}
        reports={{
          title: "Automated Anomaly Reports",
          description: "Every run generates structured JSON summaries, anomaly CSVs, and per-model metrics — zero manual work required.",
        }}
        integrations={{
          title: "Six Detection Models",
          description: "Robust Z-Score, Isolation Forest, LSTM Autoencoder, USAD, Random Forest, and LSTM Forecasting — auto-selected based on your data profile.",
          tools: ["Z-Score", "IsoForest", "LSTM-AE", "USAD"],
        }}
        insights={{
          title: "Predictive Sensor Forecasting",
          description: "LSTM Forecasting predicts future sensor values and flags residual deviations as anomaly candidates.",
          values: [18, 22, 20, 28, 25, 34, 31, 42, 38, 50, 55, 62],
          forecastFrom: 8,
        }}
      />

      {/* ── Quick actions ─────────────────────────────────────────────────── */}
      <section className="bg-background border-t border-border px-6 py-16">
        <div className="max-w-4xl mx-auto">
          <h2 className="text-2xl font-bold tracking-tight text-center mb-10">Get Started</h2>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            {[
              {
                icon: <Upload className="w-6 h-6" />,
                title: 'Upload a CSV',
                description: 'Drag and drop any sensor CSV. TSAD validates columns, detects the timestamp, and stores it securely.',
                action: '/upload',
                label: 'Upload',
                color: 'text-blue-500 bg-blue-50 dark:bg-blue-950/40',
              },
              {
                icon: <Activity className="w-6 h-6" />,
                title: 'Run Detection',
                description: 'Start an analysis run. Auto mode profiles your data and chooses the best model from 6 options.',
                action: '/analysis',
                label: 'Analyse',
                color: 'text-indigo-500 bg-indigo-50 dark:bg-indigo-950/40',
              },
              {
                icon: <TrendingUp className="w-6 h-6" />,
                title: 'Explore Charts',
                description: 'Visualise sensor time series as line, area, bar, or scatter charts with anomaly overlays.',
                action: '/chart',
                label: 'Open Charts',
                color: 'text-emerald-500 bg-emerald-50 dark:bg-emerald-950/40',
              },
            ].map(({ icon, title, description, action, label, color }) => (
              <div
                key={title}
                className="group flex flex-col gap-4 p-6 rounded-xl border border-border bg-card hover:border-blue-300 hover:shadow-md transition-all cursor-pointer"
                onClick={() => navigate(action)}
              >
                <div className={`w-12 h-12 rounded-xl flex items-center justify-center ${color}`}>
                  {icon}
                </div>
                <div>
                  <h3 className="font-semibold text-foreground mb-1">{title}</h3>
                  <p className="text-sm text-muted-foreground leading-relaxed">{description}</p>
                </div>
                <div className="mt-auto flex items-center text-sm font-medium text-blue-500 group-hover:gap-2 transition-all gap-1">
                  {label} <ArrowRight className="w-4 h-4" />
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* ── Model reference ───────────────────────────────────────────────── */}
      <section className="bg-muted/40 border-t border-border px-6 py-16">
        <div className="max-w-4xl mx-auto">
          <h2 className="text-xl font-bold tracking-tight text-center mb-8">
            Six Detection Algorithms
          </h2>
          <div className="grid grid-cols-2 md:grid-cols-3 gap-3">
            {[
              { name: 'Robust Z-Score', type: 'Statistical', desc: 'Median + MAD for univariate anomalies.', color: 'bg-blue-50 dark:bg-blue-950/30 border-blue-200 dark:border-blue-800' },
              { name: 'Isolation Forest', type: 'Unsupervised', desc: 'Tree isolation of anomalous points.', color: 'bg-indigo-50 dark:bg-indigo-950/30 border-indigo-200 dark:border-indigo-800' },
              { name: 'LSTM Autoencoder', type: 'Deep Learning', desc: 'Temporal reconstruction error.', color: 'bg-violet-50 dark:bg-violet-950/30 border-violet-200 dark:border-violet-800' },
              { name: 'USAD', type: 'Adversarial', desc: 'Dual-autoencoder adversarial detection.', color: 'bg-purple-50 dark:bg-purple-950/30 border-purple-200 dark:border-purple-800' },
              { name: 'Random Forest', type: 'Supervised*', desc: 'Requires labelled is_anomaly column.', color: 'bg-amber-50 dark:bg-amber-950/30 border-amber-200 dark:border-amber-800' },
              { name: 'LSTM Forecasting', type: 'Predictive', desc: 'Flags residuals from future predictions.', color: 'bg-emerald-50 dark:bg-emerald-950/30 border-emerald-200 dark:border-emerald-800' },
            ].map(({ name, type, desc, color }) => (
              <div key={name} className={`rounded-xl border p-4 ${color}`}>
                <p className="text-xs font-semibold text-muted-foreground mb-0.5">{type}</p>
                <p className="font-semibold text-foreground text-sm">{name}</p>
                <p className="text-xs text-muted-foreground mt-1 leading-relaxed">{desc}</p>
              </div>
            ))}
          </div>
          <p className="text-center text-xs text-muted-foreground mt-4">
            * Random Forest requires a labelled dataset with an <code className="font-mono bg-muted px-1 rounded">is_anomaly</code> column.
          </p>
        </div>
      </section>

      {/* ── CTA ───────────────────────────────────────────────────────────── */}
      <section className="bg-gradient-to-r from-blue-600 to-indigo-600 px-6 py-16 text-center">
        <h2 className="text-2xl font-bold text-white mb-3">Ready to detect anomalies?</h2>
        <p className="text-blue-100 mb-6 text-sm">Upload your CSV and get results in under a minute.</p>
        <div className="flex gap-3 justify-center">
          <Button
            onClick={() => navigate('/upload')}
            className="bg-white text-blue-600 hover:bg-blue-50 font-semibold px-8"
          >
            <Upload className="w-4 h-4 mr-2" /> Upload Dataset
          </Button>
          <Button
            variant="outline"
            onClick={() => navigate('/analysis')}
            className="border-white/40 text-white hover:bg-white/10 font-semibold px-8"
          >
            <ShieldAlert className="w-4 h-4 mr-2" /> View Analysis
          </Button>
        </div>
      </section>
    </div>
  )
}
