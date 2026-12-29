import { useNavigate } from 'react-router-dom'
import { Upload, TrendingUp, Activity, Zap, ArrowRight, ShieldAlert } from 'lucide-react'
import { Button } from '@/components/ui/button'
import InkOrbitFeatures from '@/components/ui/ink-orbit-features'

export function LandingPage() {
  const navigate = useNavigate()

  return (
    <div className="bg-background min-h-screen">
      {/* ── Hero ──────────────────────────────────────────────────────────── */}
      <section className="relative overflow-hidden bg-background px-6 py-20 md:py-32">
        {/* subtle grid */}
        <div
          className="absolute inset-0 opacity-30"
          style={{
            backgroundImage:
              'linear-gradient(hsl(var(--border)) 1px,transparent 1px), linear-gradient(90deg,hsl(var(--border)) 1px,transparent 1px)',
            backgroundSize: '40px 40px',
          }}
        />

        <div className="relative max-w-4xl mx-auto text-center space-y-8">
          <div className="inline-flex items-center gap-2 px-3 py-1.5 rounded-sm border border-electric/30 bg-electric/10 text-electric text-xs font-medium">
            <Zap className="w-3 h-3" />
            6 ML Models · Auto-Selected · Real-Time Detection
          </div>

          <h1 className="text-3xl md:text-5xl font-bold text-foreground tracking-tight leading-tight">
            Industrial Time Series
            <br />
            <span className="text-electric">Anomaly Detection</span>
          </h1>

          <p className="text-sm text-muted-foreground max-w-2xl mx-auto leading-relaxed">
            Upload any sensor CSV. TSAD profiles your data, picks the best model automatically,
            and delivers anomaly events, charts, and reports — in seconds.
          </p>

          <div className="flex flex-col sm:flex-row gap-3 justify-center">
            <Button
              onClick={() => navigate('/upload')}
              className="bg-electric text-white px-8 py-3 text-sm font-semibold shadow-sm shadow-electric/20"
            >
              <Upload className="w-4 h-4 mr-2" />
              Upload Dataset
            </Button>
            <Button
              variant="outline"
              onClick={() => navigate('/chart')}
              className="border-border text-foreground hover:bg-secondary px-8 py-3 text-sm font-semibold"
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
                <p className="text-2xl font-bold text-foreground">{value}</p>
                <p className="text-xs text-muted-foreground">{label}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* ── InkOrbit Features bento ───────────────────────────────────────── */}
      <section className="bg-panel border-t border-border px-6 py-16">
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
      </section>

      {/* ── Quick actions ─────────────────────────────────────────────────── */}
      <section className="bg-panel border-t border-border px-6 py-16">
        <div className="max-w-4xl mx-auto">
          <h2 className="text-xl font-bold tracking-tight text-center mb-10">Get Started</h2>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            {[
              {
                icon: <Upload className="w-6 h-6" />,
                title: 'Upload a CSV',
                description: 'Drag and drop any sensor CSV. TSAD validates columns, detects the timestamp, and stores it securely.',
                action: '/upload',
                label: 'Upload',
                color: 'bg-electric/10 text-electric border-electric/30',
              },
              {
                icon: <Activity className="w-6 h-6" />,
                title: 'Run Detection',
                description: 'Start an analysis run. Auto mode profiles your data and chooses the best model from 6 options.',
                action: '/analysis',
                label: 'Analyse',
                color: 'bg-electric/10 text-electric border-electric/30',
              },
              {
                icon: <TrendingUp className="w-6 h-6" />,
                title: 'Explore Charts',
                description: 'Visualise sensor time series as line, area, bar, or scatter charts with anomaly overlays.',
                action: '/chart',
                label: 'Open Charts',
                color: 'bg-electric/10 text-electric border-electric/30',
              },
            ].map(({ icon, title, description, action, label, color }) => (
              <div
                key={title}
                className="group flex flex-col gap-4 p-6 rounded-sm border border-border bg-card hover:border-electric/50 transition-colors cursor-pointer"
                onClick={() => navigate(action)}
              >
                <div className={`w-12 h-12 rounded-sm flex items-center justify-center ${color}`}>
                  {icon}
                </div>
                <div>
                  <h3 className="font-semibold text-foreground mb-1">{title}</h3>
                  <p className="text-sm text-muted-foreground leading-relaxed">{description}</p>
                </div>
                <div className="mt-auto flex items-center text-sm font-medium text-electric group-hover:gap-2 transition-all gap-1">
                  {label} <ArrowRight className="w-4 h-4" />
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* ── Model reference ───────────────────────────────────────────────── */}
      <section className="bg-background border-t border-border px-6 py-16">
        <div className="max-w-4xl mx-auto">
          <h2 className="text-xl font-bold tracking-tight text-center mb-8">
            Six Detection Algorithms
          </h2>
          <div className="grid grid-cols-2 md:grid-cols-3 gap-3">
            {[
              { name: 'Robust Z-Score', type: 'Statistical', desc: 'Median + MAD for univariate anomalies.', color: 'border-electric/30 bg-electric/5 text-electric' },
              { name: 'Isolation Forest', type: 'Unsupervised', desc: 'Tree isolation of anomalous points.', color: 'border-electric/30 bg-electric/5 text-electric' },
              { name: 'LSTM Autoencoder', type: 'Deep Learning', desc: 'Temporal reconstruction error.', color: 'border-electric/30 bg-electric/5 text-electric' },
              { name: 'USAD', type: 'Adversarial', desc: 'Dual-autoencoder adversarial detection.', color: 'border-electric/30 bg-electric/5 text-electric' },
              { name: 'Random Forest', type: 'Supervised*', desc: 'Requires labelled is_anomaly column.', color: 'border-electric/30 bg-electric/5 text-electric' },
              { name: 'LSTM Forecasting', type: 'Predictive', desc: 'Flags residuals from future predictions.', color: 'border-electric/30 bg-electric/5 text-electric' },
            ].map(({ name, type, desc, color }) => (
              <div key={name} className={`rounded-sm border p-4 ${color}`}>
                <p className="text-xs font-semibold text-muted-foreground mb-0.5">{type}</p>
                <p className="font-semibold text-foreground text-sm">{name}</p>
                <p className="text-xs text-muted-foreground mt-1 leading-relaxed">{desc}</p>
              </div>
            ))}
          </div>
          <p className="text-center text-xs text-muted-foreground mt-4">
            * Random Forest requires a labelled dataset with an <code className="font-mono bg-secondary px-1 rounded-sm">is_anomaly</code> column.
          </p>
        </div>
      </section>

      {/* ── CTA ───────────────────────────────────────────────────────────── */}
      <section className="bg-electric/10 border-t border-border px-6 py-16 text-center">
        <h2 className="text-2xl font-bold text-foreground mb-3">Ready to detect anomalies?</h2>
        <p className="text-muted-foreground mb-6 text-sm">Upload your CSV and get results in under a minute.</p>
        <div className="flex gap-3 justify-center">
          <Button
            onClick={() => navigate('/upload')}
            className="bg-electric text-white hover:bg-electric/90 font-semibold px-8"
          >
            <Upload className="w-4 h-4 mr-2" /> Upload Dataset
          </Button>
          <Button
            variant="outline"
            onClick={() => navigate('/analysis')}
            className="border-border text-foreground hover:bg-secondary font-semibold px-8"
          >
            <ShieldAlert className="w-4 h-4 mr-2" /> View Analysis
          </Button>
        </div>
      </section>
    </div>
  )
}
