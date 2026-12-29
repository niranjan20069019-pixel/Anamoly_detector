import { useNavigate } from 'react-router-dom'
import { Upload, TrendingUp, Activity, Zap, ShieldAlert, Monitor, Bot, Cpu } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Card, CardContent } from '@/components/ui/card'

export function LandingPage() {
  const navigate = useNavigate()

  return (
    <div className="bg-background min-h-screen">
      {/* ── Hero ──────────────────────────────────────────────────────────── */}
      <section className="relative overflow-hidden bg-background px-6 py-16 md:py-24">
        <div
          className="absolute inset-0 opacity-40"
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
              className="bg-electric text-white px-8 py-3 text-sm font-semibold shadow-sm shadow-electric/20 hover:bg-electric/90"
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
          <div className="grid grid-cols-3 gap-4 max-w-sm mx-auto pt-6 border-t border-border">
            {[
              { label: 'Models', value: '6' },
              { label: 'Max Upload', value: '50 MB' },
              { label: 'Algorithms', value: 'Auto' },
            ].map(({ label, value }) => (
              <div key={label} className="text-center py-2">
                <p className="text-2xl font-bold text-foreground">{value}</p>
                <p className="text-xs text-muted-foreground">{label}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* ── Feature cards ─────────────────────────────────────────────────── */}
      <section className="bg-panel border-t border-border px-6 py-16">
        <div className="max-w-4xl mx-auto">
          <div className="flex items-center justify-between mb-10">
            <div>
              <h2 className="text-xl font-bold tracking-tight text-foreground">Platform Capabilities</h2>
              <p className="text-xs text-muted-foreground mt-1">Everything you need for industrial anomaly detection</p>
            </div>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            {[
              {
                title: 'Live Pipeline Monitoring',
                description: 'Stream CSV sensor data through 6 ML models simultaneously. Watch stage-by-stage progress from profiling through detection in real time.',
                icon: <Monitor className="w-6 h-6" />,
                color: 'bg-electric/10 border-electric/30 text-electric',
              },
              {
                title: 'Automated Anomaly Reports',
                description: 'Every run generates structured JSON summaries, anomaly CSVs, and per-model metrics — plus AI-powered explanations and downloadable TXT incident reports.',
                icon: <Activity className="w-6 h-6" />,
                color: 'bg-electric/10 border-electric/30 text-electric',
              },
              {
                title: 'Six Detection Models',
                description: 'Robust Z-Score, Isolation Forest, LSTM Autoencoder, USAD, Random Forest, and LSTM Forecasting — auto-selected based on your data profile.',
                icon: <Bot className="w-6 h-6" />,
                color: 'bg-electric/10 border-electric/30 text-electric',
              },
            ].map(({ icon, title, description, color }) => (
              <Card key={title} className={`rounded-xl border p-6 hover:border-electric/50 transition-colors ${color}`}>
                <CardContent className="p-0 pt-2">
                  <div className="w-10 h-10 rounded-sm flex items-center justify-center mb-4 {color}">
                    {icon}
                  </div>
                  <h3 className="font-semibold text-foreground mb-2">{title}</h3>
                  <p className="text-sm text-muted-foreground leading-relaxed">{description}</p>
                </CardContent>
              </Card>
            ))}
          </div>
        </div>
      </section>

      {/* ── Model reference ───────────────────────────────────────────────── */}
      <section className="bg-background border-t border-border px-6 py-16">
        <div className="max-w-4xl mx-auto">
          <h2 className="text-xl font-bold tracking-tight text-center mb-8">
            Detection Algorithms
          </h2>
          <div className="grid grid-cols-2 md:grid-cols-3 gap-3">
            {[
              { name: 'Robust Z-Score', type: 'Statistical', desc: 'Median + MAD for univariate anomalies.' },
              { name: 'Isolation Forest', type: 'Unsupervised', desc: 'Tree isolation of anomalous points.' },
              { name: 'LSTM Autoencoder', type: 'Deep Learning', desc: 'Temporal reconstruction error.' },
              { name: 'USAD', type: 'Adversarial', desc: 'Dual-autoencoder adversarial detection.' },
              { name: 'Random Forest', type: 'Supervised*', desc: 'Requires labelled is_anomaly column.' },
              { name: 'LSTM Forecasting', type: 'Predictive', desc: 'Flags residuals from future predictions.' },
            ].map(({ name, type, desc }) => (
              <Card key={name} className="rounded-xl border p-4 hover:border-electric/50 transition-colors">
                <CardContent className="p-0 pt-3">
                  <div className="flex items-center justify-between mb-2">
                    <p className="text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">{type}</p>
                    <Cpu className="w-3 h-3 text-electric" />
                  </div>
                  <p className="font-semibold text-foreground text-sm">{name}</p>
                  <p className="text-xs text-muted-foreground mt-1 leading-relaxed">{desc}</p>
                </CardContent>
              </Card>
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
            className="bg-electric text-white hover:bg-electric/90 font-semibold px-8 py-3"
          >
            <Upload className="w-4 h-4 mr-2" /> Upload Dataset
          </Button>
          <Button
            variant="outline"
            onClick={() => navigate('/analysis')}
            className="border-border text-foreground hover:bg-secondary font-semibold px-8 py-3"
          >
            <ShieldAlert className="w-4 h-4 mr-2" /> View Analysis
          </Button>
        </div>
      </section>
    </div>
  )
}
