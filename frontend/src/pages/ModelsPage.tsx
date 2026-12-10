import { useEffect, useState } from 'react'
import { PlusCircle, Bot, Play, Activity, Cpu } from 'lucide-react'
import { api } from '@/services/api'
import { Button } from '@/components/ui/button'
import { Card, CardContent } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import type { ModelVersionSummary } from '@/types'

const ALGO_COLORS: Record<string, string> = {
  lstm_autoencoder: 'bg-indigo-50 text-indigo-600 border-indigo-100',
  isolation_forest: 'bg-blue-50 text-blue-600 border-blue-100',
  robust_zscore: 'bg-emerald-50 text-emerald-600 border-emerald-100',
  ensemble: 'bg-violet-50 text-violet-600 border-violet-100',
  usad: 'bg-rose-50 text-rose-600 border-rose-100',
}

export function ModelsPage() {
  const [models, setModels] = useState<ModelVersionSummary[]>([])
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    api.listModels()
      .then(setModels)
      .catch(console.error)
      .finally(() => setLoading(false))
  }, [])

  if (loading) {
    return (
      <div className="flex items-center justify-center min-h-[400px]">
        <div className="w-8 h-8 border-4 border-blue-200 border-t-blue-600 rounded-full animate-spin" />
      </div>
    )
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">Model Registry</h1>
          <p className="text-muted-foreground">
            Manage trained anomaly detection models.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Button
            variant="outline"
            onClick={() => {}}
            disabled
            className="flex items-center gap-2"
          >
            <PlusCircle className="w-4 h-4" />
            Register Model
          </Button>
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
        {models.length === 0 ? (
          <div className="lg:col-span-3 bg-card border border-border rounded-xl p-12 text-center">
            <div className="w-16 h-16 rounded-full bg-muted/50 flex items-center justify-center mx-auto mb-4">
              <Bot className="w-8 h-8 text-muted-foreground" />
            </div>
            <h3 className="font-semibold text-foreground mb-2">No models registered yet</h3>
            <p className="text-sm text-muted-foreground mb-6">
              Train your first model from the Analysis page. Models appear here
              once an analysis run completes.
            </p>
            <Button
              onClick={() => {}}
              disabled
              className="bg-blue-600 text-white rounded-lg font-semibold hover:bg-blue-700 disabled:opacity-50 px-6 py-2.5"
            >
              <Play className="w-4 h-4 mr-2" />
              Train New Model
            </Button>
          </div>
        ) : (
          models.map((m) => (
            <Card key={m.id}>
              <CardContent className="p-5">
                <div className="flex items-center justify-between mb-4">
                  <div>
                    <h3 className="font-semibold text-foreground">{m.model_name}</h3>
                    <p className="text-xs text-muted-foreground">
                      {m.feature_schema.join(', ')} • {m.window_size ?? 'auto'} window
                    </p>
                  </div>
                  <Badge
                    variant={m.algorithm in ALGO_COLORS ? 'secondary' : 'outline'}
                    className={ALGO_COLORS[m.algorithm] || 'bg-gray-50 text-gray-600 border-gray-100'}
                  >
                    {m.algorithm}
                  </Badge>
                </div>
                <div className="space-y-3 mb-4">
                  <div className="flex items-center justify-between text-sm">
                    <span className="text-muted-foreground">Threshold</span>
                    <span className="font-mono text-foreground">
                      {m.threshold?.toFixed(4) ?? '—'}
                    </span>
                  </div>
                  <div className="flex items-center justify-between text-sm">
                    <span className="text-muted-foreground">Created</span>
                    <span className="text-muted-foreground font-mono text-xs">
                      {new Date(m.created_at).toLocaleDateString()}
                    </span>
                  </div>
                </div>
                <div className="grid grid-cols-2 gap-2">
                  <Button
                    variant="outline"
                    size="sm"
                    onClick={() => {}}
                    className="w-full"
                  >
                    <Activity className="w-3 h-3 mr-1.5" />
                    View Runs
                  </Button>
                  <Button
                    variant="outline"
                    size="sm"
                    onClick={() => {}}
                    className="w-full"
                  >
                    <Cpu className="w-3 h-3 mr-1.5" />
                    Compare
                  </Button>
                </div>
              </CardContent>
            </Card>
          ))
        )}
      </div>
    </div>
  )
}
