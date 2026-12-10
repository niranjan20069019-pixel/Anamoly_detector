import { useEffect, useState } from 'react'
import { PlusCircle } from 'lucide-react'
import { api } from '@/services/api'
import { CardContent, CardHeader, CardTitle } from '@/components/ui'
import { Bot, Play, CircuitBoard } from 'lucide-react'
import type { ModelVersionSummary } from '@/types'

// Model registry page — leaves empty integration slots for future model management
// TODO: Add model upload, training configuration, and model comparison UI here
// TODO: Integrate with POST /api/models endpoint when model registration API is added

// ============================================================================
// MODEL INTEGRATION PLACEHOLDER
// ============================================================================
// The following section is intentionally left empty for future model integration:
//
// 1. Model Training UI:
//    - Form to configure hyperparameters (window_size, hidden_size, epochs, etc.)
//    - Dataset selection for training
//    - Training job submission with progress tracking
//
// 2. Model Upload:
//    - Drag-and-drop for .pt (PyTorch) and .joblib (scikit-learn) artifacts
//    - Metadata entry (algorithm, feature schema, threshold)
//    - Validation against backend model registration endpoint
//
// 3. Model Comparison:
//    - Side-by-side metrics comparison (precision, recall, F1, threshold)
//    - A/B testing between model versions on the same dataset
//    - Visualization of reconstruction error distributions
//
// 4. Model Deployment:
//    - Activate/deactivate model versions
//    - Set default model for new analysis runs
//    - Model rollback capability
//
// These features will connect to future backend endpoints:
//   POST   /api/models/train
//   POST   /api/models/upload
//   PUT    /api/models/{id}/activate
//   DELETE /api/models/{id}
// ============================================================================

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
        <div className="w-8 h-8 border-4 border-purple-200 border-t-purple-600 rounded-full animate-spin" />
      </div>
    )
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-gray-900">Model Registry</h1>
          <p className="text-gray-500">Manage trained anomaly detection models.</p>
        </div>
        <div className="w-full md:w-auto flex justify-end">
          <button className="px-4 py-2 border border-dashed border-gray-300 rounded-lg text-gray-500 hover:text-gray-700 hover:border-gray-400 transition-colors disabled:opacity-50 disabled:cursor-not-allowed" disabled>
            <PlusCircle className="w-4 h-4 mr-2" />
            Coming Soon
          </button>
        </div>
      </div>

      <div className="bg-white rounded-xl border border-gray-200 p-6">
        <CardHeader>
          <CardTitle>Registered Models</CardTitle>
        </CardHeader>
        <CardContent>
          {models.length === 0 ? (
            <div className="text-center py-12">
              <Bot className="w-16 h-16 text-gray-300 mx-auto mb-4" />
              <h3 className="font-semibold text-gray-900 mb-2">
                No models registered yet
              </h3>
              <p className="text-gray-500 mb-6">
                Train your first model from the Analysis page, or upload a saved
                model artifact here when model registration is enabled.
              </p>
              <div className="flex justify-center gap-3">
                <button
                  onClick={() => {}}
                  className="px-4 py-2 bg-white border border-gray-300 rounded-lg text-gray-700 hover:bg-gray-50 disabled:opacity-50 disabled:cursor-not-allowed"
                  disabled
                >
                  <Play className="w-4 h-4 mr-2" />
                  Train New Model
                </button>
                <button
                  className="px-4 py-2 bg-white border border-gray-300 rounded-lg text-gray-700 hover:bg-gray-50 disabled:opacity-50 disabled:cursor-not-allowed"
                  disabled
                >
                  <CircuitBoard className="w-4 h-4 mr-2" />
                  Upload Artifact
                </button>
              </div>
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse">
                <thead>
                  <tr className="border-b border-gray-200">
                    <th className="pb-3 text-left text-xs font-medium text-gray-500">Name</th>
                    <th className="pb-3 text-left text-xs font-medium text-gray-500">Algorithm</th>
                    <th className="pb-3 text-left text-xs font-medium text-gray-500">Features</th>
                    <th className="pb-3 text-left text-xs font-medium text-gray-500">Window Size</th>
                    <th className="pb-3 text-left text-xs font-medium text-gray-500">Threshold</th>
                    <th className="pb-3 text-left text-xs font-medium text-gray-500">Created</th>
                  </tr>
                </thead>
                <tbody>
                  {models.map((m) => (
                    <tr key={m.id} className="border-b border-gray-100 hover:bg-gray-50 transition-colors">
                      <td className="py-3 text-sm text-gray-900 font-medium">{m.model_name}</td>
                      <td className="py-3 text-sm text-gray-600 capitalize">{m.algorithm}</td>
                      <td className="py-3 text-sm text-gray-600">{m.feature_schema.join(', ')}</td>
                      <td className="py-3 text-sm text-gray-600">{m.window_size?.toString() ?? '—'}</td>
                      <td className="py-3 text-sm font-mono text-gray-600">{m.threshold?.toFixed?.(4) ?? '—'}</td>
                      <td className="py-3 text-sm text-gray-500">{new Date(m.created_at).toLocaleDateString()}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </CardContent>
      </div>
    </div>
  )
}
