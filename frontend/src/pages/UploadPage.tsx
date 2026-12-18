import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { FileText, ArrowRight, Zap, CheckCircle2 } from 'lucide-react'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { FileUpload } from '@/components/upload/FileUpload'
import { api } from '@/services/api'
import { toast } from '@/hooks/use-toast'

// Pipeline step display
const PIPELINE_STEPS = [
  { id: 'upload', label: 'Upload CSV' },
  { id: 'validate', label: 'Validate dataset' },
  { id: 'profile', label: 'Analyse characteristics' },
  { id: 'select', label: 'Select optimal model' },
  { id: 'detect', label: 'Run anomaly detection' },
  { id: 'results', label: 'Generate results' },
]

export function UploadPage() {
  const navigate = useNavigate()
  const [uploadedDataset, setUploadedDataset] = useState<any>(null)
  const [launching, setLaunching] = useState(false)

  async function handleAutoAnalysis() {
    if (!uploadedDataset) return
    setLaunching(true)
    try {
      const run = await api.startAnalysis(uploadedDataset.id, 'auto')
      toast({ description: 'Auto-analysis started. Profiling dataset and selecting best model…' })
      navigate(`/analysis/${run.id}`)
    } catch (err: any) {
      toast({ description: err.message || 'Failed to start analysis', variant: 'destructive' })
    } finally {
      setLaunching(false)
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">Upload Dataset</h1>
          <p className="text-muted-foreground">
            Upload a CSV file — the system will automatically profile it and select the best model.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Button variant="outline" onClick={() => navigate('/')}>
            <ArrowRight className="w-4 h-4 mr-1.5" /> Back to Dashboard
          </Button>
        </div>
      </div>

      {/* Pipeline overview */}
      <Card className="bg-gradient-to-r from-indigo-50 to-blue-50 border-indigo-200">
        <CardContent className="p-4">
          <div className="flex items-center gap-2 mb-3">
            <Zap className="w-4 h-4 text-indigo-600" />
            <span className="text-sm font-semibold text-indigo-800">Intelligent Processing Pipeline</span>
          </div>
          <div className="flex flex-wrap gap-2">
            {PIPELINE_STEPS.map((step, i) => (
              <div key={step.id} className="flex items-center gap-1.5">
                <div className={`px-2.5 py-1 rounded-full text-xs font-medium
                  ${uploadedDataset && i === 0 ? 'bg-emerald-100 text-emerald-700' : 'bg-white text-indigo-700 border border-indigo-200'}`}>
                  {uploadedDataset && i === 0 && <CheckCircle2 className="w-3 h-3 inline mr-1" />}
                  {step.label}
                </div>
                {i < PIPELINE_STEPS.length - 1 && (
                  <ArrowRight className="w-3 h-3 text-indigo-400" />
                )}
              </div>
            ))}
          </div>
        </CardContent>
      </Card>

      <div className="max-w-4xl">
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <FileText className="w-5 h-5 text-blue-600" />
              Select CSV File
            </CardTitle>
            <p className="text-xs text-muted-foreground mt-1">
              Supports CSV with timestamp and numeric feature columns. Max 50 MB.
            </p>
          </CardHeader>
          <CardContent>
            <FileUpload
              onSuccess={(dataset) => {
                setUploadedDataset(dataset)
                toast({
                  description: `Dataset "${dataset.filename}" uploaded (${dataset.row_count?.toLocaleString()} rows, ${dataset.feature_columns?.length} features).`,
                })
              }}
            />
          </CardContent>
        </Card>
      </div>

      {uploadedDataset && (
        <Card className="border-emerald-200 bg-emerald-50/50">
          <CardContent className="p-6 flex flex-col md:flex-row md:items-center gap-4">
            <div className="w-10 h-10 rounded-full bg-emerald-100 flex items-center justify-center text-emerald-600 shrink-0">
              <CheckCircle2 className="w-5 h-5" />
            </div>
            <div className="flex-1">
              <h3 className="font-semibold text-foreground">Dataset uploaded successfully!</h3>
              <p className="text-sm text-muted-foreground">
                <span className="font-medium">{uploadedDataset.filename}</span>
                {' '}&mdash; {uploadedDataset.row_count?.toLocaleString()} rows,{' '}
                {uploadedDataset.feature_columns?.length} features.
              </p>
            </div>
            <div className="flex gap-3 md:ml-auto shrink-0">
              <Button
                onClick={handleAutoAnalysis}
                disabled={launching}
                className="bg-indigo-600 text-white hover:bg-indigo-700"
              >
                {launching ? (
                  <>
                    <div className="w-4 h-4 border-2 border-white/50 border-t-transparent rounded-full animate-spin mr-2" />
                    Starting…
                  </>
                ) : (
                  <>
                    <Zap className="w-4 h-4 mr-1.5" />
                    Auto-Detect Anomalies
                  </>
                )}
              </Button>
              <Button
                variant="outline"
                onClick={() => navigate('/analysis')}
              >
                Go to Analysis <ArrowRight className="w-4 h-4 ml-1" />
              </Button>
            </div>
          </CardContent>
        </Card>
      )}
    </div>
  )
}
