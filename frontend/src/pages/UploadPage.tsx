import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { FileText, Play, ArrowRight } from 'lucide-react'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { FileUpload } from '@/components/upload/FileUpload'
import { toast } from '@/hooks/use-toast'

export function UploadPage() {
  const navigate = useNavigate()
  const [success, setSuccess] = useState(false)

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">Upload Dataset</h1>
          <p className="text-muted-foreground">
            Upload a CSV file containing time-series data for anomaly detection.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Button variant="outline" onClick={() => navigate('/')}>
            <ArrowRight className="w-4 h-4 mr-1.5" /> Back to Dashboard
          </Button>
        </div>
      </div>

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
                setSuccess(true)
                toast({
                  description: `Dataset "${dataset.filename}" uploaded and validated.`,
                })
              }}
            />
          </CardContent>
        </Card>
      </div>

      {success && (
        <Card className="border-emerald-200 bg-emerald-50/50">
          <CardContent className="p-6 flex items-center gap-3">
            <div className="w-10 h-10 rounded-full bg-emerald-100 flex items-center justify-center text-emerald-600">
              <Play className="w-5 h-5" />
            </div>
            <div>
              <h3 className="font-semibold text-foreground">Dataset uploaded successfully!</h3>
              <p className="text-sm text-muted-foreground">
                Your dataset is ready. Start an analysis run to detect anomalies.
              </p>
            </div>
            <Button
              onClick={() => navigate('/analysis')}
              className="ml-auto"
            >
              Go to Analysis <ArrowRight className="w-4 h-4 ml-1" />
            </Button>
          </CardContent>
        </Card>
      )}
    </div>
  )
}
