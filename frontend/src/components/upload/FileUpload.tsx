"use client"

import { useRef, useState } from 'react'
import { Upload, FileText, X } from 'lucide-react'
import { api } from '@/services/api'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Badge } from '@/components/ui/badge'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { toast } from '@/hooks/use-toast'
import { cn } from '@/lib/utils'

interface FileUploadProps {
  onSuccess?: (dataset: any) => void
}

export function FileUpload({ onSuccess }: FileUploadProps) {
  const fileInputRef = useRef<HTMLInputElement>(null)
  const [file, setFile] = useState<File | null>(null)
  const [uploading, setUploading] = useState(false)
  const [uploadProgress, setUploadProgress] = useState(0)
  const [dragActive, setDragActive] = useState(false)
  const [timestampColumn, setTimestampColumn] = useState('timestamp')
  const [featureColumns, setFeatureColumns] = useState('')

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault()
    setDragActive(true)
  }

  const handleDragLeave = (e: React.DragEvent) => {
    e.preventDefault()
    setDragActive(false)
  }

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault()
    setDragActive(false)
    const dropped = e.dataTransfer.files[0]
    if (dropped) {
      if (!dropped.name.toLowerCase().endsWith('.csv')) {
        toast({ description: 'Only CSV files are accepted.', variant: 'destructive' })
        return
      }
      // Client-side LFS pointer check — read first 100 bytes
      const reader = new FileReader()
      reader.onload = (evt) => {
        const text = (evt.target?.result as string) || ''
        if (text.startsWith('version https://git-lfs.github.com/spec/')) {
          toast({
            title: 'Git LFS pointer file detected',
            description: 'This file is a placeholder. Run "git lfs pull" in the dataset repo to download the real data, then upload that file.',
            variant: 'destructive',
          })
          return
        }
        setFile(dropped)
      }
      reader.readAsText(dropped.slice(0, 100))
    }
  }

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0]
    if (!f) return
    if (!f.name.toLowerCase().endsWith('.csv')) {
      toast({ description: 'Only CSV files are accepted.', variant: 'destructive' })
      return
    }
    // Client-side LFS pointer check — read first 100 bytes
    const reader = new FileReader()
    reader.onload = (evt) => {
      const text = (evt.target?.result as string) || ''
      if (text.startsWith('version https://git-lfs.github.com/spec/')) {
        toast({
          title: 'Git LFS pointer file detected',
          description: 'This file is a placeholder. Run "git lfs pull" in the dataset repo to download the real data, then upload that file.',
          variant: 'destructive',
        })
        return
      }
      setFile(f)
    }
    reader.readAsText(f.slice(0, 100))
  }

  const handleBrowseClick = () => {
    fileInputRef.current?.click()
  }

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!file) {
      toast({ description: 'Please select a CSV file.', variant: 'destructive' })
      return
    }
    setUploading(true)
    setUploadProgress(10)
    const features = featureColumns.split(',').map((c) => c.trim()).filter(Boolean)
    try {
      setUploadProgress(40)
      const data = await api.uploadDataset(file, timestampColumn, features.length ? features : undefined)
      setUploadProgress(100)
      toast({ description: `Dataset "${data.filename}" uploaded (${data.row_count} rows, ${data.feature_columns.length} features).` })
      onSuccess?.(data)
    } catch (err: any) {
      toast({ description: err.message || 'Upload failed.', variant: 'destructive' })
    } finally {
      setUploading(false)
      setUploadProgress(0)
    }
  }

  return (
    <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
      {/* Upload card */}
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <Upload className="w-5 h-5 text-blue-600" />
            Upload Dataset
          </CardTitle>
          <CardDescription>Drag & drop a CSV or click to browse. Max 50 MB.</CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          {/* Drop zone */}
          <div
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
            onClick={handleBrowseClick}
            className={cn(
              'flex flex-col items-center justify-center rounded-xl border-2 border-dashed p-8 text-center transition-all duration-200 cursor-pointer',
              dragActive
                ? 'border-blue-500 bg-blue-50 text-blue-600'
                : 'border-border hover:border-blue-300 hover:bg-blue-50/50'
            )}
          >
            <div className="w-12 h-12 rounded-full bg-blue-100 flex items-center justify-center mb-3 text-blue-600">
              <Upload className="w-6 h-6" />
            </div>
            <p className="text-sm font-medium text-foreground">
              {dragActive ? 'Drop your file here…' : 'Click to upload or drag and drop'}
            </p>
            <p className="text-xs text-muted-foreground mt-1">CSV files only · Max 50 MB</p>
            <input
              ref={fileInputRef}
              type="file"
              accept=".csv"
              onChange={handleFileChange}
              className="hidden"
              disabled={uploading}
            />
          </div>

          {/* Selected file */}
          {file && (
            <div className="flex items-center gap-3 px-4 py-3 bg-muted rounded-lg border border-border">
              <FileText className="w-4 h-4 text-muted-foreground shrink-0" />
              <div className="flex-1 min-w-0">
                <p className="text-sm truncate font-medium">{file.name}</p>
                <p className="text-xs text-muted-foreground">
                  {(file.size / 1024 / 1024).toFixed(2)} MB
                </p>
              </div>
              <Button size="sm" variant="outline" onClick={(e) => { e.stopPropagation(); setFile(null) }}>
                <X className="w-3 h-3 mr-1" /> Remove
              </Button>
            </div>
          )}

          {/* Upload progress */}
          {uploading && uploadProgress > 0 && (
            <div className="space-y-1">
              <div className="flex justify-between text-xs text-muted-foreground">
                <span>Uploading…</span>
                <span>{uploadProgress}%</span>
              </div>
              <div className="h-1.5 bg-muted rounded-full overflow-hidden">
                <div
                  className="h-full bg-blue-500 rounded-full transition-all duration-300"
                  style={{ width: `${uploadProgress}%` }}
                />
              </div>
            </div>
          )}

          {/* Form */}
          <form onSubmit={handleSubmit} className="space-y-4">
            <div className="grid grid-cols-1 gap-4">
              <div>
                <label className="text-xs font-medium text-muted-foreground uppercase tracking-wider mb-1 block">
                  Timestamp Column
                </label>
                <Input
                  value={timestampColumn}
                  onChange={(e) => setTimestampColumn(e.target.value)}
                  placeholder="timestamp"
                  disabled={uploading}
                />
                <p className="text-[10px] text-muted-foreground mt-1">
                  Auto-detected if blank or standard name used.
                </p>
              </div>
              <div>
                <label className="text-xs font-medium text-muted-foreground uppercase tracking-wider mb-1 block">
                  Feature Columns (optional)
                </label>
                <Input
                  value={featureColumns}
                  onChange={(e) => setFeatureColumns(e.target.value)}
                  placeholder="temperature, pressure, flow_rate"
                  disabled={uploading}
                />
                <p className="text-[10px] text-muted-foreground mt-1">
                  Comma-separated. Leave blank to auto-detect all numeric columns.
                </p>
              </div>
            </div>

            <Button
              type="submit"
              disabled={uploading || !file}
              className="w-full py-3 bg-blue-600 text-white rounded-lg font-semibold hover:bg-blue-700 disabled:opacity-50 disabled:cursor-not-allowed transition-colors flex items-center justify-center gap-2"
            >
              {uploading ? (
                <>
                  <svg className="w-4 h-4 animate-spin" fill="none" viewBox="0 0 24 24">
                    <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                    <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z" />
                  </svg>
                  Uploading…
                </>
              ) : (
                <>
                  <Upload className="w-4 h-4" />
                  Upload & Validate Dataset
                </>
              )}
            </Button>
          </form>
        </CardContent>
      </Card>

      {/* Info cards */}
      <div className="flex flex-col gap-4">
        <Card>
          <CardHeader className="pb-2">
            <CardTitle className="text-sm">Expected CSV Format</CardTitle>
          </CardHeader>
          <CardContent className="p-4 pt-0">
            <pre className="text-xs text-muted-foreground bg-muted/50 p-3 rounded overflow-x-auto font-mono">
{`timestamp,temperature,pressure,flow
2024-01-01 00:00:00,72.4,1013.2,45.1
2024-01-01 00:01:00,72.5,1013.4,44.9
2024-01-01 00:02:00,72.3,1013.1,45.3`}
            </pre>
            <div className="mt-3 flex flex-col gap-1 text-xs text-muted-foreground">
              <span>• Timestamp column required (datetime or epoch)</span>
              <span>• Numeric sensor columns required</span>
              <span>• Optional: "is_anomaly" column (0=normal, 1=anomaly) for supervised models</span>
              <span>• Supported datasets: HAI, SWaT, WADI, custom CSV</span>
              <span className="text-amber-600 font-medium mt-1">
                ⚠ If using HAI/SWaT/WADI from GitHub, run <code className="bg-muted px-1 rounded">git lfs pull</code> first to get the real files.
              </span>
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-2">
            <CardTitle className="text-sm">What Happens Next</CardTitle>
          </CardHeader>
          <CardContent className="p-4 pt-0 space-y-3">
            {[
              'Dataset validated & stored securely',
              'Columns auto-detected (timestamp, sensors, labels)',
              'Start analysis to run all 6 ML models',
              'View results in the dashboard',
            ].map((step, i) => (
              <div key={i} className="flex items-start gap-2 text-sm">
                <Badge variant="secondary" className="mt-0.5 shrink-0">{i + 1}</Badge>
                <span className="text-muted-foreground">{step}</span>
              </div>
            ))}
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-2">
            <CardTitle className="text-sm">Supported Models</CardTitle>
          </CardHeader>
          <CardContent className="p-4 pt-0">
            <div className="grid grid-cols-2 gap-2">
              {[
                { name: 'Robust Z-Score', type: 'Statistical' },
                { name: 'Isolation Forest', type: 'Unsupervised' },
                { name: 'LSTM Autoencoder', type: 'Temporal' },
                { name: 'USAD', type: 'Adversarial' },
                { name: 'Random Forest', type: 'Supervised*' },
                { name: 'LSTM Forecasting', type: 'Predictive' },
              ].map((m) => (
                <div key={m.name} className="text-xs bg-muted/50 rounded p-2">
                  <div className="font-medium text-foreground">{m.name}</div>
                  <div className="text-muted-foreground">{m.type}</div>
                </div>
              ))}
            </div>
            <p className="text-[10px] text-muted-foreground mt-2">
              * Random Forest requires a labelled dataset (is_anomaly column).
            </p>
          </CardContent>
        </Card>
      </div>
    </div>
  )
}
