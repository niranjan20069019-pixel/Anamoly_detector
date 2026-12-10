"use client"

import { useState } from 'react'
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
  const [file, setFile] = useState<File | null>(null)
  const [uploading, setUploading] = useState(false)
  const [dragActive, setDragActive] = useState(false)
  const [timestampColumn, setTimestampColumn] = useState('timestamp')
  const [featureColumns, setFeatureColumns] = useState('')

  const dragOver = (e: React.DragEvent) => {
    e.preventDefault()
    setDragActive(true)
  }

  const dragLeave = (e: React.DragEvent) => {
    e.preventDefault()
    setDragActive(false)
  }

  const drop = (e: React.DragEvent) => {
    e.preventDefault()
    setDragActive(false)
    const dropped = e.dataTransfer.files[0]
    if (dropped) setFile(dropped)
  }

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    setFile(e.target.files?.[0] || null)
  }

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!file) {
      toast({ description: 'Please select a CSV file.', variant: 'destructive' })
      return
    }
    setUploading(true)
    const features = featureColumns.split(',').map(c => c.trim()).filter(Boolean)
    try {
      const formData = new FormData()
      formData.append('file', file)
      formData.append('timestamp_column', timestampColumn)
      if (features.length) formData.append('feature_columns', features.join(','))
      const data = await api.uploadDataset(file, timestampColumn, features.length ? features : undefined)
      toast({ description: `Dataset "${data.filename}" uploaded successfully.` })
      onSuccess?.(data)
    } catch (err: any) {
      toast({ description: err.message || 'Upload failed.', variant: 'destructive' })
    } finally {
      setUploading(false)
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        <div>
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <Upload className="w-5 h-5 text-blue-600" />
                Upload Dataset
              </CardTitle>
              <CardDescription>
                Drag & drop a CSV or click to browse. Max 50 MB.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div
                onDragOver={dragOver}
                onDragLeave={dragLeave}
                onDrop={drop}
                className={cn(
                  'flex flex-col items-center justify-center rounded-xl border-2 border-dashed p-8 text-center transition-all duration-200',
                  dragActive
                    ? 'border-blue-500 bg-blue-50 text-blue-600'
                    : 'border-border hover:border-blue-300 hover:bg-blue-50/50'
                )}
              >
                <div className="w-12 h-12 rounded-full bg-blue-100 flex items-center justify-center mb-3 text-blue-600">
                  <Upload className="w-6 h-6" />
                </div>
                <p className="text-sm font-medium text-foreground">
                  {dragActive ? 'Drop your file here...' : 'Click to upload or drag and drop'}
                </p>
                <p className="text-xs text-muted-foreground mt-1">
                  CSV files only • Max 50 MB
                </p>
                <input
                  type="file"
                  accept=".csv"
                  onChange={handleFileChange}
                  className="sr-only"
                  disabled={uploading}
                />
              </div>

              {file && (
                <div className="flex items-center gap-3 px-4 py-3 bg-muted rounded-lg border border-border">
                  <FileText className="w-4 h-4 text-muted-foreground" />
                  <div className="flex-1 min-w-0">
                    <p className="text-sm truncate font-medium">{file.name}</p>
                    <p className="text-xs text-muted-foreground">
                      {(file.size / 1024 / 1024).toFixed(2)} MB
                    </p>
                  </div>
                  <Button size="sm" variant="outline" onClick={() => setFile(null)}>
                    <X className="w-3 h-3 mr-1" /> Remove
                  </Button>
                </div>
              )}

              <form onSubmit={handleSubmit} className="space-y-4">
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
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
                  </div>
                  <div>
                    <label className="text-xs font-medium text-muted-foreground uppercase tracking-wider mb-1 block">
                      Feature Columns (optional)
                    </label>
                    <Input
                      value={featureColumns}
                      onChange={(e) => setFeatureColumns(e.target.value)}
                      placeholder="cpu_usage, memory_usage, disk_io"
                      disabled={uploading}
                    />
                    <p className="text-[10px] text-muted-foreground mt-1">
                      Comma-separated. Leave blank to auto-detect.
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
                      Upload Dataset
                    </>
                  )}
                </Button>
              </form>
            </CardContent>
          </Card>
        </div>

        <div className="hidden md:flex flex-col gap-3 w-full max-w-md">
          <Card>
            <CardHeader>
              <CardTitle>Expected CSV Format</CardTitle>
            </CardHeader>
            <CardContent className="p-4">
              <pre className="text-xs text-muted-foreground bg-background/50 p-3 rounded overflow-x-auto font-mono">
                {`timestamp,cpu_usage,memory_usage,disk_io
2026-01-01 00:00:00,45.2,62.1,110.5
2026-01-01 00:01:00,44.8,61.8,112.3
...`}
              </pre>
              <div className="mt-3 flex items-center gap-2 text-xs">
                <span className="text-muted-foreground">
                  Optionally include an &quot;is_anomaly&quot; column (0=normal, 1=anomaly)
                </span>
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>What happens next?</CardTitle>
            </CardHeader>
            <CardContent className="p-4 space-y-3">
              <div className="flex items-start gap-2 text-sm">
                <Badge variant="secondary" className="mt-0.5">1</Badge>
                <span className="text-muted-foreground">Dataset validated &amp; stored</span>
              </div>
              <div className="flex items-start gap-2 text-sm">
                <Badge variant="secondary" className="mt-0.5">2</Badge>
                <span className="text-muted-foreground">Columns auto-detected &amp; previewed</span>
              </div>
              <div className="flex items-start gap-2 text-sm">
                <Badge variant="secondary" className="mt-0.5">3</Badge>
                <span className="text-muted-foreground">Start analysis from the Analysis page</span>
              </div>
            </CardContent>
          </Card>
        </div>
      </div>
    </div>
  )
}
