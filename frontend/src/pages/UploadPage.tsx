import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { api } from '@/services/api'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui'
import { Upload, FileText } from 'lucide-react'

interface UploadFormValues {
  file: File | null
  timestampColumn: string
  featureColumns: string
}

export function UploadPage() {
  const [values, setValues] = useState<UploadFormValues>({
    file: null,
    timestampColumn: 'timestamp',
    featureColumns: '',
  })
  const [uploading, setUploading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [success, setSuccess] = useState(false)
  const navigate = useNavigate()

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0] || null
    setValues((prev) => ({ ...prev, file }))
    setError(null)
  }

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!values.file) {
      setError('Please select a CSV file.')
      return
    }

    setUploading(true)
    setError(null)

    const featureColumns = values.featureColumns
      .split(',')
      .map((c) => c.trim())
      .filter(Boolean)

    try {
      await api.uploadDataset(
        values.file,
        values.timestampColumn,
        featureColumns.length > 0 ? featureColumns : undefined,
      )
      setSuccess(true)
      setTimeout(() => navigate('/'), 1500)
    } catch (err: any) {
      setError(err.message || 'Upload failed. Please try again.')
    } finally {
      setUploading(false)
    }
  }

  if (success) {
    return (
      <div className="flex flex-col items-center justify-center min-h-[400px] text-center">
        <div className="w-16 h-16 rounded-full bg-green-100 flex items-center justify-center mb-4">
          <Upload className="w-8 h-8 text-green-600" />
        </div>
        <h2 className="text-xl font-bold text-gray-900">Dataset uploaded successfully!</h2>
        <p className="text-gray-500 mt-2">Redirecting to dashboard...</p>
        <button
          onClick={() => navigate('/')}
          className="mt-6 px-4 py-2 bg-blue-600 text-white rounded-lg hover:bg-blue-700 transition-colors"
        >
          Go to Dashboard
        </button>
      </div>
    )
  }

  return (
    <div className="max-w-2xl mx-auto space-y-6">
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-gray-900">Upload Dataset</h1>
          <p className="text-gray-500">
            Upload a CSV file containing time-series data for anomaly detection.
          </p>
        </div>
      </div>

      <Card>
        <CardHeader>
          <CardTitle>Select CSV File</CardTitle>
        </CardHeader>
        <CardContent className="space-y-5">
          {error && (
            <div className="rounded-lg bg-red-50 p-4 border border-red-100 text-red-700 text-sm">
              {error}
            </div>
          )}

          <form onSubmit={handleSubmit} className="space-y-4">
            <div className="flex flex-col gap-2">
              <label className="text-sm font-medium text-gray-700">CSV File</label>
              <div className="flex items-center gap-4">
                <input
                  type="file"
                  accept=".csv"
                  onChange={handleFileChange}
                  className="block w-full text-sm text-gray-500 file:mr-4 file:py-2 file:px-4 file:rounded-md file:border-0 file:text-sm file:font-semibold file:bg-blue-50 file:text-blue-700 hover:file:bg-blue-100 cursor-pointer"
                />
                {values.file && (
                  <span className="text-sm text-gray-600 truncate max-w-xs">
                    {values.file.name} ({Math.round(values.file.size / 1024)} KB)
                  </span>
                )}
              </div>
              <p className="text-xs text-gray-500">
                File must be a CSV with a timestamp column and numeric feature columns. Max 50 MB.
              </p>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <div className="flex flex-col gap-2">
                <label className="text-sm font-medium text-gray-700">Timestamp Column</label>
                <input
                  type="text"
                  value={values.timestampColumn}
                  onChange={(e) => setValues({ ...values, timestampColumn: e.target.value })}
                  placeholder="timestamp"
                  className="px-3 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-blue-500 outline-none text-sm"
                />
              </div>

              <div className="flex flex-col gap-2">
                <label className="text-sm font-medium text-gray-700">Feature Columns (optional)</label>
                <input
                  type="text"
                  value={values.featureColumns}
                  onChange={(e) => setValues({ ...values, featureColumns: e.target.value })}
                  placeholder="cpu_usage, memory_usage, disk_io"
                  className="px-3 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-blue-500 outline-none text-sm"
                />
                <p className="text-xs text-gray-500">
                  Comma-separated. Leave blank to auto-detect numeric columns.
                </p>
              </div>
            </div>

            <button
              type="submit"
              disabled={uploading || !values.file}
              className="w-full px-4 py-3 bg-blue-600 text-white rounded-lg font-medium hover:bg-blue-700 disabled:bg-gray-300 disabled:cursor-not-allowed transition-colors flex items-center justify-center gap-2"
            >
              {uploading ? (
                <>
                  <svg className="w-4 h-4 animate-spin" fill="none" viewBox="0 0 24 24">
                    <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                    <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z" />
                  </svg>
                  Uploading...
                </>
              ) : (
                <>
                  <Upload className="w-4 h-4" />
                  Upload Dataset
                </>
              )}
            </button>
          </form>
        </CardContent>
      </Card>

      <div className="bg-blue-50 rounded-lg border border-blue-100 p-4">
        <h3 className="font-semibold text-blue-900 mb-2 flex items-center gap-2">
          <FileText className="w-4 h-4" />
          Expected CSV Format
        </h3>
        <pre className="text-sm text-blue-700 bg-blue-100 p-3 rounded overflow-x-auto">
          {`timestamp,cpu_usage,memory_usage,disk_io
2026-01-01 00:00:00,45.2,62.1,110.5
2026-01-01 00:01:00,44.8,61.8,112.3
...`}
        </pre>
        <p className="text-xs text-blue-600 mt-2">
          Optionally include an &quot;is_anomaly&quot; column (0=normal, 1=anomaly) for evaluation metrics.
        </p>
      </div>
    </div>
  )
}
