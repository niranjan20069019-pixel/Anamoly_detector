import axios, { AxiosInstance, AxiosError } from 'axios'
import type {
  Dataset,
  DatasetListItem,
  DatasetPreview,
  DatasetInspection,
  DatasetVisualization,
  RunVisualization,
  AnalysisRun,
  AnalysisListItem,
  AnalysisRunDetail,
  AnalysisRunCreate,
  AnomalyListResponse,
  ExplanationRunResponse,
  ModelVersion,
  ModelVersionSummary,
  ModelStatusResponse,
  ModelMetricsResponse,
  DashboardStats,
  ErrorResponse,
} from '@/types'
import type { Telemetry } from '@/features/live/types'

// Use relative path so requests flow through Vite's proxy in dev,
// and the same origin in production. Never hardcode localhost:8000.
const API_BASE_URL = '/api'

class ApiClient {
  private client: AxiosInstance

  constructor() {
    this.client = axios.create({
      baseURL: API_BASE_URL,
      headers: { 'Content-Type': 'application/json' },
    })

    this.client.interceptors.response.use(
      (response) => response,
      (error: AxiosError<ErrorResponse>) => {
        const detail = (error.response?.data as any)?.detail
        const message =
          (typeof detail === 'string' ? detail : null) ||
          (error.response?.data as any)?.message ||
          error.message ||
          'An unexpected error occurred.'
        return Promise.reject(new Error(message))
      },
    )
  }

  // --- Health ---
  async healthCheck() {
    const { data } = await this.client.get<{ status: string; service: string }>('/health')
    return data
  }

  // --- Live telemetry ---
  async getTelemetry(signal?: AbortSignal): Promise<Telemetry> {
    const { data } = await this.client.get<Telemetry>('/telemetry', { signal, timeout: 8000 })
    return data
  }

  // --- Datasets ---
  async uploadDataset(
    file: File,
    timestampColumn: string,
    featureColumns?: string[],
    onProgress?: (pct: number) => void,
  ): Promise<Dataset> {
    const formData = new FormData()
    formData.append('file', file)
    formData.append('timestamp_column', timestampColumn)
    if (featureColumns && featureColumns.length > 0) {
      formData.append('feature_columns', featureColumns.join(','))
    }
    const { data } = await this.client.post<Dataset>('/datasets/upload', formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
      onUploadProgress: (evt) => {
        if (onProgress && evt.total) {
          onProgress(Math.round((evt.loaded / evt.total) * 100))
        }
      },
    })
    return data
  }

  async listDatasets(page = 1, pageSize = 20): Promise<{ items: DatasetListItem[]; total: number }> {
    const { data } = await this.client.get<{ items: DatasetListItem[]; pagination: { total: number } }>(
      '/datasets',
      { params: { page, page_size: pageSize } },
    )
    return { items: data.items, total: data.pagination.total }
  }

  async getDataset(datasetId: number): Promise<Dataset> {
    const { data } = await this.client.get<Dataset>(`/datasets/${datasetId}`)
    return data
  }

  async previewDataset(datasetId: number, limit = 20): Promise<DatasetPreview> {
    const { data } = await this.client.get<DatasetPreview>(`/datasets/${datasetId}/preview`, {
      params: { limit },
    })
    return data
  }

  async inspectDataset(datasetId: number): Promise<DatasetInspection> {
    const { data } = await this.client.get<DatasetInspection>(`/datasets/${datasetId}/inspect`)
    return data
  }

  async deleteDataset(datasetId: number): Promise<void> {
    await this.client.delete(`/datasets/${datasetId}`)
  }

  // --- Analysis ---
  /**
   * Start an analysis run. Uses POST /api/analysis/start (preferred).
   * Default algorithm is 'auto' (intelligent model selection).
   */
  async startAnalysis(
    datasetId: number,
    algorithm: string = 'auto',
    modelVersionId?: number,
  ): Promise<AnalysisRun> {
    const body: AnalysisRunCreate = {
      dataset_id: datasetId,
      algorithm,
    }
    if (modelVersionId) body.model_version_id = modelVersionId
    const { data } = await this.client.post<AnalysisRun>('/analysis/start', body)
    return data
  }

  async listAnalysisRuns(page = 1, pageSize = 20, datasetId?: number): Promise<{ items: AnalysisListItem[]; total: number }> {
    const { data } = await this.client.get<{ items: AnalysisListItem[]; pagination: { total: number } }>(
      '/analysis',
      {
        params: datasetId
          ? { page, page_size: pageSize, dataset_id: datasetId }
          : { page, page_size: pageSize },
      },
    )
    return { items: data.items, total: data.pagination.total }
  }

  // --- Intelligent chart engine ---
  async getDatasetVisualization(datasetId: number, maxPoints = 1500): Promise<DatasetVisualization> {
    const { data } = await this.client.get<DatasetVisualization>(
      `/datasets/${datasetId}/visualization`,
      { params: { max_points: maxPoints } },
    )
    return data
  }

  async getRunVisualization(runId: number): Promise<RunVisualization> {
    const { data } = await this.client.get<RunVisualization>(`/analysis/${runId}/scores`)
    return data
  }

  async getAnalysisRun(runId: number): Promise<AnalysisRunDetail> {
    const { data } = await this.client.get<AnalysisRunDetail>(`/analysis/${runId}`)
    return data
  }

  async getAnalysisStatus(runId: number): Promise<{
    run_id: number
    status: string
    stage: string | null
    anomaly_count: number
    total_rows: number
    duration_seconds: number | null
    timing: Record<string, number>
    model_selection: Record<string, unknown> | null
    has_profile: boolean
  }> {
    const { data } = await this.client.get(`/analysis/${runId}/status`)
    return data
  }

  async getForecastResults(runId: number): Promise<any> {
    const { data } = await this.client.get(`/analysis/${runId}/forecast`)
    return data
  }

  // --- Anomalies ---
  async listAnomalies(
    runId: number,
    page = 1,
    pageSize = 50,
  ): Promise<AnomalyListResponse> {
    const { data } = await this.client.get<AnomalyListResponse>('/anomalies', {
      params: { run_id: runId, page, page_size: pageSize },
    })
    return data
  }

  // --- Models ---
  async listModels(): Promise<ModelVersionSummary[]> {
    const { data } = await this.client.get<{ items: ModelVersionSummary[] }>('/models')
    return data.items
  }

  async getModel(modelId: number): Promise<ModelVersion> {
    const { data } = await this.client.get<ModelVersion>(`/models/${modelId}`)
    return data
  }

  async getModelsStatus(): Promise<ModelStatusResponse> {
    const { data } = await this.client.get<ModelStatusResponse>('/models/status')
    return data
  }

  async getModelsMetrics(): Promise<ModelMetricsResponse> {
    const { data } = await this.client.get<ModelMetricsResponse>('/models/metrics')
    return data
  }

  // --- Dashboard ---
  async getDashboardStats(): Promise<DashboardStats> {
    const { data } = await this.client.get<DashboardStats>('/dashboard/stats')
    return data
  }

  // --- Reports ---
  /**
   * Download anomaly events as a CSV file.
   * Returns the blob URL for download.
   */
  async downloadAnomaliesCsv(runId: number): Promise<void> {
    const response = await this.client.get(`/reports/${runId}/anomalies`, {
      responseType: 'blob',
    })
    const url = window.URL.createObjectURL(new Blob([response.data]))
    const link = document.createElement('a')
    link.href = url
    link.setAttribute('download', `anomalies_run_${runId}.csv`)
    document.body.appendChild(link)
    link.click()
    link.remove()
    window.URL.revokeObjectURL(url)
  }

  async downloadSummaryJson(runId: number): Promise<void> {
    const response = await this.client.get(`/reports/${runId}/summary`, {
      responseType: 'blob',
    })
    const url = window.URL.createObjectURL(new Blob([response.data]))
    const link = document.createElement('a')
    link.href = url
    link.setAttribute('download', `summary_run_${runId}.json`)
    document.body.appendChild(link)
    link.click()
    link.remove()
    window.URL.revokeObjectURL(url)
  }

  async downloadModelMetricsCsv(runId: number): Promise<void> {
    const response = await this.client.get(`/reports/${runId}/models`, {
      responseType: 'blob',
    })
    const url = window.URL.createObjectURL(new Blob([response.data]))
    const link = document.createElement('a')
    link.href = url
    link.setAttribute('download', `model_metrics_run_${runId}.csv`)
    document.body.appendChild(link)
    link.click()
    link.remove()
    window.URL.revokeObjectURL(url)
  }

  // --- Explanation & Incident Report ---
  async getExplanation(runId: number): Promise<ExplanationRunResponse> {
    const { data } = await this.client.get<ExplanationRunResponse>(
      `/explanation/${runId}`
    )
    return data
  }

  /**
   * Download the full TXT incident report for a run.
   * File name: TSAD_Anomaly_Report_YYYY-MM-DD_HH-MM-SS.txt
   */
  async downloadIncidentReport(runId: number): Promise<void> {
    const response = await this.client.get(`/reports/${runId}/incident-report`, {
      responseType: 'blob',
    })
    const filename =
      (response.headers['content-disposition'] || '').match(/filename="?([^"]+)"?/)?.[1] ||
      `TSAD_Anomaly_Report_run_${runId}.txt`
    const url = window.URL.createObjectURL(new Blob([response.data]))
    const link = document.createElement('a')
    link.href = url
    link.setAttribute('download', filename)
    document.body.appendChild(link)
    link.click()
    link.remove()
    window.URL.revokeObjectURL(url)
  }
}

export const api = new ApiClient()
