import axios, { AxiosInstance, AxiosError } from 'axios'
import type {
  Dataset,
  DatasetListItem,
  DatasetPreview,
  AnalysisRun,
  AnalysisListItem,
  AnalysisRunDetail,
  AnalysisRunCreate,
  AnomalyListResponse,
  ModelVersion,
  ModelVersionSummary,
  DashboardStats,
  ErrorResponse,
} from '@/types'

const API_BASE_URL = ((import.meta as any).env.VITE_API_BASE_URL || 'http://localhost:8000') + '/api'

class ApiClient {
  private client: AxiosInstance

  constructor() {
    this.client = axios.create({
      baseURL: API_BASE_URL,
      headers: {
        'Content-Type': 'application/json',
      },
    })

    this.client.interceptors.response.use(
      (response) => response,
      (error: AxiosError<ErrorResponse>) => {
        const message =
          error.response?.data?.message ||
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

  // --- Datasets ---
  async uploadDataset(
    file: File,
    timestampColumn: string,
    featureColumns?: string[],
  ): Promise<Dataset> {
    const formData = new FormData()
    formData.append('file', file)
    formData.append('timestamp_column', timestampColumn)
    if (featureColumns && featureColumns.length > 0) {
      formData.append('feature_columns', featureColumns.join(','))
    }

    const { data } = await this.client.post<Dataset>('/datasets/upload', formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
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

  async deleteDataset(datasetId: number): Promise<void> {
    await this.client.delete(`/datasets/${datasetId}`)
  }

  // --- Analysis ---
  async startAnalysis(
    datasetId: number,
    modelVersionId?: number,
    algorithm?: string,
  ): Promise<AnalysisRun> {
    const body: AnalysisRunCreate = { dataset_id: datasetId }
    if (modelVersionId) {
      body.model_version_id = modelVersionId
    }
    if (algorithm) {
      body.algorithm = algorithm
    }
    const { data } = await this.client.post<AnalysisRun>(
      `/analysis/${datasetId}/run`,
      body,
    )
    return data
  }

  async listAnalysisRuns(page = 1, pageSize = 20): Promise<{ items: AnalysisListItem[]; total: number }> {
    const { data } = await this.client.get<{ items: AnalysisListItem[]; pagination: { total: number } }>(
      '/analysis',
      { params: { page, page_size: pageSize } },
    )
    return { items: data.items, total: data.pagination.total }
  }

  async getAnalysisRun(runId: number): Promise<AnalysisRunDetail> {
    const { data } = await this.client.get<AnalysisRunDetail>(`/analysis/${runId}`)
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

  // --- Dashboard ---
  async getDashboardStats(): Promise<DashboardStats> {
    const { data } = await this.client.get<DashboardStats>('/dashboard/stats')
    return data
  }
}

export const api = new ApiClient()
