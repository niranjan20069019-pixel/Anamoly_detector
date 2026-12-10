// Types matching backend Pydantic schemas

export interface Dataset {
  id: number
  filename: string
  stored_path: string
  row_count: number
  timestamp_column: string
  feature_columns: string[]
  created_at: string
}

export interface DatasetListItem {
  id: number
  filename: string
  row_count: number
  timestamp_column: string
  feature_columns: string[]
  created_at: string
}

export interface DatasetColumnInfo {
  name: string
  dtype: string
  missing_count: number
  is_numeric: boolean
}

export interface DatasetPreview {
  columns: DatasetColumnInfo[]
  row_count: number
  sample_rows: Record<string, unknown>[]
  timestamp_column: string
  feature_columns: string[]
}

export interface DatasetCreate {
  filename: string
  stored_path: string
  row_count: number
  timestamp_column: string
  feature_columns: string[]
}

export interface AnalysisRun {
  id: number
  dataset_id: number
  model_version_id: number | null
  status: string
  started_at: string | null
  completed_at: string | null
  total_rows: number
  anomaly_count: number
  duration_seconds: number | null
  metrics: Record<string, unknown> | null
}

export interface AnalysisListItem {
  id: number
  dataset_id: number
  dataset_filename: string
  model_version_id: number | null
  model_name: string | null
  status: string
  anomaly_count: number
  started_at: string | null
  completed_at: string | null
}

export interface AnalysisRunDetail extends AnalysisRun {
  dataset_filename: string
  model_name: string | null
}

export interface AnalysisRunCreate {
  dataset_id: number
  model_version_id?: number
  algorithm?: string
}

export interface AnomalyEvent {
  id: number
  analysis_run_id: number
  timestamp: string
  anomaly_score: float
  threshold: float
  severity: string
  feature_values: Record<string, unknown> | null
}

export interface AnomalyListResponse {
  run_id: number
  items: AnomalyEvent[]
  total: number
}

export interface ModelVersion {
  id: number
  model_name: string
  algorithm: string
  artifact_path: string
  scaler_path: string | null
  feature_schema: string[]
  window_size: number | null
  threshold: number | null
  created_at: string
}

export interface ModelVersionSummary {
  id: number
  model_name: string
  algorithm: string
  feature_schema: string[]
  window_size: number | null
  threshold: number | null
  created_at: string
}

export interface DashboardStats {
  total_datasets: number
  total_analysis_runs: number
  total_anomalies: number
  recent_activity: Array<{
    id: number
    dataset_filename: string
    status: string
    anomaly_count: number
    started_at: string | null
  }>
  anomaly_distribution: Record<string, number>
  runs_by_status: Record<string, number>
}

export interface ErrorDetail {
  field: string | null
  message: string
  code: string | null
}

export interface ErrorResponse {
  error: boolean
  message: string
  details: ErrorDetail[] | null
  request_id: string | null
}

export interface PaginationMeta {
  page: number
  page_size: number
  total: number
  total_pages: number
}

export interface PaginatedResponse<T> {
  items: T[]
  pagination: PaginationMeta
}

// Type alias for cleaner code
type float = number
