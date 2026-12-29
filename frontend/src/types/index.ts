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

export interface DatasetInspection {
  dataset_id: number
  timestamp_column: string | null
  timestamp_columns: string[]
  numeric_sensor_columns: string[]
  label_columns: string[]
  normal_count: number | null
  attack_count: number | null
  row_count: number
  columns: DatasetColumnInfo[]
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
  stage: string | null
  started_at: string | null
  completed_at: string | null
  total_rows: number
  anomaly_count: number
  duration_seconds: number | null
  metrics: Record<string, unknown> | null
  profile_result: DatasetProfile | null
  model_selection: ModelSelectionResult | null
}

export interface AnalysisListItem {
  id: number
  dataset_id: number
  dataset_filename: string
  model_version_id: number | null
  model_name: string | null
  status: string
  stage: string | null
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
  anomaly_score: number
  threshold: number
  severity: string
  category: string
  model_name: string | null
  sensor: string | null
  explanation: string | null
  is_sensor_fault: boolean
  feature_values: Record<string, unknown> | null
}

export interface AnomalyListResponse {
  run_id: number
  items: AnomalyEvent[]
  total: number
}

export interface AnomalyExplanationOut {
  pattern: string
  pattern_confidence: number
  observed: string
  abnormal: string
  difference: string
  statistical_evidence: string
  possible_reasons: string
  investigate_sensors: string[]
  additional_evidence: string
  recommendations: string[]
  affected_sensor: string | null
  observed_value: number | null
  baseline_value: number | null
  deviation: number | null
  direction: string | null
  narrative: string
}

export interface AnomalyWithExplanation extends AnomalyEvent {
  explanation_detail: AnomalyExplanationOut | null
}

export interface ExplanationRunResponse {
  run_id: number
  dataset_filename: string
  algorithm: string | null
  analysis_timestamp: string | null
  total_rows: number
  anomaly_count: number
  critical_count: number
  warning_count: number
  sensors_affected: string[]
  anomalies: AnomalyWithExplanation[]
}

export interface IncidentReportMeta {
  report_id: string
  dataset_name: string
  analysis_run_id: number
  analysis_timestamp: string | null
  total_records_analyzed: number
  total_anomalies_detected: number
  models_used: string[]
  generated_at: string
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

export interface ModelResult {
  n_anomalies: number
  threshold: number
  available: boolean
  error?: string
  reason?: string
  inference_time_seconds?: number
  evaluation?: {
    precision?: number
    recall?: number
    f1_score?: number
    roc_auc?: number
  }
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

export interface ForecastPoint {
  timestamp: string
  sensor: string
  actual: number | null
  predicted: number
  residual: number | null
}

export interface ForecastResult {
  run_id: number
  feature_columns: string[]
  forecast_horizon: number
  n_sequences: number
  metrics: {
    mae: number
    rmse: number
    mape: number | null
  }
  forecasts: ForecastPoint[]
  residual_signal: {
    enabled: boolean
    timestamps: string[]
    scores: number[]
    flags: boolean[]
    threshold: number
  }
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

export interface ModelStatusInfo {
  model_name: string
  description: string
  type: string
  requires_labels: boolean
  trained: boolean
  available: boolean
  artifacts_found: string[]
  artifacts_missing: string[]
  status: string
  status_message: string
}

export interface ModelStatusResponse {
  model_dir: string
  total_models: number
  trained_models: number
  available_models: number
  models: Record<string, ModelStatusInfo>
  ensemble_ready: boolean
  ensemble_message: string
}

export interface ModelMetricsSummary {
  model_name: string
  run_count: number
  total_anomalies_detected: number
  avg_duration_seconds: number
  latest_run_id: number | null
  latest_threshold: number | null
  avg_precision: number | null
  avg_recall: number | null
  avg_f1_score: number | null
  has_evaluation_metrics: boolean
}

export interface ModelMetricsResponse {
  total_runs_analyzed: number
  model_count: number
  models: ModelMetricsSummary[]
}

// Intelligent chart engine payloads
export interface SensorSummary {
  name: string
  count: number
  missing: number
  min: number
  max: number
  mean: number
  std: number
  median: number
  mad: number
  normal_low: number
  normal_high: number
  range: number
  variability: number
  max_robust_z: number
  level_shift_z: number
  rel_range: number
  extreme_rows: number
  scale_group: number
}

export interface DatasetRunSummary {
  id: number
  dataset_id: number
  status: string
  stage: string | null
  algorithm: string | null
  model_name: string | null
  anomaly_count: number
  threshold: number | null
  has_scores: boolean
  completed_at: string | null
}

export interface ChartRecommendation {
  chart_type: string
  label: string
  reason: string
  reasons: string[]
  primary_sensors: string[]
  available_types: Array<{ type: string; label: string; reason: string }>
  label_note: string | null
  model_note: string | null
}

export interface SeriesRow {
  row_index: number
  timestamp?: string
  __label?: number | null
  [key: string]: unknown
}

export interface DatasetVisualization {
  dataset_id: number
  filename: string
  row_count: number
  timestamp_column: string | null
  feature_columns: string[]
  sensors: SensorSummary[]
  primary_sensors: string[]
  anomalous_sensors: string[]
  scale: { mixed_scales: boolean; max_ratio: number; scale_groups: number }
  label: {
    present: boolean
    column: string | null
    normal_count: number | null
    attack_count: number | null
  }
  quality: {
    invalid_timestamp_rows: number
    duplicate_timestamp_rows: number
    constant_columns: string[]
    sampling_freq_seconds: number | null
    sampling_irregular: boolean
    notes: string[]
  }
  series: {
    timestamp_column: string | null
    points: number
    total_rows: number
    downsampled: boolean
    rows: SeriesRow[]
  }
  runs: DatasetRunSummary[]
  latest_run_id: number | null
  recommendation: ChartRecommendation
}

export interface AlignedAnomaly {
  row_index: number | null
  timestamp: string
  anomaly_score: number
  threshold: number
  severity: string
  category: string
  model_name: string | null
  sensor: string | null
  explanation: string | null
  is_sensor_fault: boolean
}

export interface ScoreRow {
  row_index: number
  timestamp: string | null
  score: number
  flag: boolean
}

export interface RunVisualization {
  run_id: number
  dataset_id: number
  dataset_filename: string
  status: string
  algorithm: string | null
  model_name: string | null
  anomaly_count: number
  anomaly_percentage: number | null
  total_rows: number
  threshold: number | null
  has_scores: boolean
  score_note: string | null
  severity_counts: Record<string, number>
  has_sensor_faults: boolean
  sensor_fault_rows: number[]
  anomalies: AlignedAnomaly[]
  scores: {
    threshold: number | null
    points: number
    total_rows: number
    downsampled: boolean
    rows: ScoreRow[]
  }
}

export const SUPPORTED_ALGORITHMS = [
  { value: 'auto', label: '⚡ Auto (Intelligent Selection)', description: 'Automatically profiles your dataset and selects the best model' },
  { value: 'ensemble', label: 'Ensemble (All Models)', description: 'Runs all available models and combines via weighted scoring' },
  { value: 'lstm_autoencoder', label: 'LSTM Autoencoder', description: 'Temporal reconstruction-based anomaly detection' },
  { value: 'isolation_forest', label: 'Isolation Forest', description: 'Unsupervised tree-based isolation of anomalies' },
  { value: 'robust_zscore', label: 'Robust Z-Score', description: 'Statistical anomaly detection using median and MAD' },
  { value: 'usad', label: 'USAD', description: 'Adversarial multivariate anomaly detection' },
  { value: 'random_forest', label: 'Random Forest', description: 'Supervised classification (requires labelled data)' },
  { value: 'lstm_forecasting', label: 'LSTM Forecasting', description: 'Future sensor value prediction' },
] as const

export type AlgorithmValue = typeof SUPPORTED_ALGORITHMS[number]['value']

// Dataset profiling result returned from backend
export interface DatasetProfile {
  n_rows: number
  n_columns: number
  n_numeric_features: number
  n_categorical_features: number
  is_univariate: boolean
  has_timestamp: boolean
  sampling_freq_seconds: number | null
  sampling_irregular: boolean
  missing_value_pct: number
  duplicate_row_pct: number
  has_extreme_outliers: boolean
  has_trend: boolean
  has_seasonality: boolean
  is_stationary: boolean
  autocorrelation_strength: number
  noise_level: number
  estimated_cost: 'low' | 'medium' | 'high'
  dataset_size_mb: number
  large_dataset: boolean
  profiling_seconds: number
}

// Intelligent model selection result
export interface ModelSelectionResult {
  primary_model: string
  secondary_model: string | null
  selection_reason: string
  compatibility_score: number
  estimated_cost: string
  ensemble_recommended: boolean
  alternative_models: string[]
  dataset_summary: Record<string, unknown>
  selected_algorithm: string
  note?: string
  fallback_used?: boolean
  all_scores?: Array<{
    model: string
    score: number
    compatible: boolean
    reasons: string[]
    disqualifiers: string[]
  }>
}
