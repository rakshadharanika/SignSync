/**
 * Typed REST client for the SignSpeak FastAPI backend.
 * Uses VITE_API_BASE_URL (default: http://127.0.0.1:8000).
 */

export const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000"
).replace(/\/$/, "");

export interface HealthResponse {
  status: string;
  service: string;
  version: string;
  timestamp: string;
  active_model: string;
  dependencies: {
    numpy: boolean;
    scikit_learn: boolean;
    joblib: boolean;
    tensorflow: boolean;
    opencv: boolean;
    mediapipe: boolean;
    pillow: boolean;
  };
  feature_dim: number;
  sequence_length: number;
}

export interface DatasetRegistryItem {
  id: string;
  name: string;
  language: string;
  source: string;
  identifier: string;
  url: string;
  license: string;
  authors: string;
  data_type: string;
  static_or_dynamic: string;
  classes_scope: string;
  reported_samples: string;
  recommended_for: string[];
  requires_manual_download: boolean;
  placement_folder: string;
  limitations: string[];
  asl_overlap_note: string;
}

export interface DatasetRegistryResponse {
  datasets: DatasetRegistryItem[];
  existing_frontend_assets: {
    path: string;
    detected_language: string;
    used_for_training: boolean;
    warning: string;
  };
  download_note: string;
}

export interface DatasetClassInfo {
  label: string;
  count: number;
  images: number;
  videos: number;
  corrupted: number;
  sources?: string[];
}

export interface DatasetSourceBreakdown {
  images: number;
  videos: number;
  total: number;
  corrupted: number;
  num_classes: number;
}

export interface CorruptedFileEntry {
  file: string;
  label: string;
  reason: string;
}

export interface DatasetStatusResponse {
  readiness: "pending_dataset" | "needs_preprocessing" | "ready_to_train" | "processed_only";
  raw: {
    raw_available: boolean;
    raw_dir: string;
    dataset_root: string | null;
    dataset_name: string | null;
    sources?: string[];
    dataset_breakdown?: Record<string, DatasetSourceBreakdown>;
    data_type: string;
    total_classes: number;
    total_samples: number;
    image_count: number;
    video_count: number;
    classes: DatasetClassInfo[];
    empty_classes: string[];
    overlapping_labels?: Array<{ label: string; sources: string[] }>;
    warnings?: string[];
    corrupted_files: CorruptedFileEntry[];
    corrupted_count: number;
    has_signer_metadata: boolean;
    message: string;
  };
  processed: {
    processed_available: boolean;
    static_file_exists: boolean;
    static_file_size_kb: number;
    sequence_file_exists: boolean;
    sequence_file_size_kb: number;
    metadata: {
      dataset_name?: string;
      processed_at?: string;
      processing_time_seconds?: number;
      feature_dim?: number;
      num_hands?: number;
      sequence_length?: number;
      classes?: string[];
      num_classes?: number;
      static_samples?: number;
      sequence_samples?: number;
      real_video_sequences?: number;
      replicated_static_windows?: number;
      has_real_sequences?: boolean;
      has_mixed_modalities?: boolean;
      sources?: string[];
      source_counts?: Record<string, { images: number; videos: number }>;
      has_signer_or_session_groups?: boolean;
      processed_images?: number;
      processed_videos?: number;
      skipped_no_hand?: number;
      skipped_unreadable?: number;
      normalization?: string;
      class_counts?: Record<string, number>;
    };
  };
}

export interface ModelMetrics {
  accuracy: number;
  precision: number;
  recall: number;
  f1_score: number;
  precision_macro: number;
  recall_macro: number;
  f1_macro: number;
  confusion_matrix: number[][];
  labels: string[];
  test_samples: number;
  training_time_seconds: number;
  prediction_time_ms: number;
  model_size_kb: number;
  model_size_bytes: number;
  sequence_data_source?: string;
  total_parameters?: number;
  epochs_completed?: number;
}

export interface ModelInfo {
  model_id: string;
  model_name: string;
  framework: string;
  input_type: string;
  description: string;
  dependency_ready: boolean;
  is_ml: boolean;
  status: "trained" | "missing" | "dependency_missing" | "baseline_ready";
  file_exists: boolean;
  file_size_kb: number;
  classes: string[];
  num_classes: number;
  sequence_length: number | null;
  sequence_data_source: string | null;
  trained_at: string | null;
  metrics: ModelMetrics | null;
  error: string | null;
  is_active: boolean;
}

export interface ModelsResponse {
  active_model: string;
  best_model: string | null;
  models: ModelInfo[];
}

export interface EvaluationModelEntry {
  status: string;
  model_id: string;
  model_name: string;
  framework: string;
  input_type: string;
  sequence_data_source?: string;
  metrics: ModelMetrics | null;
  trained_at?: string;
  error?: string;
}

export interface EvaluationResponse {
  status: "pending_training" | "completed" | "partial_or_failed";
  best_model: string | null;
  best_model_reason: string;
  split_strategy: string | null;
  split_note: string | null;
  dataset_mode?: string | null;
  sequence_data_source?: string;
  real_video_sequences?: number;
  static_image_samples?: number;
  sources?: string[];
  train_samples?: number;
  test_samples?: number;
  total_samples?: number;
  num_classes?: number;
  classes?: string[];
  dataset_info: {
    dataset_name?: string;
    has_real_sequences?: boolean;
    processed_at?: string;
  } | null;
  models: Record<string, EvaluationModelEntry>;
  updated_at: string | null;
}

export interface StaticPerClassMetric {
  class_label: string;
  precision: number;
  recall: number;
  f1_score: number;
  support: number;
  present_in_test?: boolean;
  folds_evaluated?: number;
}

export interface StaticComparisonModelRecord {
  record_type?: "fold" | "aggregated_summary" | "single_fold";
  is_aggregated?: boolean;
  status?: string;
  model_id: string;
  model_name: string;
  dataset_name: string;
  class_mapping: Record<string, number>;
  total_classes?: number;
  supported_test_classes?: number;
  supported_classes?: string[];
  absent_test_classes?: string[];
  mean_supported_test_classes_per_fold?: number;
  min_supported_test_classes_per_fold?: number;
  max_supported_test_classes_per_fold?: number;
  macro_metric_scope?: string;
  evaluation_fold: string;
  evaluated_folds?: number;
  skipped_folds?: number;
  skipped_fold_names?: string[];
  total_folds_supplied?: number;
  fold_names?: string[];
  train_samples: number;
  test_samples: number;
  mean_train_samples?: number;
  mean_test_samples?: number;
  accuracy: number;
  macro_precision: number;
  macro_recall: number;
  macro_f1_score: number;
  weighted_f1_score: number;
  training_duration_sec: number;
  prediction_duration_sec: number;
  total_training_duration_sec?: number;
  total_prediction_duration_sec?: number;
  metric_std?: Record<string, number>;
  confusion_matrix_location: string;
  confusion_matrix_aggregated?: boolean;
  confusion_matrix_note?: string;
  confusion_matrix: number[][];
  labels: string[];
  per_class: StaticPerClassMetric[];
  warnings_and_limitations: string[];
}

export interface StaticComparisonResponse {
  status: "not_available" | "completed";
  message: string;
  experiment: string;
  dataset_name: string;
  evaluation_strategy: string;
  scope_note: string;
  class_mapping: Record<string, number>;
  warnings: string[];
  summary_records?: StaticComparisonModelRecord[];
  records: StaticComparisonModelRecord[];
  folds_by_model?: Record<string, StaticComparisonModelRecord[]>;
  evaluated_folds_by_model?: Record<string, number>;
  unavailable_models?: string[];
  models: Record<string, StaticComparisonModelRecord>;
  updated_at: string | null;
}

export interface JobStatusResponse {
  status: "idle" | "running" | "completed" | "failed";
  job_type: "preprocess" | "train" | null;
  progress: number;
  message: string;
  started_at: string | null;
  finished_at: string | null;
  error: string | null;
  logs: string[];
}

export interface PredictResponse {
  detected: boolean;
  model_id: string;
  model_name?: string;
  label: string | null;
  confidence: number;
  top_predictions?: Array<{ label: string; confidence: number }>;
  latency_ms?: number;
  supported_classes?: string[];
  message?: string;
}

export interface LiveComparisonModelStatus {
  model_id: string;
  model_name: string;
  status: "ready" | "unavailable" | "error" | "not_loaded";
  loaded: boolean;
  file_exists: boolean;
  model_path: string;
  meta_path: string;
  num_classes: number;
  classes: string[];
  preprocessing: Record<string, unknown>;
  error: string | null;
}

export interface LiveComparisonStatusResponse {
  both_ready: boolean;
  any_ready: boolean;
  svm: LiveComparisonModelStatus;
  cnn: LiveComparisonModelStatus;
}

export interface LiveComparisonModelPrediction {
  model_id: string;
  model_name: string;
  model_path: string;
  status: "ready" | "unavailable" | "error";
  predicted_class: string | null;
  confidence: number | null;
  confidence_type: "probability" | "decision_score" | null;
  prediction_time_ms: number | null;
  top_predictions: Array<{ label: string; confidence: number }>;
  error: string | null;
}

export interface LiveComparisonPredictResponse {
  svm: LiveComparisonModelPrediction;
  cnn: LiveComparisonModelPrediction;
  agreement: boolean | null;
  agreement_status:
    | "agree"
    | "disagree"
    | "one_unavailable"
    | "both_unavailable"
    | "waiting";
  total_prediction_time_ms: number;
  frame_width: number;
  frame_height: number;
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const controller = new AbortController();
  const externalSignal = init?.signal;
  const onExternalAbort = () => controller.abort();
  if (externalSignal) {
    if (externalSignal.aborted) {
      controller.abort();
    } else {
      externalSignal.addEventListener("abort", onExternalAbort, { once: true });
    }
  }
  const timeoutId = setTimeout(() => controller.abort(), 15000);
  try {
    const response = await fetch(`${API_BASE_URL}${path}`, {
      ...init,
      headers: {
        "Content-Type": "application/json",
        ...(init?.headers || {}),
      },
      signal: controller.signal,
    });
    const text = await response.text();
    const data = text ? JSON.parse(text) : {};
    if (!response.ok) {
      throw new Error(data.detail || data.message || `HTTP ${response.status}`);
    }
    return data as T;
  } catch (err) {
    if (err instanceof Error && err.name === "AbortError") {
      if (externalSignal?.aborted) {
        throw err;
      }
      throw new Error("Backend request timed out. Ensure FastAPI is running on port 8000.");
    }
    throw err;
  } finally {
    clearTimeout(timeoutId);
    if (externalSignal) {
      externalSignal.removeEventListener("abort", onExternalAbort);
    }
  }
}

export const api = {
  getHealth: () => requestJson<HealthResponse>("/api/health"),
  getDatasetRegistry: () => requestJson<DatasetRegistryResponse>("/api/dataset/registry"),
  getDatasetStatus: (validate = true) =>
    requestJson<DatasetStatusResponse>(`/api/dataset/status?validate=${validate}`),
  startPreprocess: (payload?: {
    sequence_length?: number;
    max_samples_per_class?: number | null;
    min_detection_confidence?: number;
  }) =>
    requestJson<{ accepted: boolean; message: string }>("/api/dataset/preprocess", {
      method: "POST",
      body: JSON.stringify(payload || {}),
    }),
  getModels: () => requestJson<ModelsResponse>("/api/models"),
  selectModel: (model_id: string) =>
    requestJson<{ active_model: string; message: string }>("/api/models/select", {
      method: "POST",
      body: JSON.stringify({ model_id }),
    }),
  startTraining: (payload: {
    models: string[];
    dataset_mode?: "combined" | "static_only" | "dynamic_only";
    sources?: string[];
    cnn_epochs?: number;
    test_size?: number;
  }) =>
    requestJson<{ accepted: boolean; message: string; models: string[] }>("/api/models/train", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getTrainingStatus: () => requestJson<JobStatusResponse>("/api/training/status"),
  getEvaluation: () => requestJson<EvaluationResponse>("/api/evaluation"),
  getStaticComparison: () =>
    requestJson<StaticComparisonResponse>("/api/experiments/svm-vs-2dcnn"),
  predict: (payload: {
    model_id?: string;
    hands?: number[][][];
    handedness?: string[];
    feature_vector?: number[];
    sequence?: number[][];
  }) =>
    requestJson<PredictResponse>("/api/predict", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getLiveComparisonStatus: (attemptLoad = true) =>
    requestJson<LiveComparisonStatusResponse>(
      `/api/live-comparison/status?attempt_load=${attemptLoad}`
    ),
  loadLiveComparisonModels: () =>
    requestJson<LiveComparisonStatusResponse>("/api/live-comparison/load", {
      method: "POST",
    }),
  predictLiveComparison: (image: string, signal?: AbortSignal) =>
    requestJson<LiveComparisonPredictResponse>("/api/live-comparison/predict", {
      method: "POST",
      body: JSON.stringify({ image }),
      signal,
    }),
};
