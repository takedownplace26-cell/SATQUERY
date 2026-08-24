import axios from "axios";

const API_BASE_URL =
  process.env.NEXT_PUBLIC_BACKEND_ORIGIN ||
  process.env.NEXT_PUBLIC_API_URL ||
  "http://127.0.0.1:8000";

export const apiClient = axios.create({
  baseURL: API_BASE_URL,
  headers: {
    "Content-Type": "application/json",
  },
  timeout: 45000,
});

export interface HealthCheckResponse {
  status: string;
  project: string;
  version: string;
  inference_backend?: string;
  timestamp: string;
}

export interface BoundingBox {
  min_lat: number;
  min_lon: number;
  max_lat: number;
  max_lon: number;
}

export interface QueryRequest {
  prompt: string;
  bbox?: BoundingBox;
  target_date?: string;
  satellite_source?: string;
}

export interface QueryResponse {
  query_id: string;
  prompt: string;
  analysis: string;
  detected_features: any[];
  tile_url?: string;
  metadata: Record<string, any>;
  created_at: string;
}

export interface RasterInspectionResult {
  image_id: string;
  filename: string;
  modality: string;
  width: number;
  height: number;
  num_bands: number;
  crs: string;
  bounds: number[];
  pixel_resolution: number[];
  dtype: string;
  preview_url: string;
  metadata?: Record<string, any>;
}

export interface CoRegistrationReport {
  is_coregistered: boolean;
  crs_match: boolean;
  crs_image1: string;
  crs_image2: string;
  overlap_percentage: number;
  iou: number;
  intersection_bounds?: number[];
  details: string;
}

export interface UploadReport {
  status: string;
  total_files: number;
  processed_rasters: RasterInspectionResult[];
  co_registration?: CoRegistrationReport;
  message: string;
  timestamp: string;
}

export interface InputConfiguration {
  image_count: number;
  modalities: string[];
  temporal_status: string;
}

export interface ExecutionTrace {
  task_type: "single_image_vqa" | "text_guided_grounding" | "bitemporal_change_detection" | "optical_sar_fusion";
  tool_name: string;
  input_configuration: InputConfiguration;
  execution_parameters: Record<string, any>;
  rationale: string;
  confidence_score: number;
}

export interface AgentQueryResponse {
  query_id: string;
  query: string;
  answer: string;
  trace: ExecutionTrace;
  results: Record<string, any>;
  latency_ms?: number;
  created_at: string;
}

export const api = {
  getHealth: async (): Promise<HealthCheckResponse> => {
    const response = await apiClient.get<HealthCheckResponse>("/health");
    return response.data;
  },
  submitAgentQuery: async (query: string, imageIds: string[] = []): Promise<AgentQueryResponse> => {
    const response = await apiClient.post<AgentQueryResponse>("/api/v1/query", {
      query,
      image_ids: imageIds,
    });
    return response.data;
  },
  uploadRasters: async (files: File[]): Promise<UploadReport> => {
    const formData = new FormData();
    files.forEach((file) => {
      formData.append("files", file);
    });
    const response = await apiClient.post<UploadReport>("/api/v1/upload", formData, {
      headers: {
        "Content-Type": "multipart/form-data",
      },
    });
    return response.data;
  },
};
