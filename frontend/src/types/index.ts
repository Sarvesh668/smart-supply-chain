// ─── API Response Types (matching backend DTOs) ────────────────

export interface RoutePoint {
  lat: number;
  lon: number;
}

export interface RlWeights {
  w_traffic: number;
  w_weather: number;
  w_congestion: number;
  w_priority: number;
}

export interface AstarRouteResponse {
  route_id: string;
  polyline: RoutePoint[];
  eta_minutes: number;
  total_distance_km: number;
  cost_score: number;
  weights_used: Record<string, number>;
  node_count: number;
  requires_approval: boolean;
  reason?: string;
}

export interface DemoRouteResponse {
  scenario: string;
  weather_event: {
    injected: boolean;
    location: { lat: number; lon: number };
    severity: number;
  };
  baseline_route: RouteDetail;
  rerouted_route: RouteDetail;
  comparison: RouteComparison;
  rl_weights_after_event: Record<string, number>;
  rl_service: { mode: string; confidence: number };
  requires_approval: boolean;
}

export interface RouteDetail {
  polyline: Array<{ lat: number; lon: number }>;
  eta_minutes: number;
  distance_km: number;
  cost_score: number;
  weights: Record<string, number>;
  node_count: number;
}

export interface RouteComparison {
  cost_delta_percent: number;
  eta_delta_minutes: number;
  distance_delta_km: number;
  route_changed: boolean;
  reason: string;
}

export interface RlWeightPrediction {
  request_id: string;
  timestamp: number;
  state: {
    traffic: number;
    weather: number;
    congestion: number;
    priority_norm: number;
    distance_remaining_norm: number;
    time_of_day_norm: number;
  };
  weights: RlWeights;
  confidence: number;
  mode: string;
  inference_ms: number;
}

export interface RlHistoryResponse {
  total_predictions: number;
  returned: number;
  mode: string;
  model_version: string;
  predictions: RlWeightPrediction[];
}

export interface DisruptionAlert {
  type: 'WEATHER' | 'TRAFFIC' | 'RESET';
  severity?: number;
  lat?: number;
  lon?: number;
  radiusKm?: number;
  timestamp: number;
  message?: string;
}

export interface TelemetryPayload {
  vehicleId: string;
  shipmentId: string;
  lat: number;
  lon: number;
  heading?: number;
  detectedRisk?: {
    type: string;
    severity: number;
  };
}

export interface Vehicle {
  id: string;
  lat: number;
  lon: number;
  bearing: number;
}

export interface RiskHeatmapCell {
  lat: number;
  lon: number;
  traffic: number;
  weather: number;
  congestion: number;
  composite: number;
  edge_count: number;
}

export interface SystemStatus {
  routing_engine: string;
  rl_service: string;
  overall: string;
}
