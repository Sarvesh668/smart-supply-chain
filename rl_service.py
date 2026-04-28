"""
rl_service.py — Preemptive RL Weight Service (v5)

Loads the trained PPO v5 model (15-D state → 4-D exponential avoidance action)
and serves weight predictions to the routing engine.

Upgrade over v4
───────────────
  • New endpoint POST /predict/preemptive-weights accepts the full 15-D
    state vector (including temporal gradients and lookahead) introduced
    in rl_v5_predictive.py.
  • The 6-D /rl/weights endpoint is preserved for backward compatibility
    with the v4 routing engine.
  • Prediction history now tracks gradient dimensions so the frontend
    RL insights panel can render "was the agent reacting or predicting?"
  • A GET /rl/disruption-alerts endpoint scans recent predictions for
    high bottleneck_prob signals and returns structured alerts for the
    LLM dispatcher (consumed by the generative AI alert layer).

Port: 8001
"""

import os
import uuid
import time
import math
from collections import deque
from typing import List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

MODEL_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_V5    = os.path.join(MODEL_DIR, "ppo_supply_chain_model_v5.zip")
MODEL_V5_BEST = os.path.join(MODEL_DIR, "ppo_supply_chain_model_v5_best", "best_model.zip")
MODEL_V4    = os.path.join(MODEL_DIR, "ppo_supply_chain_model_v4.zip")

# Safe fallback weights — the heuristic used when no model is loaded
STUB_WEIGHTS_6D = {
    "w_traffic":    0.8,
    "w_weather":    1.0,
    "w_congestion": 0.5,
    "w_priority":   1.0,
}

STUB_WEIGHTS_15D = {
    "w_traffic_avoid":    0.8,
    "w_weather_avoid":    1.0,
    "w_congestion_avoid": 0.5,
    "w_urgency":          1.0,
}

ALERT_BOTTLENECK_THRESHOLD = 0.65  # bottleneck_prob above this → generate alert

# ─────────────────────────────────────────────────────────────────────────────
# Pydantic Models
# ─────────────────────────────────────────────────────────────────────────────

# ── Legacy 6-D state (v4 backward compat) ────────────────────────────────────

class StateVector6D(BaseModel):
    traffic:                  float = Field(..., ge=0.0, le=1.0)
    weather:                  float = Field(..., ge=0.0, le=1.0)
    congestion:               float = Field(..., ge=0.0, le=1.0)
    priority_norm:            float = Field(..., ge=0.0, le=1.0)
    distance_remaining_norm:  float = Field(..., ge=0.0, le=1.0)
    time_of_day_norm:         float = Field(..., ge=0.0, le=1.0)

class RLWeightRequest(BaseModel):
    request_id:  Optional[str] = None
    shipment_id: Optional[str] = None
    state:       StateVector6D

class WeightOutput6D(BaseModel):
    w_traffic:    float
    w_weather:    float
    w_congestion: float
    w_priority:   float

class RLWeightResponse(BaseModel):
    request_id:   str
    weights:      WeightOutput6D
    confidence:   float
    model_version:str
    mode:         str
    inference_ms: float


# ── Full 15-D state (v5 preemptive) ──────────────────────────────────────────

class StateVector15D(BaseModel):
    """Full temporal-spatial state matching SupplyChainEnvV5 observation space."""
    # Current conditions
    traffic:                  float = Field(..., ge=0.0, le=1.0)
    weather:                  float = Field(..., ge=0.0, le=1.0)
    congestion:               float = Field(..., ge=0.0, le=1.0)
    # Temporal gradients
    d_traffic:                float = Field(default=0.0)
    d_weather:                float = Field(default=0.0)
    d_congestion:             float = Field(default=0.0)
    # Foresight
    lookahead_composite:      float = Field(default=0.3, ge=0.0, le=1.0)
    lookahead_worsening:      float = Field(default=0.0, ge=0.0, le=1.0)
    # Logistics
    priority_norm:            float = Field(..., ge=0.0, le=1.0)
    distance_remaining_norm:  float = Field(default=1.0, ge=0.0, le=1.0)
    time_of_day_norm:         float = Field(default=0.5, ge=0.0, le=1.0)
    elapsed_norm:             float = Field(default=0.0, ge=0.0, le=1.0)
    # Risk assessment
    bottleneck_ahead_prob:    float = Field(default=0.0, ge=0.0, le=1.0)
    alt_route_advantage:      float = Field(default=0.0, ge=0.0, le=1.0)
    cargo_spoilage_acc:       float = Field(default=0.0, ge=0.0, le=1.0)

class PreemptiveWeightRequest(BaseModel):
    request_id:  Optional[str] = None
    shipment_id: Optional[str] = None
    state:       StateVector15D

class WeightOutput15D(BaseModel):
    """4-D exponential avoidance factors matching SupplyChainEnvV5 action space."""
    w_traffic_avoid:    float
    w_weather_avoid:    float
    w_congestion_avoid: float
    w_urgency:          float

class PreemptiveWeightResponse(BaseModel):
    request_id:        str
    weights:           WeightOutput15D
    confidence:        float
    model_version:     str
    mode:              str
    inference_ms:      float
    is_preemptive:     bool   # True if agent is acting on foresight, not just current state
    alert:             Optional[str] = None  # Human-readable disruption alert if any


# ─────────────────────────────────────────────────────────────────────────────
# FastAPI Application
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Smart Supply Chain — Preemptive RL Weight Service v5",
    description="PPO v5 temporal-spatial weight prediction for preemptive A* routing",
    version="5.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Global state ──────────────────────────────────────────────────────────────
model          = None
model_dims     = 6        # 6 for v4, 15 for v5
mode           = "stub"
model_version  = "stub"
prediction_history: deque = deque(maxlen=200)


@app.on_event("startup")
def load_model():
    global model, model_dims, mode, model_version

    print("\n" + "=" * 65)
    print("  Smart Supply Chain — RL Weight Service v5.0")
    print("=" * 65)

    # Preference: v5 best > v5 > v4
    candidates = [
        (MODEL_V5_BEST, "ppo-v5-best", 15),
        (MODEL_V5,      "ppo-v5",      15),
        (MODEL_V4,      "ppo-v4",       6),
    ]

    for path, version, dims in candidates:
        if os.path.exists(path):
            try:
                from stable_baselines3 import PPO
                print(f"  Loading {version} from {path}...")
                model         = PPO.load(path)
                model_dims    = dims
                mode          = "live"
                model_version = version
                print(f"  [OK] Loaded (state_dim={dims}, mode=live)")
                break
            except Exception as e:
                print(f"  [FAIL] {path}: {e}")

    if mode == "stub":
        print("  [WARN] No trained model found — running in stub mode")
        for p, v, _ in candidates:
            print(f"    expected: {p}")

    print("=" * 65)
    print(f"  [OK] RL service ready on port 8001 (mode={mode}, model={model_version})")
    print("=" * 65 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {
        "status":        "healthy",
        "mode":          mode,
        "model_version": model_version,
        "model_dims":    model_dims,
        "history_size":  len(prediction_history),
    }


@app.post("/rl/weights", response_model=RLWeightResponse)
def predict_weights_legacy(req: RLWeightRequest):
    """
    Legacy 6-D endpoint (v4 backward compat).
    If a v5 model is loaded, pads the state with neutral values for dims 6–14.
    """
    request_id = req.request_id or str(uuid.uuid4())
    t0 = time.time()

    if mode == "live" and model is not None:
        if model_dims == 15:
            # Pad 6-D → 15-D with neutral values
            state_arr = np.array([
                req.state.traffic,
                req.state.weather,
                req.state.congestion,
                0.0, 0.0, 0.0,           # gradients unknown
                req.state.weather * 0.9, # rough lookahead guess
                0.0,                     # lookahead_worsening
                req.state.priority_norm,
                req.state.distance_remaining_norm,
                req.state.time_of_day_norm,
                0.0, 0.0, 0.0, 0.0,     # elapsed, bottleneck, alt_adv, spoilage
            ], dtype=np.float32).reshape(1, -1)
        else:
            state_arr = np.array([
                req.state.traffic, req.state.weather, req.state.congestion,
                req.state.priority_norm, req.state.distance_remaining_norm,
                req.state.time_of_day_norm,
            ], dtype=np.float32).reshape(1, -1)

        action, _ = model.predict(state_arr, deterministic=True)
        a = action[0]

        # v5 actions are exponential avoidance → map back to linear weights
        # for backward compat: w_i ≈ exp(a_i) / e (normalised to [0, 2])
        def to_linear(av: float) -> float:
            return round(float(np.clip(math.exp(av) / math.e, 0.0, 2.0)), 4)

        weights = WeightOutput6D(
            w_traffic    = to_linear(float(a[0])),
            w_weather    = to_linear(float(a[1])),
            w_congestion = to_linear(float(a[2])),
            w_priority   = to_linear(float(a[3])),
        )
        confidence = _compute_confidence([weights.w_traffic, weights.w_weather,
                                          weights.w_congestion, weights.w_priority])
    else:
        weights = WeightOutput6D(
            w_traffic    = round(min(2.0, STUB_WEIGHTS_6D["w_traffic"]
                                     + req.state.traffic * 0.5), 4),
            w_weather    = round(min(2.0, STUB_WEIGHTS_6D["w_weather"]
                                     + req.state.weather * 0.8), 4),
            w_congestion = round(min(2.0, STUB_WEIGHTS_6D["w_congestion"]
                                     + req.state.congestion * 0.4), 4),
            w_priority   = round(min(2.0, STUB_WEIGHTS_6D["w_priority"]
                                     + req.state.priority_norm * 0.3), 4),
        )
        confidence = 0.60

    inference_ms = round((time.time() - t0) * 1000, 2)
    _record_history(request_id, req.state.__dict__, weights.__dict__,
                    confidence, inference_ms)

    print(f"  /rl/weights [legacy] | mode={mode} | "
          f"t={req.state.traffic:.2f} w={req.state.weather:.2f} "
          f"c={req.state.congestion:.2f} → "
          f"[{weights.w_traffic:.2f},{weights.w_weather:.2f},"
          f"{weights.w_congestion:.2f}] | {inference_ms:.1f}ms")

    return RLWeightResponse(
        request_id    = request_id,
        weights       = weights,
        confidence    = confidence,
        model_version = model_version,
        mode          = mode,
        inference_ms  = inference_ms,
    )


@app.post("/predict/preemptive-weights", response_model=PreemptiveWeightResponse)
def predict_preemptive_weights(req: PreemptiveWeightRequest):
    """
    Full 15-D preemptive weight prediction endpoint.

    Returns exponential avoidance factors (w_traffic_avoid, w_weather_avoid,
    w_congestion_avoid, w_urgency) plus an is_preemptive flag that indicates
    whether the agent is reacting to the current state or anticipating future risk.

    The is_preemptive flag is True when:
        lookahead_composite > current_composite + ε
        OR bottleneck_ahead_prob > ALERT threshold

    This signal is used by the frontend to display "PREEMPTIVE REROUTE ACTIVE"
    vs "REACTIVE REROUTE ACTIVE" on the dispatcher dashboard.
    """
    request_id = req.request_id or str(uuid.uuid4())
    t0 = time.time()

    s = req.state  # shorthand

    if mode == "live" and model is not None and model_dims == 15:
        state_arr = np.array([
            s.traffic, s.weather, s.congestion,
            s.d_traffic, s.d_weather, s.d_congestion,
            s.lookahead_composite, s.lookahead_worsening,
            s.priority_norm, s.distance_remaining_norm,
            s.time_of_day_norm, s.elapsed_norm,
            s.bottleneck_ahead_prob, s.alt_route_advantage,
            s.cargo_spoilage_acc,
        ], dtype=np.float32).reshape(1, -1)

        action, _ = model.predict(state_arr, deterministic=True)
        a = action[0]
        weights = WeightOutput15D(
            w_traffic_avoid    = round(float(np.clip(a[0], 0.0, 2.0)), 4),
            w_weather_avoid    = round(float(np.clip(a[1], 0.0, 2.0)), 4),
            w_congestion_avoid = round(float(np.clip(a[2], 0.0, 2.0)), 4),
            w_urgency          = round(float(np.clip(a[3], 0.0, 2.0)), 4),
        )
        confidence = _compute_confidence([
            weights.w_traffic_avoid, weights.w_weather_avoid,
            weights.w_congestion_avoid, weights.w_urgency,
        ])

    elif mode == "live" and model is not None and model_dims == 6:
        # v4 model loaded — best-effort mapping
        leg_req = RLWeightRequest(
            request_id=request_id,
            state=StateVector6D(
                traffic=s.traffic, weather=s.weather,
                congestion=s.congestion, priority_norm=s.priority_norm,
                distance_remaining_norm=s.distance_remaining_norm,
                time_of_day_norm=s.time_of_day_norm,
            )
        )
        leg_resp = predict_weights_legacy(leg_req)
        w = leg_resp.weights
        weights = WeightOutput15D(
            w_traffic_avoid    = w.w_traffic,
            w_weather_avoid    = w.w_weather,
            w_congestion_avoid = w.w_congestion,
            w_urgency          = w.w_priority,
        )
        confidence = leg_resp.confidence * 0.85  # lower confidence for adapted model

    else:
        # Stub: heuristic based on gradients and lookahead
        # If d_weather > 0 and lookahead is bad → pre-emptively boost weather avoidance
        gradient_boost_t = max(0.0, s.d_traffic) * 2.5
        gradient_boost_w = max(0.0, s.d_weather) * 3.0
        gradient_boost_c = max(0.0, s.d_congestion) * 2.0
        bottleneck_boost  = s.bottleneck_ahead_prob * 1.5
        lookahead_boost   = max(0.0, s.lookahead_composite - 0.4) * 2.0

        weights = WeightOutput15D(
            w_traffic_avoid    = round(min(2.0, STUB_WEIGHTS_15D["w_traffic_avoid"]
                                          + gradient_boost_t + s.traffic * 0.3), 4),
            w_weather_avoid    = round(min(2.0, STUB_WEIGHTS_15D["w_weather_avoid"]
                                          + gradient_boost_w + lookahead_boost), 4),
            w_congestion_avoid = round(min(2.0, STUB_WEIGHTS_15D["w_congestion_avoid"]
                                          + gradient_boost_c), 4),
            w_urgency          = round(min(2.0, STUB_WEIGHTS_15D["w_urgency"]
                                          + bottleneck_boost
                                          + s.priority_norm * 0.4), 4),
        )
        confidence = 0.58

    inference_ms = round((time.time() - t0) * 1000, 2)

    # ── Preemptive flag ───────────────────────────────────────
    current_composite = (s.traffic * 0.35 + s.weather * 0.40 + s.congestion * 0.25)
    is_preemptive = (
        s.lookahead_composite > current_composite + 0.08
        or s.bottleneck_ahead_prob >= ALERT_BOTTLENECK_THRESHOLD
        or s.d_weather > 0.05
        or s.d_traffic > 0.06
    )

    # ── Dispatcher alert text ─────────────────────────────────
    alert = None
    if s.bottleneck_ahead_prob >= ALERT_BOTTLENECK_THRESHOLD:
        alert = (
            f"⚠️ BOTTLENECK PREDICTED: {s.bottleneck_ahead_prob*100:.0f}% probability "
            f"of severe congestion ahead. Weather gradient: {s.d_weather:+.3f}/tick, "
            f"Traffic gradient: {s.d_traffic:+.3f}/tick. "
            f"Recommend preemptive reroute via alternate corridor."
        )
    elif is_preemptive and s.lookahead_composite > 0.65:
        alert = (
            f"⚡ PREEMPTIVE REROUTE: Risk forecast ({s.lookahead_composite:.2f}) "
            f"exceeds current conditions ({current_composite:.2f}). "
            f"Rerouting before cascade reaches shipment."
        )

    _record_history(request_id, s.__dict__, weights.__dict__,
                    confidence, inference_ms,
                    extra={"is_preemptive": is_preemptive,
                           "bottleneck_prob": s.bottleneck_ahead_prob})

    print(f"  /predict/preemptive | mode={mode} | "
          f"is_preemptive={is_preemptive} | "
          f"bottleneck={s.bottleneck_ahead_prob:.2f} | "
          f"lookahead={s.lookahead_composite:.2f} → "
          f"avoid=[{weights.w_traffic_avoid:.2f},{weights.w_weather_avoid:.2f},"
          f"{weights.w_congestion_avoid:.2f}] | {inference_ms:.1f}ms")

    return PreemptiveWeightResponse(
        request_id    = request_id,
        weights       = weights,
        confidence    = confidence,
        model_version = model_version,
        mode          = mode,
        inference_ms  = inference_ms,
        is_preemptive = is_preemptive,
        alert         = alert,
    )


@app.post("/rl/weights/batch")
def predict_batch(requests: List[RLWeightRequest]):
    """Batch legacy predictions."""
    return [predict_weights_legacy(r) for r in requests]


@app.get("/rl/history")
def get_history(limit: int = 50):
    """Return recent predictions for the RL insights panel."""
    limit  = min(limit, len(prediction_history))
    recent = list(prediction_history)[-limit:]
    return {
        "total_predictions": len(prediction_history),
        "returned":          limit,
        "mode":              mode,
        "model_version":     model_version,
        "predictions":       recent,
    }


@app.get("/rl/disruption-alerts")
def get_disruption_alerts():
    """
    Scan recent prediction history for high bottleneck_prob signals and return
    structured alert payloads for the generative AI alert layer.

    The Spring Boot backend calls this endpoint periodically; an LLM then
    translates the structured data into human-readable dispatcher notifications.
    """
    alerts = []
    for entry in list(prediction_history):
        extra = entry.get("extra", {})
        if extra.get("bottleneck_prob", 0.0) >= ALERT_BOTTLENECK_THRESHOLD:
            alerts.append({
                "timestamp":     entry["timestamp"],
                "request_id":    entry["request_id"],
                "shipment_id":   entry.get("shipment_id"),
                "bottleneck_prob": extra["bottleneck_prob"],
                "is_preemptive": extra.get("is_preemptive", False),
                "state_snapshot": entry["state"],
                "weights_issued": entry["weights"],
                "confidence":    entry["confidence"],
            })

    return {
        "alert_count":  len(alerts),
        "threshold":    ALERT_BOTTLENECK_THRESHOLD,
        "alerts":       alerts,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _compute_confidence(weight_values: List[float]) -> float:
    """
    Confidence heuristic: how decisive is the model?
    High-magnitude weights (near 0 or near 2) indicate strong convictions.
    """
    decisiveness = sum(min(abs(w), abs(2.0 - w)) for w in weight_values)
    return round(max(0.50, 1.0 - decisiveness / len(weight_values) / 2.0), 3)


def _record_history(
    request_id: str,
    state: dict,
    weights: dict,
    confidence: float,
    inference_ms: float,
    extra: Optional[dict] = None,
):
    prediction_history.append({
        "request_id":  request_id,
        "timestamp":   time.time(),
        "state":       {k: round(float(v), 4) for k, v in state.items()
                        if isinstance(v, (int, float))},
        "weights":     {k: round(float(v), 4) for k, v in weights.items()},
        "confidence":  confidence,
        "mode":        mode,
        "inference_ms":inference_ms,
        "extra":       extra or {},
    })


# ─────────────────────────────────────────────────────────────────────────────
# Run
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)
