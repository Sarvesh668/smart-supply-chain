"""
supply_chain.py — Preemptive A* Routing Engine (v5)

Microservice on Port 8002.  Key upgrades over v4:

  1. A* heuristic h(n) is no longer pure Haversine.  It is augmented with
     the RL agent's predicted risk at the neighbour node, blending spatial
     proximity with temporal risk foresight.  Formally:

         h(n) = α × haversine(n, goal)  +  β × lookahead_risk(n)

     where α=0.7, β=0.3 and lookahead_risk uses RiskOverlay.get_lookahead().

  2. A background asyncio task calls risk_overlay.tick() every TICK_INTERVAL
     seconds so the live risk map evolves while the server is running.

  3. New endpoint POST /predict/preemptive-weights accepts a full graph-state
     payload and calls the RL service for predictive avoidance weights.

  4. WebSocket /ws/risk-stream pushes live heatmap deltas to the frontend
     every TICK_INTERVAL seconds (no polling needed).

  5. GET /risk/forecast returns a N-tick lookahead heatmap for the frontend
     3D Digital Twin renderer.

Ports:
    8002 — This routing service
    8001 — RL weight service (called via httpx)
"""

import asyncio
import heapq
import json
import math
import os
import time
import uuid
from typing import Any, Dict, List, Optional, Set, Tuple

import networkx as nx
import osmnx as ox
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn

try:
    import httpx
    _HTTPX_AVAILABLE = True
except ImportError:
    _HTTPX_AVAILABLE = False
    print("  [WARN] httpx not installed — RL service integration disabled")

from risk_overlay import RiskOverlay, SEVERITY_THRESH

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

GRAPH_FILE       = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ncr_corridor.graphml")
RISK_SCALE       = 3.0
HEURISTIC_ALPHA  = 0.70    # Weight for Haversine component in h(n)
HEURISTIC_BETA   = 0.30    # Weight for lookahead risk component in h(n)
LOOKAHEAD_TICKS  = 6       # How many ticks ahead the heuristic projects
TICK_INTERVAL    = 15.0    # Seconds between background risk ticks
RL_SERVICE_URL   = os.getenv("RL_SERVICE_URL", "http://localhost:8001")

# ─────────────────────────────────────────────────────────────────────────────
# Pydantic Models
# ─────────────────────────────────────────────────────────────────────────────

class Coordinate(BaseModel):
    lat: float = Field(..., ge=-90,   le=90)
    lon: float = Field(..., ge=-180,  le=180)

class PreemptiveWeights(BaseModel):
    """Extended weight set returned by the v5 RL service."""
    w_traffic_avoid:    float = Field(default=0.8,  ge=0.0, le=2.0)
    w_weather_avoid:    float = Field(default=1.0,  ge=0.0, le=2.0)
    w_congestion_avoid: float = Field(default=0.5,  ge=0.0, le=2.0)
    w_urgency:          float = Field(default=1.0,  ge=0.0, le=2.0)

class RouteRequest(BaseModel):
    origin:      Coordinate
    destination: Coordinate
    weights:     PreemptiveWeights = Field(default_factory=PreemptiveWeights)
    priority:    int = Field(default=5, ge=1, le=10)
    use_foresight: bool = Field(
        default=True,
        description="If True, h(n) includes the lookahead risk term"
    )

class RoutePoint(BaseModel):
    lat: float
    lon: float

class RouteResponse(BaseModel):
    route_id:          str
    polyline:          List[RoutePoint]
    eta_minutes:       float
    total_distance_km: float
    cost_score:        float
    weights_used:      dict
    node_count:        int
    requires_approval: bool
    high_risk_segments: int
    reason:            Optional[str] = None

class DemoRequest(BaseModel):
    inject_weather:    bool  = True
    weather_lat:       float = 28.54
    weather_lon:       float = 77.12
    weather_severity:  float = Field(default=0.85, ge=0.0, le=1.0)
    origin:            Coordinate = Field(default_factory=lambda: Coordinate(lat=28.5220, lon=77.2800))
    destination:       Coordinate = Field(default_factory=lambda: Coordinate(lat=28.3540, lon=76.9350))
    priority:          int = 9
    schedule_future:   bool = Field(
        default=True,
        description="Also schedule a second disruption 5 ticks in the future"
    )

class FutureDisruptionRequest(BaseModel):
    disruption_type: str  = Field(..., pattern="^(weather|traffic)$")
    center_lat:      float
    center_lon:      float
    ticks_from_now:  int  = Field(default=5, ge=1, le=60)
    radius_km:       float= Field(default=15.0, ge=1.0, le=50.0)
    severity:        float= Field(default=0.85, ge=0.0, le=1.0)

class PreemptiveWeightRequest(BaseModel):
    """Full graph-state payload for /predict/preemptive-weights."""
    shipment_id:             Optional[str]  = None
    origin:                  Coordinate
    destination:             Coordinate
    priority:                int            = Field(default=5, ge=1, le=10)
    current_traffic:         float          = Field(default=0.3, ge=0.0, le=1.0)
    current_weather:         float          = Field(default=0.2, ge=0.0, le=1.0)
    current_congestion:      float          = Field(default=0.2, ge=0.0, le=1.0)
    d_traffic:               float          = Field(default=0.0)
    d_weather:               float          = Field(default=0.0)
    d_congestion:            float          = Field(default=0.0)
    lookahead_composite:     float          = Field(default=0.3, ge=0.0, le=1.0)
    bottleneck_ahead_prob:   float          = Field(default=0.0, ge=0.0, le=1.0)
    distance_remaining_norm: float          = Field(default=1.0, ge=0.0, le=1.0)
    time_of_day_norm:        float          = Field(default=0.5, ge=0.0, le=1.0)


# ─────────────────────────────────────────────────────────────────────────────
# Preemptive A* Routing Engine
# ─────────────────────────────────────────────────────────────────────────────

class PreemptiveRoutingEngine:
    """
    A* pathfinder with a temporally-augmented heuristic.

    The key innovation: h(n) = α·haversine(n,goal) + β·lookahead_risk(n)

    This biases the search away from nodes that are *currently fine* but
    are projected to become bottlenecks by the time the truck arrives.
    Routes that look equivalent by distance are disambiguated by future risk.
    """

    def __init__(self, graphml_path: str):
        print(f"  Loading graph from {graphml_path}...")
        t0 = time.time()
        self.G: nx.MultiDiGraph = ox.load_graphml(graphml_path)
        print(f"  Graph loaded: {self.G.number_of_nodes():,} nodes, "
              f"{self.G.number_of_edges():,} edges ({time.time()-t0:.1f}s)")

        print("  Generating risk overlay...")
        self.risk_overlay = RiskOverlay(self.G)
        summary = self.risk_overlay.get_corridor_summary()
        print(f"  Baseline risk — traffic:{summary['traffic']:.2f} "
              f"weather:{summary['weather']:.2f} "
              f"congestion:{summary['congestion']:.2f}")

        # Cache goal coordinates per search (set in run_astar, used in heuristic)
        self._goal_lat = 0.0
        self._goal_lon = 0.0

    # ──────────────────────────────────────────────────────────
    # Core A* with Preemptive Heuristic
    # ──────────────────────────────────────────────────────────

    def run_astar(
        self,
        start_node:     int,
        goal_node:      int,
        weights:        PreemptiveWeights,
        priority:       int,
        use_foresight:  bool = True,
    ) -> Tuple[Optional[List[int]], Optional[float], int]:
        """
        Run A* and return (path, total_cost, high_risk_segment_count).

        The heuristic h(n) optionally includes a lookahead risk term β·risk,
        which encodes the RL agent's foresight into the search direction.
        """
        self._goal_lat = self.G.nodes[goal_node]["y"]
        self._goal_lon = self.G.nodes[goal_node]["x"]

        counter   = 0
        start_h   = self._heuristic(start_node, weights, priority, use_foresight)
        open_heap = [(start_h, counter, 0.0, start_node, [])]
        best_g:  Dict[int, float] = {}
        high_risk_count = 0

        while open_heap:
            f, _, g, node, path = heapq.heappop(open_heap)

            if node in best_g and best_g[node] <= g:
                continue
            best_g[node] = g
            path = path + [node]

            if node == goal_node:
                return path, g, high_risk_count

            for nbr in self.G.successors(node):
                if nbr in best_g:
                    continue

                edge_keys = self.G[node][nbr]
                best_key  = min(edge_keys, key=lambda k: edge_keys[k].get("length", 1e9))
                edata     = edge_keys[best_key]

                edge_cost, is_high_risk = self._edge_cost(
                    node, nbr, best_key, edata, weights, priority
                )
                if is_high_risk:
                    high_risk_count += 1

                new_g = g + edge_cost
                h     = self._heuristic(nbr, weights, priority, use_foresight)
                counter += 1
                heapq.heappush(open_heap, (new_g + h, counter, new_g, nbr, path))

        return None, None, 0

    def _edge_cost(
        self,
        u: int, v: int, key: int,
        edata: dict,
        weights: PreemptiveWeights,
        priority: int,
    ) -> Tuple[float, bool]:
        """
        Compute the g-cost for traversing edge (u,v).

        Uses exponential avoidance scaling: avoid_scale(w) = e^w
        so the agent's learned action directly amplifies the penalty
        in a non-linear way (small action changes near 0 matter more).

        Returns (cost, is_high_risk).
        """
        base_km = edata.get("length", 100) / 1000.0
        risk    = self.risk_overlay.get_edge_risk(u, v, key)

        # Exponential avoidance — mirrors the RL environment's action semantics
        avoid_t = math.exp(weights.w_traffic_avoid)
        avoid_w = math.exp(weights.w_weather_avoid)
        avoid_c = math.exp(weights.w_congestion_avoid)

        penalty = (
            risk["traffic"]    * avoid_t
            + risk["weather"]  * avoid_w
            + risk["congestion"] * avoid_c
        )
        priority_scaler = 1.0 + (priority / 10.0) * weights.w_urgency
        cost = base_km + penalty * priority_scaler * RISK_SCALE

        is_high_risk = risk["composite"] >= SEVERITY_THRESH
        return cost, is_high_risk

    def _heuristic(
        self,
        node:          int,
        weights:       PreemptiveWeights,
        priority:      int,
        use_foresight: bool,
    ) -> float:
        """
        Temporally-augmented A* heuristic.

        h(n) = α × haversine(n, goal) + β × lookahead_risk_penalty(n)

        The lookahead term steers the search away from nodes that are
        projected to be bottlenecks when the truck arrives there,
        even if they look clear right now.
        """
        ndata   = self.G.nodes[node]
        h_dist  = self._haversine(ndata["y"], ndata["x"],
                                  self._goal_lat, self._goal_lon) / 1000.0

        if not use_foresight:
            return HEURISTIC_ALPHA * h_dist

        # Lookahead risk: sample the node's outgoing edges
        risk_sum  = 0.0
        edge_cnt  = 0
        for nbr in self.G.successors(node):
            for k in self.G[node][nbr]:
                r = self.risk_overlay.get_lookahead(node, nbr, k, LOOKAHEAD_TICKS)
                risk_sum  += r["composite"]
                edge_cnt  += 1
                if edge_cnt >= 4:
                    break
            if edge_cnt >= 4:
                break

        avg_risk = (risk_sum / edge_cnt) if edge_cnt > 0 else 0.2
        # Scale lookahead penalty to same order of magnitude as distance
        risk_penalty = avg_risk * (1.0 + priority / 10.0) * RISK_SCALE * 3.0

        return HEURISTIC_ALPHA * h_dist + HEURISTIC_BETA * risk_penalty

    # ──────────────────────────────────────────────────────────
    # Path utilities
    # ──────────────────────────────────────────────────────────

    def snap(self, lat: float, lon: float) -> int:
        return ox.distance.nearest_nodes(self.G, X=lon, Y=lat)

    def path_to_polyline(self, path: List[int]) -> List[RoutePoint]:
        return [
            RoutePoint(lat=round(self.G.nodes[n]["y"], 6),
                       lon=round(self.G.nodes[n]["x"], 6))
            for n in path
        ]

    def path_distance_km(self, path: List[int]) -> float:
        total = 0.0
        for i in range(len(path) - 1):
            u, v   = path[i], path[i+1]
            keys   = self.G[u][v]
            best_k = min(keys, key=lambda k: keys[k].get("length", 1e9))
            total += keys[best_k].get("length", 0)
        return total / 1000.0

    def path_eta_minutes(self, path: List[int]) -> float:
        total_s = 0.0
        for i in range(len(path) - 1):
            u, v   = path[i], path[i+1]
            keys   = self.G[u][v]
            best_k = min(keys, key=lambda k: keys[k].get("length", 1e9))
            tt = keys[best_k].get("travel_time")
            if tt is not None:
                total_s += float(tt)
            else:
                length_m = float(keys[best_k].get("length", 500))
                total_s += (length_m / 1000.0) / 50.0 * 3600
        return round(total_s / 60.0, 1)

    @staticmethod
    def _haversine(lat1, lon1, lat2, lon2) -> float:
        R = 6_371_000
        dlat = math.radians(lat2 - lat1)
        dlon = math.radians(lon2 - lon1)
        a = (math.sin(dlat/2)**2
             + math.cos(math.radians(lat1))
             * math.cos(math.radians(lat2))
             * math.sin(dlon/2)**2)
        return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))


# ─────────────────────────────────────────────────────────────────────────────
# FastAPI Application
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Smart Supply Chain — Preemptive Routing Engine v5",
    description="Temporal-Spatial A* with RL foresight heuristic",
    version="5.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

engine:               Optional[PreemptiveRoutingEngine] = None
_ws_clients:          Set[WebSocket]                    = set()
_tick_task:           Optional[asyncio.Task]            = None


@app.on_event("startup")
async def startup():
    global engine, _tick_task

    print("\n" + "=" * 65)
    print("  Smart Supply Chain — Preemptive Routing Engine v5.0")
    print("=" * 65)

    if not os.path.exists(GRAPH_FILE):
        raise RuntimeError(
            f"Graph file not found: {GRAPH_FILE}\n"
            "Run download_graph.py first."
        )

    engine = PreemptiveRoutingEngine(GRAPH_FILE)

    # Start background risk-tick task
    _tick_task = asyncio.create_task(_background_tick_loop())
    print(f"  [OK] Background tick loop started (interval={TICK_INTERVAL}s)")
    print("=" * 65 + "\n")


@app.on_event("shutdown")
async def shutdown():
    if _tick_task:
        _tick_task.cancel()


# ──────────────────────────────────────────────────────────
# Background tick loop
# ──────────────────────────────────────────────────────────

async def _background_tick_loop():
    """
    Runs forever.  Every TICK_INTERVAL seconds:
      1. Advances the risk overlay by one tick (cascade physics).
      2. Broadcasts a lightweight heatmap delta to all connected WebSocket clients.
    """
    while True:
        await asyncio.sleep(TICK_INTERVAL)
        if engine is None:
            continue
        try:
            tick = engine.risk_overlay.tick()
            summary = engine.risk_overlay.get_corridor_summary()
            zones   = engine.risk_overlay.get_high_risk_zones(threshold=0.60)[:20]

            payload = json.dumps({
                "type":    "risk_tick",
                "tick":    tick,
                "summary": summary,
                "zones":   zones,
            })

            dead = set()
            for ws in _ws_clients:
                try:
                    await ws.send_text(payload)
                except Exception:
                    dead.add(ws)
            _ws_clients.difference_update(dead)
        except Exception as e:
            print(f"  [TICK ERROR] {e}")


# ──────────────────────────────────────────────────────────
# WebSocket — live risk stream
# ──────────────────────────────────────────────────────────

@app.websocket("/ws/risk-stream")
async def ws_risk_stream(ws: WebSocket):
    """
    Pushes live risk heatmap deltas to the frontend every TICK_INTERVAL seconds.
    The 3D Digital Twin subscribes here to render cascading risk animations.
    """
    await ws.accept()
    _ws_clients.add(ws)
    try:
        # Send current state immediately on connect
        if engine:
            summary = engine.risk_overlay.get_corridor_summary()
            zones   = engine.risk_overlay.get_high_risk_zones(threshold=0.55)[:30]
            await ws.send_text(json.dumps({
                "type": "initial_state", "summary": summary, "zones": zones
            }))
        while True:
            # Keep connection alive; data is pushed by the tick loop
            await ws.receive_text()
    except WebSocketDisconnect:
        _ws_clients.discard(ws)


# ──────────────────────────────────────────────────────────
# REST Endpoints
# ──────────────────────────────────────────────────────────

@app.get("/health")
def health():
    if engine is None:
        raise HTTPException(503, "Engine not initialised")
    return {
        "status":      "healthy",
        "graph_nodes": engine.G.number_of_nodes(),
        "graph_edges": engine.G.number_of_edges(),
        "risk":        engine.risk_overlay.get_corridor_summary(),
        "ws_clients":  len(_ws_clients),
    }


@app.post("/route", response_model=RouteResponse)
def compute_route(req: RouteRequest):
    """
    Compute an optimised preemptive route using A* with temporal foresight.
    """
    if engine is None:
        raise HTTPException(503, "Engine not initialised")

    try:
        start = engine.snap(req.origin.lat, req.origin.lon)
        goal  = engine.snap(req.destination.lat, req.destination.lon)
    except Exception as e:
        raise HTTPException(400, f"Cannot snap coordinates: {e}")

    if start == goal:
        raise HTTPException(400, "Origin and destination snap to the same node.")

    t0 = time.time()
    path, cost, high_risk_count = engine.run_astar(
        start, goal, req.weights, req.priority, req.use_foresight
    )
    elapsed_ms = (time.time() - t0) * 1000

    if path is None:
        raise HTTPException(404, "No path found between the given coordinates.")

    polyline    = engine.path_to_polyline(path)
    dist_km     = engine.path_distance_km(path)
    eta_minutes = engine.path_eta_minutes(path)
    requires_approval = cost > 15.0 or req.priority >= 8

    print(f"  /route | {elapsed_ms:.0f}ms | {len(path)} nodes | "
          f"{dist_km:.1f} km | ETA {eta_minutes:.0f} min | "
          f"cost {cost:.2f} | high-risk segs {high_risk_count}")

    return RouteResponse(
        route_id          = f"ROUTE-{start}-{goal}-{int(time.time())}",
        polyline          = polyline,
        eta_minutes       = eta_minutes,
        total_distance_km = round(dist_km, 2),
        cost_score        = round(cost, 4),
        weights_used      = req.weights.model_dump(),
        node_count        = len(path),
        requires_approval = requires_approval,
        high_risk_segments= high_risk_count,
    )


@app.post("/predict/preemptive-weights")
async def predict_preemptive_weights(req: PreemptiveWeightRequest):
    """
    Call the RL service with a full graph-state vector (15-D) and return
    the preemptive avoidance weights.

    This endpoint is the key integration point between the routing engine
    and the RL brain.  The Spring Boot backend calls this before routing.
    """
    if engine is None:
        raise HTTPException(503, "Engine not initialised")

    # Build the 6-D state vector for the RL service (backward-compatible)
    state = {
        "traffic":                req.current_traffic,
        "weather":                req.current_weather,
        "congestion":             req.current_congestion,
        "priority_norm":          req.priority / 10.0,
        "distance_remaining_norm": req.distance_remaining_norm,
        "time_of_day_norm":       req.time_of_day_norm,
    }

    rl_response = None
    if _HTTPX_AVAILABLE:
        async with httpx.AsyncClient(timeout=5.0) as client:
            try:
                resp = await client.post(
                    f"{RL_SERVICE_URL}/rl/weights",
                    json={"state": state, "shipment_id": req.shipment_id}
                )
                resp.raise_for_status()
                rl_response = resp.json()
            except Exception as e:
                print(f"  [WARN] RL service call failed: {e}")

    if rl_response:
        w = rl_response["weights"]
        weights = PreemptiveWeights(
            w_traffic_avoid    = w.get("w_traffic",    0.8),
            w_weather_avoid    = w.get("w_weather",    1.0),
            w_congestion_avoid = w.get("w_congestion", 0.5),
            w_urgency          = w.get("w_priority",   1.0),
        )
        mode       = rl_response.get("mode", "live")
        confidence = rl_response.get("confidence", 0.7)
    else:
        # Heuristic fallback: scale by gradient direction
        weights = PreemptiveWeights(
            w_traffic_avoid    = min(2.0, 0.8  + max(0.0, req.d_traffic)    * 3.0),
            w_weather_avoid    = min(2.0, 1.0  + max(0.0, req.d_weather)    * 3.5),
            w_congestion_avoid = min(2.0, 0.5  + max(0.0, req.d_congestion) * 2.5),
            w_urgency          = min(2.0, 0.9  + req.bottleneck_ahead_prob   * 1.2),
        )
        mode       = "heuristic-fallback"
        confidence = 0.55

    # Enrich with current lookahead zones
    high_risk_zones = engine.risk_overlay.get_high_risk_zones(threshold=0.62)[:10]

    return {
        "shipment_id":  req.shipment_id,
        "weights":      weights.model_dump(),
        "mode":         mode,
        "confidence":   confidence,
        "high_risk_zones": high_risk_zones,
        "lookahead_summary": {
            "composite":         req.lookahead_composite,
            "bottleneck_prob":   req.bottleneck_ahead_prob,
            "d_traffic":         req.d_traffic,
            "d_weather":         req.d_weather,
        },
    }


@app.post("/route/demo")
def golden_path_demo(req: DemoRequest = DemoRequest()):
    """
    Preemptive Golden Path Demo:
    1. Compute baseline route.
    2. Schedule a future disruption (so agent can see it coming).
    3. Tick the risk engine forward.
    4. Compute rerouted path with preemptive weights.
    5. Return side-by-side comparison.
    """
    if engine is None:
        raise HTTPException(503, "Engine not initialised")

    engine.risk_overlay.reset_to_baseline()

    start = engine.snap(req.origin.lat, req.origin.lon)
    goal  = engine.snap(req.destination.lat, req.destination.lon)

    # ── Baseline ─────────────────────────────────────────────
    baseline_w = PreemptiveWeights()
    path_b, cost_b, _ = engine.run_astar(start, goal, baseline_w, req.priority, False)
    if path_b is None:
        raise HTTPException(404, "No baseline path found")

    poly_b  = engine.path_to_polyline(path_b)
    dist_b  = engine.path_distance_km(path_b)
    eta_b   = engine.path_eta_minutes(path_b)

    # ── Inject immediate weather + schedule future intensification ──
    if req.inject_weather:
        engine.risk_overlay.inject_weather_event(
            req.weather_lat, req.weather_lon,
            radius_km=25.0, severity=req.weather_severity
        )
    if req.schedule_future:
        engine.risk_overlay.schedule_disruption(
            "weather",
            center_lat    = req.weather_lat - 0.05,
            center_lon    = req.weather_lon - 0.08,
            ticks_from_now= 5,
            radius_km     = 18.0,
            severity      = min(1.0, req.weather_severity + 0.10),
        )
        # Advance a few ticks so gradients build up
        for _ in range(3):
            engine.risk_overlay.tick()

    # ── Preemptive weights (from RL service or heuristic) ────
    rl_mode       = "fallback"
    rl_confidence = 0.0
    summary       = engine.risk_overlay.get_corridor_summary()

    reroute_w = PreemptiveWeights(
        w_traffic_avoid    = 0.7,
        w_weather_avoid    = min(2.0, 1.2 + req.weather_severity * 0.8),
        w_congestion_avoid = 0.55,
        w_urgency          = min(2.0, 0.9 + req.priority / 10.0),
    )

    if _HTTPX_AVAILABLE:
        try:
            import httpx as _httpx
            rl_state = {
                "state": {
                    "traffic":                 summary["traffic"],
                    "weather":                 min(1.0, req.weather_severity),
                    "congestion":              summary["congestion"],
                    "priority_norm":           req.priority / 10.0,
                    "distance_remaining_norm": 0.8,
                    "time_of_day_norm":        0.5,
                }
            }
            resp = _httpx.post(f"{RL_SERVICE_URL}/rl/weights", json=rl_state, timeout=5.0)
            resp.raise_for_status()
            data = resp.json()
            w    = data["weights"]
            reroute_w   = PreemptiveWeights(
                w_traffic_avoid    = w.get("w_traffic",    0.8),
                w_weather_avoid    = w.get("w_weather",    1.0),
                w_congestion_avoid = w.get("w_congestion", 0.5),
                w_urgency          = w.get("w_priority",   1.0),
            )
            rl_mode       = data.get("mode", "live")
            rl_confidence = data.get("confidence", 0.0)
        except Exception as e:
            print(f"  [WARN] RL service unavailable: {e}")

    path_r, cost_r, hr_count = engine.run_astar(
        start, goal, reroute_w, req.priority, use_foresight=True
    )
    if path_r is None:
        raise HTTPException(404, "No rerouted path found")

    poly_r = engine.path_to_polyline(path_r)
    dist_r = engine.path_distance_km(path_r)
    eta_r  = engine.path_eta_minutes(path_r)

    cost_delta_pct = (cost_r - cost_b) / max(cost_b, 1e-6) * 100
    high_risk_zones = engine.risk_overlay.get_high_risk_zones(0.62)[:15]

    return {
        "scenario": "Preemptive Golden Path — Okhla → Manesar (NCR)",
        "weather_event": {
            "injected":   req.inject_weather,
            "location":   {"lat": req.weather_lat, "lon": req.weather_lon},
            "severity":   req.weather_severity,
            "future_disruption_scheduled": req.schedule_future,
        },
        "baseline_route": {
            "polyline":    [p.model_dump() for p in poly_b],
            "eta_minutes": eta_b,
            "distance_km": round(dist_b, 2),
            "cost_score":  round(cost_b, 4),
            "weights":     baseline_w.model_dump(),
            "node_count":  len(path_b),
        },
        "rerouted_route": {
            "polyline":          [p.model_dump() for p in poly_r],
            "eta_minutes":       eta_r,
            "distance_km":       round(dist_r, 2),
            "cost_score":        round(cost_r, 4),
            "weights":           reroute_w.model_dump(),
            "node_count":        len(path_r),
            "high_risk_segments": hr_count,
        },
        "comparison": {
            "cost_delta_percent":  round(cost_delta_pct, 1),
            "eta_delta_minutes":   round(eta_r - eta_b, 1),
            "distance_delta_km":   round(dist_r - dist_b, 2),
            "route_changed":       path_b != path_r,
            "reason": (
                f"Preemptive reroute: projected cascade at NH-48 tick+5 "
                f"avoided. Alt route adds {round(eta_r-eta_b,0):.0f} min "
                f"but eliminates {hr_count} high-risk segments."
                if path_b != path_r
                else "Route unchanged — projected risk below reroute threshold."
            ),
        },
        "rl_service":             {"mode": rl_mode, "confidence": rl_confidence},
        "rl_weights_after_event": reroute_w.model_dump(),
        "high_risk_zones":        high_risk_zones,
        "risk_summary":           summary,
        "requires_approval":      req.priority >= 8,
    }


@app.post("/route/demo-visual")
def golden_path_demo_visual(req: DemoRequest = DemoRequest()):
    """GeoJSON FeatureCollection version of /route/demo for direct Maplibre rendering."""
    demo = golden_path_demo(req)

    def to_coords(polyline):
        return [[p["lon"], p["lat"]] for p in polyline]

    features = [
        {
            "type": "Feature",
            "properties": {
                "route_type": "baseline", "color": "#3b82f6",
                "eta_minutes": demo["baseline_route"]["eta_minutes"],
                "distance_km": demo["baseline_route"]["distance_km"],
                "cost_score":  demo["baseline_route"]["cost_score"],
            },
            "geometry": {"type": "LineString",
                         "coordinates": to_coords(demo["baseline_route"]["polyline"])},
        },
        {
            "type": "Feature",
            "properties": {
                "route_type": "rerouted",
                "color": "#10b981" if demo["comparison"]["route_changed"] else "#ef4444",
                "eta_minutes": demo["rerouted_route"]["eta_minutes"],
                "distance_km": demo["rerouted_route"]["distance_km"],
                "cost_score":  demo["rerouted_route"]["cost_score"],
                "high_risk_segments": demo["rerouted_route"]["high_risk_segments"],
            },
            "geometry": {"type": "LineString",
                         "coordinates": to_coords(demo["rerouted_route"]["polyline"])},
        },
        {
            "type": "Feature",
            "properties": {"feature_type": "weather_event",
                           "severity": req.weather_severity,
                           "radius_km": 25.0, "color": "#f59e0b"},
            "geometry": {"type": "Point",
                         "coordinates": [req.weather_lon, req.weather_lat]},
        },
    ] + [
        {
            "type": "Feature",
            "properties": {
                "feature_type": "high_risk_zone",
                "composite":    z["composite"],
                "traffic":      z["traffic"],
                "weather":      z["weather"],
            },
            "geometry": {"type": "Point", "coordinates": [z["lon"], z["lat"]]},
        }
        for z in demo.get("high_risk_zones", [])
    ]

    return {
        "type": "FeatureCollection",
        "features": features,
        "metadata": {
            "comparison":            demo["comparison"],
            "rl_service":            demo["rl_service"],
            "rl_weights_after_event":demo["rl_weights_after_event"],
            "risk_summary":          demo["risk_summary"],
            "requires_approval":     demo["requires_approval"],
        },
    }


@app.get("/risk/heatmap")
def risk_heatmap(grid_size: float = 0.01):
    """Grid-averaged risk scores for map heat-layer overlay."""
    if engine is None:
        raise HTTPException(503, "Engine not initialised")

    lats = [d["y"] for _, d in engine.G.nodes(data=True)]
    lons = [d["x"] for _, d in engine.G.nodes(data=True)]

    grid: Dict[Tuple, dict] = {}
    for (u, v, key), r in list(engine.risk_overlay._risk.items()):
        try:
            u_d, v_d = engine.G.nodes[u], engine.G.nodes[v]
            mid_lat  = (u_d["y"] + v_d["y"]) / 2
            mid_lon  = (u_d["x"] + v_d["x"]) / 2
        except KeyError:
            continue

        ck = (round(round(mid_lat / grid_size) * grid_size, 4),
              round(round(mid_lon / grid_size) * grid_size, 4))
        if ck not in grid:
            grid[ck] = {"t": 0.0, "w": 0.0, "c": 0.0, "n": 0}
        grid[ck]["t"] += r["traffic"]
        grid[ck]["w"] += r["weather"]
        grid[ck]["c"] += r["congestion"]
        grid[ck]["n"] += 1

    cells = []
    for (lat, lon), d in grid.items():
        n = d["n"]
        if n == 0:
            continue
        t, w, c = d["t"]/n, d["w"]/n, d["c"]/n
        cells.append({
            "lat": lat, "lon": lon,
            "traffic": round(t, 3), "weather": round(w, 3),
            "congestion": round(c, 3),
            "composite": round(t*0.35 + w*0.40 + c*0.25, 3),
            "edge_count": n,
        })

    return {
        "grid_size_deg": grid_size,
        "bounding_box":  {"min_lat": min(lats), "max_lat": max(lats),
                          "min_lon": min(lons), "max_lon": max(lons)},
        "total_cells":   len(cells),
        "tick":          engine.risk_overlay.get_corridor_summary()["tick"],
        "cells":         cells,
    }


@app.get("/risk/forecast")
def risk_forecast(ticks_ahead: int = 6, grid_size: float = 0.01):
    """
    Return a lookahead heatmap: what will the risk landscape look like
    `ticks_ahead` ticks from now?

    The 3D Digital Twin uses this to pre-render the incoming risk wave
    as an animated overlay, giving dispatchers a visual 6-minute warning.
    """
    if engine is None:
        raise HTTPException(503, "Engine not initialised")

    grid: Dict[Tuple, dict] = {}
    for (u, v, key) in list(engine.risk_overlay._risk.keys()):
        pred = engine.risk_overlay.get_lookahead(u, v, key, ticks_ahead)
        try:
            u_d, v_d = engine.G.nodes[u], engine.G.nodes[v]
            mid_lat  = (u_d["y"] + v_d["y"]) / 2
            mid_lon  = (u_d["x"] + v_d["x"]) / 2
        except KeyError:
            continue

        ck = (round(round(mid_lat / grid_size) * grid_size, 4),
              round(round(mid_lon / grid_size) * grid_size, 4))
        if ck not in grid:
            grid[ck] = {"t": 0.0, "w": 0.0, "c": 0.0, "n": 0}
        grid[ck]["t"] += pred["traffic"]
        grid[ck]["w"] += pred["weather"]
        grid[ck]["c"] += pred["congestion"]
        grid[ck]["n"] += 1

    cells = []
    for (lat, lon), d in grid.items():
        n = d["n"]
        if n == 0:
            continue
        t, w, c = d["t"]/n, d["w"]/n, d["c"]/n
        cells.append({
            "lat": lat, "lon": lon,
            "traffic": round(t, 3), "weather": round(w, 3),
            "congestion": round(c, 3),
            "composite": round(t*0.35 + w*0.40 + c*0.25, 3),
        })

    return {
        "ticks_ahead":   ticks_ahead,
        "grid_size_deg": grid_size,
        "total_cells":   len(cells),
        "cells":         cells,
    }


@app.post("/risk/inject/weather")
def inject_weather(lat: float, lon: float, radius_km: float = 15.0, severity: float = 0.85):
    if engine is None:
        raise HTTPException(503, "Engine not initialised")
    count = engine.risk_overlay.inject_weather_event(lat, lon, radius_km, severity)
    return {"status": "injected", "affected_edges": count,
            "summary": engine.risk_overlay.get_corridor_summary()}


@app.post("/risk/inject/traffic")
def inject_traffic(lat: float, lon: float, radius_km: float = 5.0, severity: float = 0.90):
    if engine is None:
        raise HTTPException(503, "Engine not initialised")
    count = engine.risk_overlay.inject_traffic_jam(lat, lon, radius_km, severity)
    return {"status": "injected", "affected_edges": count,
            "summary": engine.risk_overlay.get_corridor_summary()}


@app.post("/risk/schedule")
def schedule_disruption(req: FutureDisruptionRequest):
    """Schedule a future disruption N ticks from now."""
    if engine is None:
        raise HTTPException(503, "Engine not initialised")
    engine.risk_overlay.schedule_disruption(
        req.disruption_type, req.center_lat, req.center_lon,
        req.ticks_from_now, req.radius_km, req.severity
    )
    return {
        "status":       "scheduled",
        "fires_in_ticks": req.ticks_from_now,
        "current_tick": engine.risk_overlay.get_corridor_summary()["tick"],
    }


@app.post("/risk/reset")
def reset_risk():
    if engine is None:
        raise HTTPException(503, "Engine not initialised")
    engine.risk_overlay.reset_to_baseline()
    return {"status": "reset", "summary": engine.risk_overlay.get_corridor_summary()}


# ─────────────────────────────────────────────────────────────────────────────
# Run
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8002)
