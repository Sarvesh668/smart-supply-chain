"""
risk_overlay.py — Cascading Temporal Risk Engine (v5 — Preemptive Edition)

Architectural upgrade over v4:
  - Temporal dimension: a tick() method advances simulated time, causing risk
    scores to evolve and *spread* across the graph like a real bottleneck cascade.
  - Future disruption scheduling: inject a storm or jam that hasn't hit yet,
    so the RL agent can see it coming in the state vector.
  - Risk velocity: every edge carries a `d_traffic/dt` and `d_weather/dt` so
    the predictive agent can observe whether conditions are worsening or clearing.
  - Cascade physics: high-risk edges bleed penalty to graph neighbours using a
    diffusion equation, capped by road capacity and decay coefficient.
  - Thread-safe: all mutation happens inside _tick_lock so the FastAPI service
    can call tick() from a background task without data races.
"""

import math
import random
import hashlib
import threading
import time
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import networkx as nx


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

DIFFUSION_RATE   = 0.18   # Fraction of excess risk that bleeds to neighbours per tick
DECAY_RATE       = 0.06   # Natural risk decay per tick (roads clear over time)
SEVERITY_THRESH  = 0.70   # Minimum score that triggers cascade to neighbours
CASCADE_RADIUS   = 3      # Max hop depth for cascade propagation
TICK_SECONDS     = 60     # Simulated seconds per tick (1 tick ≈ 1 real minute)


# ─────────────────────────────────────────────────────────────────────────────
# Data classes (plain dicts for speed; typed for clarity in comments)
# ─────────────────────────────────────────────────────────────────────────────

def _blank_risk() -> dict:
    """Return a zero-initialised risk record for one edge."""
    return {
        "traffic":    0.0,   # Current traffic score  [0,1]
        "weather":    0.0,   # Current weather score  [0,1]
        "congestion": 0.0,   # Current congestion     [0,1]
        # Temporal gradients  (positive = worsening, negative = clearing)
        "d_traffic":    0.0,
        "d_weather":    0.0,
        "d_congestion": 0.0,
        # Composite for quick lookup
        "composite":  0.0,
    }


def _compute_composite(r: dict) -> float:
    return min(1.0, r["traffic"] * 0.35 + r["weather"] * 0.40 + r["congestion"] * 0.25)


# ─────────────────────────────────────────────────────────────────────────────
# RiskOverlay
# ─────────────────────────────────────────────────────────────────────────────

class RiskOverlay:
    """
    Per-edge risk engine with cascading temporal dynamics.

    Lifecycle
    ---------
    1.  __init__()          → baseline risk generated for every edge
    2.  schedule_disruption() → optionally queue future events
    3.  tick()              → advance time: apply decay, fire due disruptions,
                              run cascade diffusion, update gradients
    4.  get_edge_risk()     → O(1) lookup used by A* and RL step()
    5.  get_lookahead()     → returns predicted risk N ticks in the future
                              (used to build the RL agent's foresight state)
    """

    def __init__(self, graph: nx.MultiDiGraph, seed: int = 42):
        self.graph   = graph
        self.rng     = random.Random(seed)
        self._lock   = threading.Lock()

        # Primary risk store: edge key → risk dict
        self._risk: Dict[Tuple[int, int, int], dict] = {}

        # Baseline snapshot for reset / delta computation
        self._baseline: Dict[Tuple[int, int, int], dict] = {}

        # Node → list of incident edge keys (for cascade diffusion)
        self._node_edges: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)

        # Scheduled future disruptions
        # Each entry: {"fire_at_tick": int, "type": str, "params": dict}
        self._pending_disruptions: List[dict] = []

        # Wall-clock tick counter
        self._tick_count = 0

        # Previous tick risk snapshot for gradient computation
        self._prev_risk: Dict[Tuple[int, int, int], dict] = {}

        self._build_node_edge_index()
        self._generate_baseline_risk()

    # ──────────────────────────────────────────────────────────
    # Public API — Read
    # ──────────────────────────────────────────────────────────

    def get_edge_risk(self, u: int, v: int, key: int = 0) -> dict:
        """
        O(1) risk lookup for a single edge.

        Returns dict with traffic, weather, congestion, d_traffic, d_weather,
        d_congestion, composite.  Never raises KeyError — returns safe defaults.
        """
        with self._lock:
            return dict(self._risk.get((u, v, key), _blank_risk()))

    def get_lookahead(self, u: int, v: int, key: int = 0, ticks_ahead: int = 5) -> dict:
        """
        Predict edge risk N ticks into the future using current gradients.

        This is a linear extrapolation — good enough for the RL agent's
        foresight without the cost of running a full forward simulation.

        Returns a dict with the same keys as get_edge_risk().
        """
        with self._lock:
            r = dict(self._risk.get((u, v, key), _blank_risk()))

        # Linear projection using current velocity, clamped to [0, 1]
        pred = dict(r)
        pred["traffic"]    = max(0.0, min(1.0, r["traffic"]    + r["d_traffic"]    * ticks_ahead))
        pred["weather"]    = max(0.0, min(1.0, r["weather"]    + r["d_weather"]    * ticks_ahead))
        pred["congestion"] = max(0.0, min(1.0, r["congestion"] + r["d_congestion"] * ticks_ahead))
        pred["composite"]  = _compute_composite(pred)
        return pred

    def get_corridor_summary(self) -> dict:
        """Aggregate risk stats across all edges (used by API /health endpoint)."""
        with self._lock:
            if not self._risk:
                return {"traffic": 0.0, "weather": 0.0, "congestion": 0.0, "total_edges": 0}
            n = len(self._risk)
            vals = list(self._risk.values())

        tt = sum(r["traffic"]    for r in vals) / n
        tw = sum(r["weather"]    for r in vals) / n
        tc = sum(r["congestion"] for r in vals) / n
        return {
            "traffic":    round(tt, 3),
            "weather":    round(tw, 3),
            "congestion": round(tc, 3),
            "composite":  round(tt * 0.35 + tw * 0.40 + tc * 0.25, 3),
            "total_edges": n,
            "tick":        self._tick_count,
        }

    def get_high_risk_zones(self, threshold: float = 0.65) -> List[dict]:
        """
        Return edges above `threshold` composite risk.
        Used by the /risk/heatmap endpoint and the LLM alert generator.
        """
        with self._lock:
            snapshot = list(self._risk.items())

        zones = []
        for (u, v, key), r in snapshot:
            if r["composite"] >= threshold:
                try:
                    u_d = self.graph.nodes[u]
                    v_d = self.graph.nodes[v]
                    zones.append({
                        "u": u, "v": v, "key": key,
                        "lat": (u_d["y"] + v_d["y"]) / 2,
                        "lon": (u_d["x"] + v_d["x"]) / 2,
                        "composite": round(r["composite"], 3),
                        "traffic":   round(r["traffic"],   3),
                        "weather":   round(r["weather"],   3),
                        "congestion": round(r["congestion"], 3),
                        "d_traffic":  round(r["d_traffic"],  4),
                        "d_weather":  round(r["d_weather"],  4),
                    })
                except KeyError:
                    pass
        zones.sort(key=lambda z: z["composite"], reverse=True)
        return zones

    # ──────────────────────────────────────────────────────────
    # Public API — Write / Inject
    # ──────────────────────────────────────────────────────────

    def tick(self) -> int:
        """
        Advance the simulation by one time step.

        Order of operations:
          1. Fire any scheduled disruptions whose fire_at_tick ≤ now.
          2. Apply natural decay (roads gradually clear).
          3. Run cascade diffusion (high-risk edges bleed to neighbours).
          4. Recompute composites and temporal gradients.

        Returns the new tick count.
        """
        with self._lock:
            self._tick_count += 1
            current_tick = self._tick_count

            # ── 1. Fire due disruptions ───────────────────────────
            remaining = []
            for d in self._pending_disruptions:
                if d["fire_at_tick"] <= current_tick:
                    self._apply_disruption_unlocked(d)
                else:
                    remaining.append(d)
            self._pending_disruptions = remaining

            # ── 2. Save previous state for gradient computation ───
            prev = {k: dict(v) for k, v in self._risk.items()}

            # ── 3. Natural decay ──────────────────────────────────
            for key, r in self._risk.items():
                base = self._baseline.get(key, _blank_risk())
                for dim in ("traffic", "weather", "congestion"):
                    excess = r[dim] - base[dim]
                    if excess > 0:
                        r[dim] = max(base[dim], r[dim] - DECAY_RATE * excess)
                    r[dim] = max(0.0, min(1.0, r[dim]))

            # ── 4. Cascade diffusion ──────────────────────────────
            # Collect edges above threshold that will act as sources
            sources = {
                k for k, r in self._risk.items()
                if r["composite"] >= SEVERITY_THRESH
            }
            if sources:
                self._diffuse_cascade_unlocked(sources)

            # ── 5. Recompute composites and gradients ─────────────
            for key, r in self._risk.items():
                r["composite"] = _compute_composite(r)
                p = prev.get(key, _blank_risk())
                r["d_traffic"]    = round(r["traffic"]    - p["traffic"],    5)
                r["d_weather"]    = round(r["weather"]    - p["weather"],    5)
                r["d_congestion"] = round(r["congestion"] - p["congestion"], 5)

        return current_tick

    def inject_weather_event(
        self,
        center_lat: float, center_lon: float,
        radius_km: float = 15.0,
        severity: float = 0.85,
    ) -> int:
        """Immediately apply a weather event; returns number of affected edges."""
        return self._spatial_inject(
            center_lat, center_lon, radius_km, severity,
            dims=("weather", "traffic", "congestion"),
            dim_weights=(1.0, 0.18, 0.12),
            label="WEATHER"
        )

    def inject_traffic_jam(
        self,
        center_lat: float, center_lon: float,
        radius_km: float = 5.0,
        severity: float = 0.90,
    ) -> int:
        """Immediately apply a traffic jam; returns number of affected edges."""
        return self._spatial_inject(
            center_lat, center_lon, radius_km, severity,
            dims=("traffic", "congestion", "weather"),
            dim_weights=(1.0, 0.75, 0.05),
            label="TRAFFIC"
        )

    def schedule_disruption(
        self,
        disruption_type: str,          # "weather" | "traffic"
        center_lat: float,
        center_lon: float,
        ticks_from_now: int,
        radius_km: float = 15.0,
        severity: float = 0.85,
    ):
        """
        Queue a future disruption to fire automatically during tick().

        This is the key primitive for "preemptive" scenarios: schedule a storm
        30 ticks ahead so the RL agent can observe the worsening gradients and
        reroute *before* the truck arrives at the affected segment.
        """
        with self._lock:
            fire_at = self._tick_count + ticks_from_now
            self._pending_disruptions.append({
                "fire_at_tick": fire_at,
                "type": disruption_type,
                "params": {
                    "center_lat": center_lat,
                    "center_lon": center_lon,
                    "radius_km":  radius_km,
                    "severity":   severity,
                }
            })
        print(f"  [SCHEDULE] {disruption_type.upper()} disruption queued "
              f"at tick {fire_at} "
              f"({center_lat:.3f}, {center_lon:.3f}), "
              f"radius={radius_km} km, severity={severity}")

    def reset_to_baseline(self):
        """Restore all edges to their original baseline risk and clear schedules."""
        with self._lock:
            for k in self._risk:
                self._risk[k] = dict(self._baseline[k])
            self._pending_disruptions.clear()
            self._tick_count = 0
            self._prev_risk.clear()
        print("  [RESET] Risk overlay restored to baseline.")

    # ──────────────────────────────────────────────────────────
    # Internal — initialisation
    # ──────────────────────────────────────────────────────────

    def _build_node_edge_index(self):
        """Build node → incident edges index for O(1) cascade lookup."""
        for u, v, k in self.graph.edges(keys=True):
            self._node_edges[u].append((u, v, k))
            self._node_edges[v].append((u, v, k))

    def _generate_baseline_risk(self):
        """
        Spatially-coherent baseline risk using geographic hashing.
        ~2 km cell grid so neighbouring roads share similar base conditions.
        """
        for u, v, key, data in self.graph.edges(keys=True, data=True):
            mid_lat, mid_lon = self._edge_midpoint(u, v)

            cell_hash = self._stable_hash(f"{round(mid_lat,2)},{round(mid_lon,2)}")

            base_t = 0.12 + 0.45 * self._hash_float(cell_hash, "t")
            base_w = 0.08 + 0.28 * self._hash_float(cell_hash, "w")
            base_c = 0.08 + 0.38 * self._hash_float(cell_hash, "c")

            # Modulate by road type
            length = data.get("length", 500)
            highway = data.get("highway", "")
            if isinstance(highway, list):
                highway = highway[0] if highway else ""

            if highway in ("motorway", "trunk") or length > 2000:
                base_t *= 0.75
                base_c *= 0.55
            elif length < 200:
                base_c = min(1.0, base_c * 1.45)
                base_t = min(1.0, base_t * 1.25)

            r = _blank_risk()
            r["traffic"]    = max(0.0, min(1.0, base_t + self.rng.uniform(-0.07, 0.07)))
            r["weather"]    = max(0.0, min(1.0, base_w + self.rng.uniform(-0.04, 0.04)))
            r["congestion"] = max(0.0, min(1.0, base_c + self.rng.uniform(-0.07, 0.07)))
            r["composite"]  = _compute_composite(r)

            self._risk[(u, v, key)]     = r
            self._baseline[(u, v, key)] = dict(r)  # frozen snapshot

    # ──────────────────────────────────────────────────────────
    # Internal — dynamics
    # ──────────────────────────────────────────────────────────

    def _spatial_inject(
        self,
        center_lat, center_lon, radius_km, severity,
        dims, dim_weights, label
    ) -> int:
        """Generic spatial injection helper."""
        count = 0
        with self._lock:
            for (u, v, key), r in self._risk.items():
                mid_lat, mid_lon = self._edge_midpoint(u, v)
                dist = self._haversine(center_lat, center_lon, mid_lat, mid_lon)
                if dist <= radius_km:
                    falloff = 1.0 - (dist / radius_km) * 0.35
                    for dim, w in zip(dims, dim_weights):
                        boost = severity * w * falloff
                        r[dim] = min(1.0, max(r[dim], boost))
                    r["composite"] = _compute_composite(r)
                    count += 1
        print(f"  [{label}] Injected at ({center_lat:.3f}, {center_lon:.3f}) "
              f"r={radius_km} km sev={severity:.2f} → {count} edges affected")
        return count

    def _apply_disruption_unlocked(self, d: dict):
        """Called inside tick() (lock already held)."""
        p = d["params"]
        if d["type"] == "weather":
            dims, weights = ("weather", "traffic", "congestion"), (1.0, 0.18, 0.12)
        else:
            dims, weights = ("traffic", "congestion", "weather"), (1.0, 0.75, 0.05)

        count = 0
        for (u, v, key), r in self._risk.items():
            mid_lat, mid_lon = self._edge_midpoint(u, v)
            dist = self._haversine(
                p["center_lat"], p["center_lon"], mid_lat, mid_lon
            )
            if dist <= p["radius_km"]:
                falloff = 1.0 - (dist / p["radius_km"]) * 0.35
                for dim, w in zip(dims, weights):
                    r[dim] = min(1.0, max(r[dim], p["severity"] * w * falloff))
                r["composite"] = _compute_composite(r)
                count += 1
        print(f"  [TICK {self._tick_count}] Scheduled {d['type'].upper()} fired — "
              f"{count} edges affected")

    def _diffuse_cascade_unlocked(self, source_keys):
        """
        BFS cascade diffusion. Each high-risk edge leaks DIFFUSION_RATE of its
        excess risk to immediately adjacent edges (sharing a node).
        Only one BFS hop per tick to avoid instantaneous global spread.
        """
        # Build adjacency from source edges to their 1-hop neighbour edges
        delta: Dict[Tuple[int, int, int], dict] = defaultdict(
            lambda: {"traffic": 0.0, "weather": 0.0, "congestion": 0.0}
        )

        for src_key in source_keys:
            r_src = self._risk[src_key]
            u, v, _ = src_key
            # All edges adjacent to either endpoint of this edge
            for node in (u, v):
                for nbr_key in self._node_edges.get(node, []):
                    if nbr_key == src_key:
                        continue
                    base = self._baseline.get(nbr_key, _blank_risk())
                    for dim in ("traffic", "weather", "congestion"):
                        excess = r_src[dim] - base.get(dim, 0.0)
                        if excess > 0:
                            delta[nbr_key][dim] += DIFFUSION_RATE * excess * 0.5

        # Apply accumulated delta
        for key, d in delta.items():
            r = self._risk.get(key)
            if r is None:
                continue
            for dim in ("traffic", "weather", "congestion"):
                r[dim] = min(1.0, r[dim] + d[dim])
            r["composite"] = _compute_composite(r)

    # ──────────────────────────────────────────────────────────
    # Utilities
    # ──────────────────────────────────────────────────────────

    def _edge_midpoint(self, u: int, v: int) -> Tuple[float, float]:
        u_d = self.graph.nodes[u]
        v_d = self.graph.nodes[v]
        return (u_d["y"] + v_d["y"]) / 2, (u_d["x"] + v_d["x"]) / 2

    @staticmethod
    def _haversine(lat1, lon1, lat2, lon2) -> float:
        R = 6371.0
        dlat = math.radians(lat2 - lat1)
        dlon = math.radians(lon2 - lon1)
        a = (math.sin(dlat / 2) ** 2
             + math.cos(math.radians(lat1))
             * math.cos(math.radians(lat2))
             * math.sin(dlon / 2) ** 2)
        return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

    @staticmethod
    def _stable_hash(s: str) -> str:
        return hashlib.md5(s.encode()).hexdigest()

    @staticmethod
    def _hash_float(h: str, salt: str) -> float:
        combined = hashlib.md5(f"{h}:{salt}".encode()).hexdigest()
        return int(combined[:8], 16) / 0xFFFFFFFF
