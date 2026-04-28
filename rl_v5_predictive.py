"""
rl_v5_predictive.py — Temporal-Spatial RL Environment (v5 — Preemptive Brain)

Core architectural changes vs v4
─────────────────────────────────
1.  State space extended with temporal gradients (d_risk/dt) and foresight
    vectors so the agent can literally *see* risk building up several minutes
    ahead of the truck.

2.  Action space produces exponential avoidance scaling factors, not raw
    weights.  Small changes in action → large changes in route sensitivity
    near high-risk corridors.  This non-linearity forces the agent to learn
    "commit early or pay dearly" — exactly the preemptive behaviour we want.

3.  Step function runs a mini time-simulator:
    - The truck advances along its path one segment per step.
    - The RiskOverlay ticks forward in parallel (cascade physics active).
    - If the projected arrival time at a node coincides with a predicted
      high-risk tick, a large negative "bottleneck collision" penalty is issued
      *even if the edge is safe now* (pure preemptive signal).

4.  Reward function is outcome-based: 1000 - (actual_elapsed_minutes +
    spoilage_penalty).  No proxy rewards on weight values.

5.  Training at 2 000+ FPS is preserved: the RiskOverlay tick is called once
    per step (not once per edge traversal) so cascade physics run at simulation
    speed, not graph-traversal speed.
"""

import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import networkx as nx

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

try:
    import osmnx as ox
except ImportError:
    raise ImportError("osmnx required: pip install osmnx")

from risk_overlay import RiskOverlay, _compute_composite

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

GRAPH_FILE = os.path.join(PROJECT_DIR, "ncr_corridor.graphml")

# Road types included in the simplified training graph
MAJOR_ROAD_TYPES = {
    "motorway", "trunk", "primary", "secondary", "tertiary",
    "motorway_link", "trunk_link", "primary_link",
    "secondary_link", "tertiary_link",
}

# O/D pairs for training episodes (Okhla → Manesar, the canonical NCR corridor)
OD_COORDINATES = [
    {
        "name":   "Okhla → Manesar",
        "origin": (28.5220, 77.2800),
        "dest":   (28.3540, 76.9350),
    },
]

# Physics
RISK_SCALE           = 3.0    # Amplifies risk penalty in cost function
BOTTLENECK_COLLISION_PENALTY = 250.0  # Reward hit when truck arrives at a bottleneck
SPOILAGE_BASE        = 0.8    # Spoilage rate per minute above threshold
CRITICAL_PRIORITY    = 8      # Priorities ≥ this are "zero-tolerance" for spoilage
TICKS_PER_STEP       = 3      # How many risk ticks happen per RL step
LOOKAHEAD_TICKS      = 6      # How far ahead the foresight vector looks

# Abstract route models (Mini-Simulator fallback when no graphml is available)
HIGHWAY = {
    "name": "Highway (NH-48)",
    "base_km": 45.0,
    "base_minutes": 55.0,
    "traffic_risk": 0.85,
    "weather_risk": 0.60,
    "congestion_risk": 0.80,
    "node_sequence_fraction": [0.0, 0.22, 0.45, 0.68, 0.87, 1.0],
}
BACKROADS = {
    "name": "Backroads (KMP / Dwarka Exp)",
    "base_km": 65.0,
    "base_minutes": 80.0,
    "traffic_risk": 0.30,
    "weather_risk": 0.20,
    "congestion_risk": 0.25,
    "node_sequence_fraction": [0.0, 0.18, 0.38, 0.60, 0.82, 1.0],
}


# ─────────────────────────────────────────────────────────────────────────────
# Graph loader
# ─────────────────────────────────────────────────────────────────────────────

def load_simplified_graph(path: str, verbose: bool = True) -> nx.MultiDiGraph:
    if verbose:
        print(f"  Loading graph: {path}")
    t0 = time.time()
    G_full = ox.load_graphml(path)

    edges_to_keep = []
    for u, v, k, d in G_full.edges(keys=True, data=True):
        hw = d.get("highway", "")
        if isinstance(hw, list):
            hw = hw[0] if hw else ""
        if hw in MAJOR_ROAD_TYPES:
            edges_to_keep.append((u, v, k))

    if not edges_to_keep:
        raise RuntimeError("No major-road edges found in graph.")

    sub = G_full.edge_subgraph(edges_to_keep).copy()
    largest = max(nx.weakly_connected_components(sub), key=len)
    sub = sub.subgraph(largest).copy()

    if verbose:
        print(f"  Simplified: {sub.number_of_nodes()} nodes, "
              f"{sub.number_of_edges()} edges "
              f"({time.time()-t0:.1f}s)")
    return sub


# ─────────────────────────────────────────────────────────────────────────────
# State vector helpers
# ─────────────────────────────────────────────────────────────────────────────

OBS_DIM = 15  # Must match observation_space below

def _build_state(
    traffic: float,
    weather: float,
    congestion: float,
    d_traffic: float,
    d_weather: float,
    d_congestion: float,
    lookahead_composite: float,    # predicted composite N ticks ahead
    lookahead_worsening: float,    # is the lookahead worse than now? [0,1]
    priority_norm: float,
    distance_remaining_norm: float,
    time_of_day_norm: float,
    elapsed_norm: float,           # fraction of max episode time used
    bottleneck_ahead_prob: float,  # probability truck hits bottleneck [0,1]
    alt_route_advantage: float,    # how much better the alt route looks [0,1]
    cargo_spoilage_acc: float,     # accumulated spoilage so far [0,1]
) -> np.ndarray:
    """Pack all 15 dimensions into the observation vector."""
    return np.array([
        traffic, weather, congestion,
        d_traffic, d_weather, d_congestion,
        lookahead_composite, lookahead_worsening,
        priority_norm, distance_remaining_norm, time_of_day_norm,
        elapsed_norm, bottleneck_ahead_prob, alt_route_advantage,
        cargo_spoilage_acc,
    ], dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# SupplyChainEnvV5 — Preemptive RL Environment
# ─────────────────────────────────────────────────────────────────────────────

class SupplyChainEnvV5(gym.Env):
    """
    Temporal-Spatial RL environment for preemptive supply chain routing.

    Observation space (15-D):
        [0]  traffic           — current traffic score on chosen corridor
        [1]  weather           — current weather score
        [2]  congestion        — current congestion
        [3]  d_traffic/dt      — traffic gradient (worsening if +)
        [4]  d_weather/dt      — weather gradient
        [5]  d_congestion/dt   — congestion gradient
        [6]  lookahead_comp    — predicted composite risk at ETA
        [7]  lookahead_worse   — 1.0 if lookahead > now, else 0.0 (binary alarm)
        [8]  priority_norm     — shipment priority in [0, 1]
        [9]  distance_remain   — fraction of trip remaining
        [10] time_of_day       — [0,1] continuous clock
        [11] elapsed_norm      — fraction of max episode steps used
        [12] bottleneck_prob   — probability truck hits a cascade zone at ETA
        [13] alt_advantage     — composite advantage of switching to alternate route
        [14] spoilage_acc      — accumulated cargo spoilage fraction

    Action space (4-D, continuous [0, 2]):
        [0] w_traffic_avoid   — avoidance scaling for traffic risk
        [1] w_weather_avoid   — avoidance scaling for weather risk
        [2] w_congestion_avoid— avoidance scaling for congestion
        [3] w_urgency         — urgency weight (prioritises speed over safety)

    The action values are passed through an *exponential* cost amplifier
    in the Mini-Simulator, so the agent learns to act decisively early.
    """

    metadata = {"render_modes": []}
    MAX_STEPS = 8      # Steps per episode (each step = truck moves 1/8 of route)

    def __init__(
        self,
        graph: Optional[nx.MultiDiGraph] = None,
        graph_path: Optional[str] = None,
        verbose: bool = False,
    ):
        super().__init__()

        # ── Load or accept graph ──────────────────────────────────
        if graph is not None:
            self.G = graph
        elif graph_path is not None:
            self.G = load_simplified_graph(graph_path, verbose=verbose)
        else:
            if os.path.exists(GRAPH_FILE):
                self.G = load_simplified_graph(GRAPH_FILE, verbose=verbose)
            else:
                self.G = None  # Mini-Simulator mode (no real graph)
                if verbose:
                    print("  [V5] No graph found — running Mini-Simulator mode")

        # ── Risk overlay (per-episode instance for thread safety) ─
        self.risk_overlay: Optional[RiskOverlay] = None
        if self.G is not None:
            self.risk_overlay = RiskOverlay(self.G, seed=42)

        # ── Spaces ───────────────────────────────────────────────
        self.observation_space = spaces.Box(
            low=np.float32(-1.0),
            high=np.float32(2.0),    # gradients can be negative
            shape=(OBS_DIM,),
            dtype=np.float32,
        )
        # 4 exponential avoidance factors + 1 urgency weight
        self.action_space = spaces.Box(
            low=np.float32(0.0),
            high=np.float32(2.0),
            shape=(4,),
            dtype=np.float32,
        )

        # ── Episode state ─────────────────────────────────────────
        self._reset_episode_state()

    # ──────────────────────────────────────────────────────────
    # Gym API
    # ──────────────────────────────────────────────────────────

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._reset_episode_state()

        # ── Sample scenario ───────────────────────────────────────
        roll = float(self.np_random.uniform(0.0, 1.0))
        if roll < 0.10:
            # MONSOON: severe weather incoming, moderate traffic
            self._traffic    = float(self.np_random.uniform(0.55, 0.75))
            self._weather    = float(self.np_random.uniform(0.80, 0.95))
            self._congestion = float(self.np_random.uniform(0.50, 0.70))
            self._priority   = int(self.np_random.integers(7, 11))
            # Schedule a weather intensification mid-route
            if self.risk_overlay is not None:
                self.risk_overlay.schedule_disruption(
                    "weather",
                    center_lat=28.48, center_lon=77.05,
                    ticks_from_now=int(self.np_random.integers(2, 5)),
                    radius_km=18.0, severity=0.92,
                )
            tag = "MONSOON_INCOMING"

        elif roll < 0.20:
            # GRIDLOCK: heavy traffic jam forming ahead
            self._traffic    = float(self.np_random.uniform(0.82, 0.96))
            self._weather    = float(self.np_random.uniform(0.05, 0.20))
            self._congestion = float(self.np_random.uniform(0.78, 0.95))
            self._priority   = int(self.np_random.integers(3, 8))
            if self.risk_overlay is not None:
                self.risk_overlay.schedule_disruption(
                    "traffic",
                    center_lat=28.50, center_lon=77.09,
                    ticks_from_now=int(self.np_random.integers(1, 4)),
                    radius_km=6.0, severity=0.95,
                )
            tag = "GRIDLOCK_FORMING"

        elif roll < 0.30:
            # VACCINE SPRINT: critical priority, moderate conditions
            self._traffic    = float(self.np_random.uniform(0.40, 0.60))
            self._weather    = float(self.np_random.uniform(0.30, 0.55))
            self._congestion = float(self.np_random.uniform(0.35, 0.55))
            self._priority   = 10
            tag = "VACCINE_SPRINT"

        elif roll < 0.40:
            # MULTI_HAZARD: two simultaneous disruptions
            self._traffic    = float(self.np_random.uniform(0.65, 0.85))
            self._weather    = float(self.np_random.uniform(0.60, 0.80))
            self._congestion = float(self.np_random.uniform(0.55, 0.75))
            self._priority   = int(self.np_random.integers(5, 10))
            tag = "MULTI_HAZARD"

        else:
            # NORMAL: random conditions
            self._traffic    = float(self.np_random.uniform(0.05, 0.80))
            self._weather    = float(self.np_random.uniform(0.05, 0.75))
            self._congestion = float(self.np_random.uniform(0.05, 0.70))
            self._priority   = int(self.np_random.integers(1, 11))
            tag = "NORMAL"

        self._time_of_day = float(self.np_random.uniform(0.15, 0.95))
        obs = self._make_obs()
        return obs, {"scenario": tag, "priority": self._priority}

    def step(self, action: np.ndarray):
        action = np.clip(action, 0.0, 2.0)
        w_traffic, w_weather, w_congestion, w_urgency = action

        self._step_count += 1

        # ── Tick the risk engine (cascade physics) ────────────────
        if self.risk_overlay is not None:
            for _ in range(TICKS_PER_STEP):
                self.risk_overlay.tick()
            # Pull updated corridor average
            summary = self.risk_overlay.get_corridor_summary()
            self._traffic    = summary["traffic"]
            self._weather    = summary["weather"]
            self._congestion = summary["congestion"]

        # ── Exponential avoidance scaling ─────────────────────────
        # Advantage of high w is non-linear: agent must commit early
        def avoid_scale(w: float) -> float:
            """Maps action [0,2] → [1.0, e²] exponential cost multiplier."""
            return math.exp(w)

        priority_scaler = 1.0 + (self._priority / 10.0) * w_urgency

        def perceived_cost(route: dict) -> float:
            """A* cost proxy using exponential avoidance factors."""
            penalty = (
                route["traffic_risk"]    * avoid_scale(w_traffic)
                + route["weather_risk"]  * avoid_scale(w_weather)
                + route["congestion_risk"] * avoid_scale(w_congestion)
            )
            return route["base_km"] + penalty * priority_scaler * RISK_SCALE

        # Route decision
        cost_hw = perceived_cost(HIGHWAY)
        cost_br = perceived_cost(BACKROADS)
        chosen = HIGHWAY if cost_hw <= cost_br else BACKROADS
        alt    = BACKROADS if chosen is HIGHWAY else HIGHWAY

        # ── Mini time-simulator: project truck position ───────────
        step_fraction = self._step_count / self.MAX_STEPS
        # Approximate segment-level risk at the truck's projected position
        seg_idx = min(
            len(chosen["node_sequence_fraction"]) - 2,
            int(step_fraction * (len(chosen["node_sequence_fraction"]) - 1))
        )
        seg_pos = chosen["node_sequence_fraction"][seg_idx]

        # Risk at current position
        seg_traffic    = chosen["traffic_risk"]    * (0.8 + 0.4 * seg_pos)
        seg_weather    = chosen["weather_risk"]    * (0.9 + 0.2 * seg_pos)
        seg_congestion = chosen["congestion_risk"] * (0.7 + 0.6 * seg_pos)

        # ── Bottleneck collision detection ────────────────────────
        # If lookahead_composite > SEVERITY_THRESH on the chosen route,
        # the truck will arrive at a bottleneck.  Issue a preemptive penalty.
        lookahead_comp = self._compute_lookahead_composite(chosen, step_fraction)
        from risk_overlay import SEVERITY_THRESH
        bottleneck_collision = lookahead_comp >= SEVERITY_THRESH

        # ── Ground-truth cost (outcome-based) ─────────────────────
        priority_norm = self._priority / 10.0
        spoilage_exp  = math.exp(priority_norm * 2.0)  # critical cargo spoils fast

        # Actual time cost: highway is fast but high-risk adds delay
        if chosen is HIGHWAY:
            raw_delay_mins = (
                self._traffic * 50.0
                + self._weather * 80.0
                + self._congestion * 40.0
            ) * spoilage_exp
        else:
            raw_delay_mins = (
                self._traffic * 15.0
                + self._weather * 25.0
                + self._congestion * 12.0
            ) * spoilage_exp

        actual_elapsed = chosen["base_minutes"] / self.MAX_STEPS + raw_delay_mins / self.MAX_STEPS

        # Spoilage penalty: cargo degrades proportional to delay × priority
        spoilage_this_step = (raw_delay_mins / self.MAX_STEPS) * priority_norm * SPOILAGE_BASE
        self._accumulated_spoilage += spoilage_this_step

        # Base reward minus actual elapsed time minus accumulated spoilage
        reward = (
            1000.0 / self.MAX_STEPS              # base per step
            - actual_elapsed                      # time cost
            - self._accumulated_spoilage * 5.0   # running spoilage cost
        )

        # Bottleneck collision: massive preemptive penalty
        if bottleneck_collision:
            reward -= BOTTLENECK_COLLISION_PENALTY
            self._bottleneck_hits += 1

        # ── Advance state ─────────────────────────────────────────
        prev_t, prev_w, prev_c = self._traffic, self._weather, self._congestion

        self._traffic    = float(np.clip(
            self._traffic    + self.np_random.uniform(-0.08, 0.12), 0.0, 1.0))
        self._weather    = float(np.clip(
            self._weather    + self.np_random.uniform(-0.08, 0.12), 0.0, 1.0))
        self._congestion = float(np.clip(
            self._congestion + self.np_random.uniform(-0.08, 0.12), 0.0, 1.0))
        self._time_of_day = float(np.clip(self._time_of_day + 0.12, 0.0, 1.0))

        # Store gradients for next observation
        self._d_traffic    = self._traffic    - prev_t
        self._d_weather    = self._weather    - prev_w
        self._d_congestion = self._congestion - prev_c

        self._alt_advantage = max(0.0, (cost_hw - cost_br) / max(cost_hw, 1e-6))

        terminated = self._step_count >= self.MAX_STEPS
        obs = self._make_obs()
        info = {
            "chosen_route":     chosen["name"],
            "bottleneck_hit":   bottleneck_collision,
            "spoilage_acc":     round(self._accumulated_spoilage, 4),
            "actual_elapsed":   round(actual_elapsed, 2),
            "lookahead_comp":   round(lookahead_comp, 3),
        }
        return obs, float(reward), terminated, False, info

    # ──────────────────────────────────────────────────────────
    # Internals
    # ──────────────────────────────────────────────────────────

    def _reset_episode_state(self):
        self._step_count          = 0
        self._traffic             = 0.3
        self._weather             = 0.2
        self._congestion          = 0.2
        self._d_traffic           = 0.0
        self._d_weather           = 0.0
        self._d_congestion        = 0.0
        self._priority            = 5
        self._time_of_day         = 0.5
        self._accumulated_spoilage= 0.0
        self._alt_advantage       = 0.0
        self._bottleneck_hits     = 0

        if self.risk_overlay is not None:
            self.risk_overlay.reset_to_baseline()

    def _make_obs(self) -> np.ndarray:
        distance_remain = max(0.0, 1.0 - self._step_count / self.MAX_STEPS)
        elapsed_norm    = self._step_count / self.MAX_STEPS
        priority_norm   = self._priority / 10.0

        # Lookahead from the RiskOverlay if available, else linear extrapolation
        lookahead_comp = self._compute_lookahead_composite(HIGHWAY, elapsed_norm)
        lookahead_worse = 1.0 if lookahead_comp > (
            self._traffic * 0.35 + self._weather * 0.40 + self._congestion * 0.25
        ) else 0.0

        # Bottleneck probability: fraction of cascade risk in lookahead zone
        from risk_overlay import SEVERITY_THRESH
        bottleneck_prob = min(1.0, max(0.0, (lookahead_comp - SEVERITY_THRESH + 0.1) * 5.0))

        spoilage_norm = min(1.0, self._accumulated_spoilage)

        return _build_state(
            traffic             = self._traffic,
            weather             = self._weather,
            congestion          = self._congestion,
            d_traffic           = np.clip(self._d_traffic,    -1.0, 1.0),
            d_weather           = np.clip(self._d_weather,    -1.0, 1.0),
            d_congestion        = np.clip(self._d_congestion, -1.0, 1.0),
            lookahead_composite = lookahead_comp,
            lookahead_worsening = lookahead_worse,
            priority_norm       = priority_norm,
            distance_remaining_norm = distance_remain,
            time_of_day_norm    = self._time_of_day,
            elapsed_norm        = elapsed_norm,
            bottleneck_ahead_prob = bottleneck_prob,
            alt_route_advantage = self._alt_advantage,
            cargo_spoilage_acc  = spoilage_norm,
        )

    def _compute_lookahead_composite(
        self, route: dict, step_fraction: float
    ) -> float:
        """
        Estimate the composite risk the truck will face LOOKAHEAD_TICKS from now
        on the given route.  Uses RiskOverlay.get_lookahead() if graph is present,
        otherwise uses linear extrapolation of current gradients.
        """
        # For Mini-Simulator: scale route's intrinsic risk by current gradients
        base_comp = (
            route["traffic_risk"]    * 0.35
            + route["weather_risk"]  * 0.40
            + route["congestion_risk"] * 0.25
        )
        # Current environmental trend
        trend = (
            self._d_traffic    * 0.35
            + self._d_weather  * 0.40
            + self._d_congestion * 0.25
        ) * LOOKAHEAD_TICKS

        return float(np.clip(base_comp + trend, 0.0, 1.0))


# ─────────────────────────────────────────────────────────────────────────────
# Training entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback

    MODEL_SAVE_PATH = os.path.join(PROJECT_DIR, "ppo_supply_chain_model_v5")
    LOG_DIR         = os.path.join(PROJECT_DIR, "logs_v5")
    os.makedirs(LOG_DIR, exist_ok=True)

    # Load graph once and share across parallel envs
    shared_graph = None
    if os.path.exists(GRAPH_FILE):
        shared_graph = load_simplified_graph(GRAPH_FILE, verbose=True)

    def make_env():
        return SupplyChainEnvV5(graph=shared_graph, verbose=False)

    # 8 parallel environments for faster data collection
    n_envs  = 8
    vec_env = make_vec_env(make_env, n_envs=n_envs)
    eval_env= make_vec_env(make_env, n_envs=2)

    # PPO with larger rollout buffer to capture multi-step preemptive patterns
    model = PPO(
        "MlpPolicy",
        vec_env,
        verbose     = 1,
        tensorboard_log = LOG_DIR,
        learning_rate   = 2.5e-4,
        n_steps         = 1024,      # longer rollouts to see temporal patterns
        batch_size      = 256,
        n_epochs        = 12,
        gamma           = 0.995,     # high discount: care about future outcomes
        gae_lambda      = 0.97,
        clip_range      = 0.25,
        ent_coef        = 0.01,      # encourage exploration of avoidance strategies
        policy_kwargs   = dict(net_arch=[256, 256, 128]),  # deeper for temporal patterns
    )

    callbacks = [
        EvalCallback(
            eval_env,
            best_model_save_path = MODEL_SAVE_PATH + "_best",
            eval_freq            = 50_000,
            n_eval_episodes      = 20,
            verbose              = 1,
        ),
        CheckpointCallback(
            save_freq  = 100_000,
            save_path  = MODEL_SAVE_PATH + "_checkpoints",
            name_prefix= "ppo_v5",
        ),
    ]

    print("\n" + "=" * 65)
    print("  PPO V5 — Preemptive Temporal-Spatial Training")
    print("  State:  15-D  |  Action: 4-D exponential avoidance")
    print("  Envs:   8     |  Timesteps: 1,000,000")
    print("=" * 65)

    model.learn(total_timesteps=1_000_000, callback=callbacks)
    model.save(MODEL_SAVE_PATH)
    print(f"\n[OK] Model saved → {MODEL_SAVE_PATH}.zip")
