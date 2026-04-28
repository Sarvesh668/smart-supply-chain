# Execution Plan — Smart Supply Chain Digital Twin (v5 Preemptive Edition)

> **Objective:** Integrate the v5 Temporal-Spatial RL brain into a full-stack
> Digital Twin application that preemptively detects, visualises, and resolves
> supply chain disruptions before they cascade — ready for a zero-downtime
> live hackathon demo.

---

## 0. System Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                        FRONTEND (Browser)                           │
│   React 19 + Vite · Deck.gl 3D Twin · Maplibre-GL · Zustand        │
│   WebSocket consumer · LLM alert panel · Dispatcher dashboard       │
└────────────────────────────┬────────────────────────────────────────┘
                             │  REST + WebSocket
┌────────────────────────────▼────────────────────────────────────────┐
│                  BACKEND ORCHESTRATOR (Node.js)                     │
│   Fastify 5 + WebSocket (ws)  · tRPC  · BullMQ (Redis)             │
│   Shipment state machine · LLM alert generator · Auth (JWT)         │
└──────┬──────────────────┬──────────────────┬───────────────────────┘
       │                  │                  │
┌──────▼──────┐  ┌────────▼──────┐  ┌───────▼────────┐
│ RL Service  │  │ Routing Engine│  │  LLM Service   │
│ Python/     │  │ Python/       │  │  (Claude API)  │
│ FastAPI     │  │ FastAPI       │  │                │
│ Port 8001   │  │ Port 8002     │  │                │
└─────────────┘  └───────────────┘  └────────────────┘
       │                  │
       └────────┬─────────┘
                │
┌───────────────▼───────────────────┐
│            PostgreSQL             │
│  +TimescaleDB  +PostGIS           │
│  Shipments · Telemetry · Routes   │
└───────────────────────────────────┘
```

---

## Phase 1 — Local Python Environment Setup

**Goal:** All four Python microservices running and communicating on localhost.

### 1.1 Install dependencies

```bash
pip install \
  osmnx networkx \
  fastapi uvicorn[standard] \
  pydantic httpx \
  stable-baselines3[extra] gymnasium \
  numpy scipy \
  psycopg2-binary sqlalchemy \
  websockets
```

### 1.2 Download the road network graph

Run `download_graph.py` once to fetch and cache the NCR road network.
This produces `ncr_corridor.graphml` (~25 MB).  It only needs to run once.

```bash
python download_graph.py
```

Expected output: Graph with ~45 000 nodes, ~110 000 edges saved to disk.

### 1.3 Train the PPO v5 model

```bash
python rl_v5_predictive.py
```

- Trains for 1 000 000 steps across 8 parallel environments.
- Saves `ppo_supply_chain_model_v5.zip` and best checkpoint.
- Expected wall-clock time: ~12 minutes on a 4-core laptop.
- TensorBoard logs in `logs_v5/` — monitor with `tensorboard --logdir logs_v5`.

**Key training metrics to watch:**
- `rollout/ep_rew_mean` should climb from ~400 to ~750 over 500k steps.
- `train/bottleneck_hit_rate` should fall from ~0.4 to < 0.1 (agent learning to avoid).
- If reward plateaus below 600, reduce `learning_rate` to 1e-4.

### 1.4 Start all Python services

```bash
# Terminal 1 — RL weight service
uvicorn rl_service:app --host 0.0.0.0 --port 8001 --reload

# Terminal 2 — Routing engine
uvicorn supply_chain:app --host 0.0.0.0 --port 8002 --reload
```

### 1.5 Smoke test

```bash
# Health checks
curl http://localhost:8001/health
curl http://localhost:8002/health

# Trigger the Golden Path demo
curl -X POST http://localhost:8002/route/demo | python -m json.tool

# Request preemptive weights with temporal state
curl -X POST http://localhost:8001/predict/preemptive-weights \
  -H "Content-Type: application/json" \
  -d '{
    "state": {
      "traffic": 0.4, "weather": 0.7, "congestion": 0.3,
      "d_traffic": 0.02, "d_weather": 0.08, "d_congestion": 0.01,
      "lookahead_composite": 0.75, "lookahead_worsening": 1.0,
      "priority_norm": 0.9, "distance_remaining_norm": 0.6,
      "time_of_day_norm": 0.6, "elapsed_norm": 0.4,
      "bottleneck_ahead_prob": 0.72, "alt_route_advantage": 0.35,
      "cargo_spoilage_acc": 0.05
    }
  }'
```

Expected: `is_preemptive: true`, an alert string, and `w_weather_avoid` > 1.3.

---

## Phase 2 — Database Layer

**Choice: PostgreSQL 16 + TimescaleDB + PostGIS**

**Why this stack:**
- **TimescaleDB** turns Postgres into a time-series database — perfect for
  per-tick risk telemetry without a separate InfluxDB to manage.
- **PostGIS** gives native geospatial queries (nearest-node lookups, route
  bounding boxes, cascade zone intersection) without a separate geo engine.
- A single Postgres instance handles everything: shipments, routing payloads,
  risk telemetry, RL prediction history.  Simple for a hackathon, scalable later.

### 2.1 Schema

```sql
-- Shipments
CREATE TABLE shipments (
  id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  cargo_type    TEXT NOT NULL,
  priority      INT  NOT NULL CHECK (priority BETWEEN 1 AND 10),
  origin        GEOGRAPHY(POINT, 4326),
  destination   GEOGRAPHY(POINT, 4326),
  status        TEXT DEFAULT 'PENDING',  -- PENDING | ROUTING | IN_TRANSIT | DELIVERED
  created_at    TIMESTAMPTZ DEFAULT NOW()
);

-- Route decisions (one per reroute event)
CREATE TABLE route_events (
  id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  shipment_id     UUID REFERENCES shipments(id),
  route_type      TEXT,          -- 'baseline' | 'rerouted' | 'preemptive'
  polyline        JSONB,
  eta_minutes     FLOAT,
  cost_score      FLOAT,
  weights_used    JSONB,
  is_preemptive   BOOLEAN DEFAULT FALSE,
  created_at      TIMESTAMPTZ DEFAULT NOW()
);

-- Live risk telemetry (TimescaleDB hypertable)
CREATE TABLE risk_telemetry (
  time        TIMESTAMPTZ NOT NULL,
  tick        INT,
  traffic_avg FLOAT,
  weather_avg FLOAT,
  congestion_avg FLOAT,
  composite   FLOAT,
  zone_count  INT
);
SELECT create_hypertable('risk_telemetry', 'time');

-- RL prediction log
CREATE TABLE rl_predictions (
  id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  shipment_id   UUID,
  state_vector  JSONB,
  weights       JSONB,
  is_preemptive BOOLEAN,
  confidence    FLOAT,
  inference_ms  FLOAT,
  created_at    TIMESTAMPTZ DEFAULT NOW()
);

-- High-risk zones (PostGIS spatial)
CREATE TABLE risk_zones (
  id          SERIAL PRIMARY KEY,
  tick        INT,
  location    GEOGRAPHY(POINT, 4326),
  composite   FLOAT,
  traffic     FLOAT,
  weather     FLOAT,
  recorded_at TIMESTAMPTZ DEFAULT NOW()
);
CREATE INDEX ON risk_zones USING GIST (location);
```

### 2.2 Telemetry writer

In the Fastify backend, a BullMQ job runs every 15 seconds to:
1. Call `GET /risk/heatmap` on the routing engine.
2. Insert a `risk_telemetry` row.
3. Upsert high-risk zones into `risk_zones`.

---

## Phase 3 — Backend Orchestrator

**Choice: Fastify 5 (Node.js) + tRPC + BullMQ + Redis**

**Why Fastify over Spring Boot:**
- 4× lower cold-start time than Spring Boot — critical for a live demo.
- Native async/await throughout; WebSocket bridging to the frontend is trivial.
- tRPC gives end-to-end type safety between the backend and the React frontend
  without hand-writing REST contracts.
- BullMQ (backed by Redis) handles the background telemetry polling and
  alert dispatch queue without a separate message broker.

**Why not Spring Boot:** Spring Boot is excellent for enterprise production,
but its startup time (~3s) and boilerplate overhead would slow demo iteration.
A hackathon demands fast pivots.

### 3.1 Project structure

```
backend/
├── src/
│   ├── routes/
│   │   ├── shipments.ts   — CRUD + state machine
│   │   ├── routing.ts     — Proxy to /route on port 8002
│   │   └── alerts.ts      — LLM alert generation
│   ├── trpc/
│   │   └── router.ts      — tRPC procedures
│   ├── workers/
│   │   ├── tickPoller.ts  — BullMQ: polls risk telemetry
│   │   └── alertWorker.ts — BullMQ: processes alerts through LLM
│   ├── ws/
│   │   └── bridge.ts      — Bridges Python WS to browser WS
│   └── db/
│       └── client.ts      — Drizzle ORM + pg
├── package.json
└── tsconfig.json
```

### 3.2 Key Fastify routes

```typescript
// POST /api/shipments/:id/route
// Calls predict/preemptive-weights → /route → saves RouteEvent → broadcasts WS
fastify.post('/api/shipments/:id/route', async (req, reply) => {
  const weights = await rlService.predictPreemptive(buildStateVector(req));
  const route   = await routingEngine.route({ weights, ...req.body });
  await db.insert(routeEvents).values({ ...route, is_preemptive: weights.is_preemptive });
  wsManager.broadcast({ type: 'route_update', route, weights });
  if (weights.alert) alertQueue.add('dispatch', { alert: weights.alert, shipment: req.params.id });
  return reply.send({ route, weights });
});
```

### 3.3 WebSocket bridge

The Fastify server maintains a persistent WebSocket connection to
`ws://localhost:8002/ws/risk-stream` and re-broadcasts every tick payload
to all connected browser clients.  This means the frontend only needs one
WebSocket connection (to the Fastify backend) rather than connecting directly
to the Python service.

```typescript
// ws/bridge.ts
const pythonWs = new WebSocket('ws://localhost:8002/ws/risk-stream');
pythonWs.on('message', (data) => {
  wsManager.broadcastAll(data);  // fan-out to all browser clients
});
```

---

## Phase 4 — Generative AI Alert Layer

**Choice: Anthropic Claude API (claude-sonnet-4-20250514)**

**Integration point:**  When `rl_service` returns `is_preemptive: true` with an
alert, the Fastify `alertWorker` enriches the raw structured data and sends it
to Claude to generate a human-readable dispatcher notification.

### 4.1 Alert prompt template

```typescript
const systemPrompt = `
You are the AI dispatcher assistant for a pharmaceutical supply chain platform.
You receive structured JSON about an imminent route disruption and output a 
concise, urgent, actionable alert (2-3 sentences maximum).
Tone: professional, calm, specific. No jargon. State what is happening,
where, and what action is recommended.
`;

const userPrompt = `
Disruption data:
- Shipment priority: ${shipment.priority}/10 (${shipment.cargoType})
- Bottleneck probability: ${alert.bottleneck_prob * 100:.0f}%
- Weather gradient: ${alert.d_weather > 0 ? 'worsening' : 'clearing'} 
  (${alert.d_weather:+.3f}/tick)
- Traffic gradient: ${alert.d_traffic:+.3f}/tick
- Lookahead composite risk: ${alert.lookahead_composite:.2f}/1.0
- Current route: NH-48 Expressway
- Alternative: KMP / Dwarka Expressway (+${eta_delta} min)

Generate the dispatcher alert.
`;
```

**Expected output:**
> "Priority 9 pharmaceutical shipment (Okhla → Manesar): A storm system is
> intensifying along NH-48 — risk is projected to reach 0.82 in 6 minutes.
> Recommend immediate reroute via KMP Expressway (+12 min) to avoid cargo
> spoilage. Awaiting approval."

### 4.2 Alert delivery

Alerts are pushed via WebSocket to the frontend's dispatcher notification panel.
The panel shows: alert text, affected shipment ID, confidence %, and
Accept/Override buttons that trigger the actual reroute.

---

## Phase 5 — Frontend (3D Digital Twin)

**Choice: React 19 + Vite + Deck.gl + Maplibre-GL + Zustand**

**Why this stack:**
- **Deck.gl** renders 250k+ road segments as GPU-accelerated layers at 60 fps.
  Its `HeatmapLayer` is perfect for the cascading risk animation.
- **Maplibre-GL** is the open-source Mapbox fork — no token fees, free tiles
  from OpenFreeMap or Protomaps.
- **Zustand** replaces Redux with 80% less boilerplate — ideal for the fast
  state updates that come from WebSocket tick messages.
- **React 19 + Vite** gives instant HMR — critical when iterating on the
  demo during a hackathon.

### 5.1 Layer architecture

```
Deck.gl LayerStack (bottom → top)
  ├── TileLayer        — base map tiles (OpenFreeMap)
  ├── HeatmapLayer     — live risk overlay (updated every tick via WS)
  ├── HeatmapLayer     — risk forecast overlay (6-tick lookahead, pulsing)
  ├── PathLayer        — baseline route (blue)
  ├── PathLayer        — rerouted / preemptive route (green / orange)
  ├── ScatterplotLayer — high-risk zone markers (red, pulsing animation)
  ├── IconLayer        — truck position (animated along route)
  └── TextLayer        — ETA / cost overlay on routes
```

### 5.2 Real-time data flow

```
Python WS (port 8002)
  → Fastify WS bridge
    → Browser WebSocket
      → Zustand tick store
        → React re-render → Deck.gl layer data update
```

The `HeatmapLayer` data is updated in-place (no full re-render) using Deck.gl's
`updateTriggers`.  This gives smooth 60 fps animation even with 15-second tick
intervals — the layer interpolates between tick snapshots.

### 5.3 Key UI panels

**Left panel — Live Map (75% viewport)**
- 3D tilted view at ~30° pitch for the "Digital Twin" aesthetic.
- Animated truck icon that moves along the active route.
- Risk heatmap pulsing on high-risk zones.
- Toggle between "current" and "forecast +6 min" overlays.
- Click any zone to see per-edge risk breakdown.

**Right panel — Control Dashboard (25% viewport)**

Top section — Shipment Cards:
- One card per active shipment.
- Priority badge, cargo type, ETA.
- "PREEMPTIVE" / "REACTIVE" badge on the active route card.
- "Approve Reroute" button that calls `POST /api/shipments/:id/route`.

Middle section — RL Insights:
- Weight history line chart (recharts) — last 20 decisions.
- `is_preemptive` timeline: green dots = preemptive, orange = reactive.
- Confidence gauge.

Bottom section — Alert Feed:
- Claude-generated dispatcher alerts.
- Timestamp, severity, Accept / Dismiss actions.

### 5.4 Demo scenario UI controls

```
┌─────────────────────────────────┐
│ SCENARIO CONTROLS               │
│                                 │
│ [💧 Inject Weather — NH-48]     │
│ [🚗 Inject Traffic — Gurugram]  │
│ [⏭ Schedule Storm +5 min]      │
│ [🔄 Reset to Baseline]          │
│ [▶ Run Golden Path Demo]        │
└─────────────────────────────────┘
```

Each button calls the corresponding `/risk/inject/*` or `/risk/schedule`
endpoint and immediately shows the cascade effect on the live map.

---

## Phase 6 — Containerisation & Deployment

**Choice: Docker Compose (dev) → Railway.app (hackathon deploy)**

**Why Railway over Kubernetes / AWS:**
- Railway deploys Docker Compose files directly with zero YAML overhead.
- Free tier supports 4 services simultaneously — exactly what we need.
- Built-in environment variable management, auto-HTTPS, and custom domains.
- Deploys in < 3 minutes from a GitHub push — perfect for last-minute demo fixes.

### 6.1 docker-compose.yml

```yaml
version: "3.9"
services:

  postgres:
    image: timescale/timescaledb-ha:pg16-latest
    environment:
      POSTGRES_DB: supply_chain
      POSTGRES_PASSWORD: ${DB_PASSWORD}
    volumes:
      - pgdata:/var/lib/postgresql/data

  redis:
    image: redis:7-alpine

  rl-service:
    build: ./python
    command: uvicorn rl_service:app --host 0.0.0.0 --port 8001
    ports: ["8001:8001"]
    volumes:
      - ./python:/app
      - ./models:/app/models    # pre-trained .zip mounted in
    environment:
      MODEL_DIR: /app/models

  routing-engine:
    build: ./python
    command: uvicorn supply_chain:app --host 0.0.0.0 --port 8002
    ports: ["8002:8002"]
    volumes:
      - ./python:/app
      - ./graph:/app/graph      # pre-downloaded .graphml mounted in
    environment:
      RL_SERVICE_URL: http://rl-service:8001
      GRAPH_FILE: /app/graph/ncr_corridor.graphml
    depends_on: [rl-service]

  backend:
    build: ./backend
    ports: ["8080:8080"]
    environment:
      DATABASE_URL: postgresql://postgres:${DB_PASSWORD}@postgres/supply_chain
      REDIS_URL: redis://redis:6379
      RL_SERVICE_URL: http://rl-service:8001
      ROUTING_URL: http://routing-engine:8002
      ANTHROPIC_API_KEY: ${ANTHROPIC_API_KEY}
    depends_on: [postgres, redis, rl-service, routing-engine]

  frontend:
    build: ./frontend
    ports: ["3000:80"]
    environment:
      VITE_API_URL: http://backend:8080
      VITE_WS_URL: ws://backend:8080

volumes:
  pgdata:
```

### 6.2 Railway deployment steps

1. Push the repo to GitHub.
2. Connect Railway to the GitHub repo.
3. Set environment variables in Railway dashboard:
   `DB_PASSWORD`, `ANTHROPIC_API_KEY`.
4. Railway auto-detects `docker-compose.yml` and deploys all 5 services.
5. Assign custom domain (e.g., `supply-chain-demo.railway.app`).

**Pre-load strategy for the demo:** The `ncr_corridor.graphml` (~25 MB) and
`ppo_supply_chain_model_v5.zip` (~8 MB) are committed to a `/models` and
`/graph` directory in the repo (or mounted via Railway volumes) so startup
is instant — no graph download during the live demo.

---

## Phase 7 — Demo Day Script

**Total demo time: 8 minutes**

| Time  | Action | Expected result |
|-------|--------|-----------------|
| 0:00  | Open dashboard — normal conditions | Green heatmap, truck on baseline NH-48 route |
| 0:45  | Press **"Schedule Storm +5 min"** | Map shows pending disruption icon; risk gradients begin rising |
| 1:30  | Watch tick counter advance | Heatmap begins yellowing on NH-48 corridor |
| 2:30  | Tick 5 fires — storm hits | Red cascade spreading from Mahipalpur; RL panel shows `is_preemptive: true` |
| 3:00  | Claude alert appears in panel | "Storm intensifying on NH-48 — preemptive reroute recommended" |
| 3:30  | Press **"Approve Reroute"** | Truck smoothly re-animates onto KMP Expressway |
| 4:00  | Press **"Run Golden Path Demo"** | Side-by-side route comparison appears with cost delta |
| 5:30  | Open RL Insights panel | Weight history shows avoidance spike before storm hit — **proof of preemption** |
| 6:30  | Press **"Inject Traffic — Gurugram"** | Second cascade; system issues second alert simultaneously |
| 7:30  | Show `/risk/forecast` overlay | 6-minute lookahead heatmap appears — "seeing the future" |
| 8:00  | Q&A |  |

---

## Appendix A — API Reference Summary

| Service | Endpoint | Method | Purpose |
|---------|----------|--------|---------|
| RL Service (8001) | `/health` | GET | Status |
| | `/rl/weights` | POST | Legacy 6-D prediction |
| | `/predict/preemptive-weights` | POST | Full 15-D preemptive prediction |
| | `/rl/history` | GET | Last N predictions |
| | `/rl/disruption-alerts` | GET | Structured alerts for LLM |
| Routing Engine (8002) | `/health` | GET | Status |
| | `/route` | POST | A* route with preemptive heuristic |
| | `/predict/preemptive-weights` | POST | Calls RL service, returns weights |
| | `/route/demo` | POST | Golden Path demo |
| | `/route/demo-visual` | POST | GeoJSON for Maplibre |
| | `/risk/heatmap` | GET | Current grid heatmap |
| | `/risk/forecast` | GET | N-tick lookahead heatmap |
| | `/risk/inject/weather` | POST | Inject weather event now |
| | `/risk/inject/traffic` | POST | Inject traffic jam now |
| | `/risk/schedule` | POST | Schedule future disruption |
| | `/risk/reset` | POST | Reset to baseline |
| | `/ws/risk-stream` | WS | Live tick stream |

---

## Appendix B — Key Design Decisions & Justifications

**Why exponential avoidance scaling in the action space?**
Linear weights produce a flat reward landscape — the agent learns slowly because
small changes in weights yield small, noisy changes in route selection.
Exponential scaling concentrates the gradient: near `w=0` the cost multiplier
is 1.0 (ignore), near `w=2` it is `e²≈7.4` (strongly avoid).  The agent must
make decisive commitments, which pushes it toward the preemptive behaviour we want.

**Why tick-based cascade rather than continuous ODE?**
Continuous diffusion would require numerical integration at every A* edge
evaluation, making routing 100× slower.  Discrete ticks decouple the physics
simulation from the pathfinding — the risk state is always "latest known" rather
than "computed during search", which is both faster and more realistic (a
dispatcher queries the RL agent at discrete intervals, not continuously).

**Why the lookahead term in h(n) and not g(n)?**
Adding foresight to g(n) would double-count risk (once in the edge cost,
once in the accumulation).  The heuristic h(n) is the right place for a
*speculative* estimate of future cost — it biases the search direction without
affecting the optimality guarantee (since we use a consistent, admissible h).

**Why Fastify over Spring Boot for the orchestrator?**
Spring Boot would be the production choice.  For a hackathon, Fastify's
sub-millisecond startup, native async primitives, and tRPC integration reduce
boilerplate by ~60%, letting the team focus on demo polish rather than
configuration.  The service contract (REST + WebSocket) is identical — swapping
in Spring Boot post-hackathon requires only implementing the same routes.

**Why Claude API for alert generation?**
The alternative (a fine-tuned local model) requires GPU infrastructure.
Claude's API is available with a single key, produces consistently professional
prose from structured JSON, and supports streaming — so the dispatcher sees the
alert being "typed" in real time, which is dramatically more impressive in a demo
than a static pop-up.
