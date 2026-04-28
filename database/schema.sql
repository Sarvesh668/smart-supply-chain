-- Shipments
CREATE TABLE IF NOT EXISTS shipments (
  id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  cargo_type    TEXT NOT NULL,
  priority      INT  NOT NULL CHECK (priority BETWEEN 1 AND 10),
  origin        GEOGRAPHY(POINT, 4326),
  destination   GEOGRAPHY(POINT, 4326),
  status        TEXT DEFAULT 'PENDING',
  created_at    TIMESTAMPTZ DEFAULT NOW()
);

-- Route decisions
CREATE TABLE IF NOT EXISTS route_events (
  id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  shipment_id     UUID REFERENCES shipments(id),
  route_type      TEXT,
  polyline        JSONB,
  eta_minutes     FLOAT,
  cost_score      FLOAT,
  weights_used    JSONB,
  is_preemptive   BOOLEAN DEFAULT FALSE,
  created_at      TIMESTAMPTZ DEFAULT NOW()
);

-- Live risk telemetry
CREATE TABLE IF NOT EXISTS risk_telemetry (
  time        TIMESTAMPTZ NOT NULL,
  tick        INT,
  traffic_avg FLOAT,
  weather_avg FLOAT,
  congestion_avg FLOAT,
  composite   FLOAT,
  zone_count  INT
);

DO $$
BEGIN
  IF EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'timescaledb') THEN
    IF NOT EXISTS (SELECT FROM _timescaledb_catalog.hypertable WHERE table_name = 'risk_telemetry') THEN
      PERFORM create_hypertable('risk_telemetry', 'time');
    END IF;
  ELSE
    RAISE NOTICE 'TimescaleDB extension not found, skipping hypertable creation.';
  END IF;
EXCEPTION WHEN OTHERS THEN
  RAISE NOTICE 'Could not create hypertable: %', SQLERRM;
END $$;

-- RL prediction log
CREATE TABLE IF NOT EXISTS rl_predictions (
  id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  shipment_id   UUID,
  state_vector  JSONB,
  weights       JSONB,
  is_preemptive BOOLEAN,
  confidence    FLOAT,
  inference_ms  FLOAT,
  created_at    TIMESTAMPTZ DEFAULT NOW()
);

-- High-risk zones
CREATE TABLE IF NOT EXISTS risk_zones (
  id          SERIAL PRIMARY KEY,
  tick        INT,
  location    GEOGRAPHY(POINT, 4326),
  composite   FLOAT,
  traffic     FLOAT,
  weather     FLOAT,
  recorded_at TIMESTAMPTZ DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS risk_zones_location_idx ON risk_zones USING GIST (location);
