import { pgTable, uuid, text, integer, timestamp, doublePrecision, boolean, jsonb, serial, customType } from 'drizzle-orm/pg-core';

// Custom type for PostGIS Geography Point
const geography = customType<{ data: string } & { driverData: string }>({
  dataType() {
    return 'geography(point, 4326)';
  },
});

export const shipments = pgTable('shipments', {
  id: uuid('id').primaryKey().defaultRandom(),
  cargoType: text('cargo_type').notNull(),
  priority: integer('priority').notNull(),
  origin: geography('origin'),
  destination: geography('destination'),
  status: text('status').default('PENDING'),
  createdAt: timestamp('created_at', { withTimezone: true }).defaultNow(),
});

export const routeEvents = pgTable('route_events', {
  id: uuid('id').primaryKey().defaultRandom(),
  shipmentId: uuid('shipment_id').references(() => shipments.id),
  routeType: text('route_type'), // 'baseline' | 'rerouted' | 'preemptive'
  polyline: jsonb('polyline'),
  etaMinutes: doublePrecision('eta_minutes'),
  costScore: doublePrecision('cost_score'),
  weightsUsed: jsonb('weights_used'),
  isPreemptive: boolean('is_preemptive').default(false),
  createdAt: timestamp('created_at', { withTimezone: true }).defaultNow(),
});

export const riskTelemetry = pgTable('risk_telemetry', {
  time: timestamp('time', { withTimezone: true }).notNull(),
  tick: integer('tick'),
  trafficAvg: doublePrecision('traffic_avg'),
  weatherAvg: doublePrecision('weather_avg'),
  congestionAvg: doublePrecision('congestion_avg'),
  composite: doublePrecision('composite'),
  zoneCount: integer('zone_count'),
});

export const rlPredictions = pgTable('rl_predictions', {
  id: uuid('id').primaryKey().defaultRandom(),
  shipmentId: uuid('shipment_id'),
  stateVector: jsonb('state_vector'),
  weights: jsonb('weights'),
  isPreemptive: boolean('is_preemptive'),
  confidence: doublePrecision('confidence'),
  inferenceMs: doublePrecision('inference_ms'),
  createdAt: timestamp('created_at', { withTimezone: true }).defaultNow(),
});

export const riskZones = pgTable('risk_zones', {
  id: serial('id').primaryKey(),
  tick: integer('tick'),
  location: geography('location'),
  composite: doublePrecision('composite'),
  traffic: doublePrecision('traffic'),
  weather: doublePrecision('weather'),
  recordedAt: timestamp('recorded_at', { withTimezone: true }).defaultNow(),
});
