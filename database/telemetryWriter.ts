import { pool } from './client';

export async function writeTelemetryTick(tickData: {
  tick: number;
  traffic_avg: number;
  weather_avg: number;
  congestion_avg: number;
  composite: number;
  zones: Array<{ lon: number; lat: number; composite: number; traffic: number; weather: number }>;
}) {
  const client = await pool.connect();
  
  try {
    await client.query('BEGIN');

    const telemetryQuery = `
      INSERT INTO risk_telemetry (time, tick, traffic_avg, weather_avg, congestion_avg, composite, zone_count)
      VALUES (NOW(), $1, $2, $3, $4, $5, $6)
    `;
    await client.query(telemetryQuery, [
      tickData.tick, tickData.traffic_avg, tickData.weather_avg, 
      tickData.congestion_avg, tickData.composite, tickData.zones.length
    ]);

    if (tickData.zones.length > 0) {
      const zoneQuery = `
        INSERT INTO risk_zones (tick, location, composite, traffic, weather)
        VALUES ($1, ST_SetSRID(ST_MakePoint($2, $3), 4326), $4, $5, $6)
      `;
      for (const zone of tickData.zones) {
        await client.query(zoneQuery, [
          tickData.tick, zone.lon, zone.lat, zone.composite, zone.traffic, zone.weather
        ]);
      }
    }

    await client.query('COMMIT');
    console.log(`✅ Tick ${tickData.tick} telemetry written successfully.`);
  } catch (error) {
    await client.query('ROLLBACK');
    console.error(`❌ Failed to write telemetry for tick ${tickData.tick}:`, error);
  } finally {
    client.release();
  }
}
