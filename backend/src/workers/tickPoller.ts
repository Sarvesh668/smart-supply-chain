import { Worker, Queue } from 'bullmq';
import Redis from 'ioredis';
import axios from 'axios';
import { db } from '../db/client';
import { riskTelemetry, riskZones } from '../db/schema';
import dotenv from 'dotenv';

dotenv.config();

const redisConnection = new Redis(process.env.REDIS_URL || 'redis://localhost:6379', {
  maxRetriesPerRequest: null,
});

export function setupTickPoller() {
  const telemetryQueue = new Queue('telemetry', { connection: redisConnection });

  const worker = new Worker('telemetry', async (job) => {
    if (job.name === 'poll') {
      const routingUrl = process.env.ROUTING_URL || 'http://127.0.0.1:8002';
      
      try {
        const res = await axios.get(`${routingUrl}/risk/heatmap`);
        const data = res.data;

        // data is expected to have { tick, traffic_avg, weather_avg, congestion_avg, composite, zones }
        
        await db.insert(riskTelemetry).values({
          time: new Date(),
          tick: data.tick,
          trafficAvg: data.traffic_avg,
          weatherAvg: data.weather_avg,
          congestionAvg: data.congestion_avg,
          composite: data.composite,
          zoneCount: data.zones?.length || 0,
        });

        if (data.zones && data.zones.length > 0) {
          for (const zone of data.zones) {
            await db.insert(riskZones).values({
              tick: data.tick,
              location: JSON.stringify(zone.location),
              composite: zone.composite,
              traffic: zone.traffic,
              weather: zone.weather,
            });
          }
        }

        console.log(`Polled telemetry for tick ${data.tick}`);
      } catch (e) {
        console.error('Failed to poll telemetry:', e);
      }
    }
  }, { connection: redisConnection });

  // Schedule the polling job if not already scheduled
  telemetryQueue.add('poll', {}, {
    repeat: {
      every: 15000, // 15 seconds
    }
  });

  console.log('Telemetry Poller Worker started');
  return { worker, telemetryQueue };
}
