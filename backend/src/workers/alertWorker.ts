import { Worker } from 'bullmq';
import Redis from 'ioredis';
import Anthropic from '@anthropic-ai/sdk';
import dotenv from 'dotenv';
import { WSManager } from '../ws/bridge';

dotenv.config();

const anthropic = new Anthropic({
  apiKey: process.env.GOOGLE_API_KEY || '',
});

const redisConnection = new Redis(process.env.REDIS_URL || 'redis://localhost:6379', {
  maxRetriesPerRequest: null,
});

export function setupAlertWorker(wsManager: WSManager) {
  const worker = new Worker('alerts', async (job) => {
    if (job.name === 'enrich') {
      const { alert, shipmentId, priority, cargoType } = job.data;

      const systemPrompt = `
You are the AI dispatcher assistant for a pharmaceutical supply chain platform.
You receive structured JSON about an imminent route disruption and output a 
concise, urgent, actionable alert (2-3 sentences maximum).
Tone: professional, calm, specific. No jargon. State what is happening,
where, and what action is recommended.
`;

      const userPrompt = `
Disruption data:
- Shipment ID: ${shipmentId}
- Shipment priority: ${priority}/10 (${cargoType})
- Bottleneck probability: ${alert.bottleneck_prob * 100}%
- Weather/Traffic data: ${JSON.stringify(alert)}

Generate the dispatcher alert.
`;

      try {
        const response = await anthropic.messages.create({
          model: "claude-3-5-sonnet-20240620",
          max_tokens: 1024,
          system: systemPrompt,
          messages: [{ role: "user", content: userPrompt }],
        });

        const message = response.content[0].type === 'text' ? response.content[0].text : 'No alert generated';
        console.log('Generated Alert:', message);
        
        // Broadcast the LLM alert to the frontend via WebSocket
        wsManager.broadcast({
          type: 'llm_alert',
          shipmentId,
          message,
          timestamp: new Date().toISOString(),
        });
        
      } catch (e) {
        console.error('Failed to generate LLM alert:', e);
      }
    }
  }, { connection: redisConnection });

  console.log('Alert Worker started');
  return worker;
}
