import { FastifyInstance } from 'fastify';
import axios from 'axios';
import { db } from '../db/client';
import { shipments, routeEvents } from '../db/schema';
import { eq } from 'drizzle-orm';
import { Queue } from 'bullmq';

export default async function (fastify: FastifyInstance, opts: { alertQueue: Queue, wsManager: any }) {
  const { alertQueue, wsManager } = opts;

  fastify.post('/:id/route', async (req, reply) => {
    const { id } = req.params as { id: string };
    const shipment = await db.query.shipments.findFirst({
      where: eq(shipments.id, id),
    });

    if (!shipment) {
      return reply.status(404).send({ error: 'Shipment not found' });
    }

    try {
      const rlUrl = process.env.RL_SERVICE_URL || 'http://127.0.0.1:8001';
      const weightsRes = await axios.post(`${rlUrl}/predict/preemptive-weights`, {
        state: req.body,
      });
      const weights = weightsRes.data;

      const routingUrl = process.env.ROUTING_URL || 'http://127.0.0.1:8002';
      const routeRes = await axios.post(`${routingUrl}/route`, {
        origin: shipment.origin,
        destination: shipment.destination,
        weights: weights.weights,
      });
      const route = routeRes.data;

      await db.insert(routeEvents).values({
        shipmentId: shipment.id,
        routeType: weights.is_preemptive ? 'preemptive' : 'baseline',
        polyline: route.polyline,
        etaMinutes: route.eta_minutes,
        costScore: route.cost_score,
        weightsUsed: weights.weights,
        isPreemptive: weights.is_preemptive,
      });

      wsManager.broadcast({ type: 'route_update', shipmentId: id, route, weights });

      if (weights.alert) {
        await alertQueue.add('enrich', {
          alert: weights.alert,
          shipmentId: id,
          priority: shipment.priority,
          cargoType: shipment.cargoType,
        });
      }

      return { route, weights };
    } catch (error: any) {
      fastify.log.error(error);
      return reply.status(500).send({ error: 'Failed to process route', details: error.message });
    }
  });
}
