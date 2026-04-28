import { FastifyInstance } from 'fastify';
import { db } from '../db/client';
import { rlPredictions } from '../db/schema';
import { desc } from 'drizzle-orm';

export default async function (fastify: FastifyInstance) {
  fastify.get('/', async (request, reply) => {
    // Return recent predictions and alerts
    return await db.select().from(rlPredictions).orderBy(desc(rlPredictions.createdAt)).limit(50);
  });
}
