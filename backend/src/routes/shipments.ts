import { FastifyInstance } from 'fastify';
import { db } from '../db/client';
import { shipments } from '../db/schema';
import { eq } from 'drizzle-orm';

export default async function (fastify: FastifyInstance) {
  fastify.get('/', async (request, reply) => {
    return await db.select().from(shipments);
  });

  fastify.post('/', async (request, reply) => {
    const body = request.body as any;
    const result = await db.insert(shipments).values(body).returning();
    return result[0];
  });

  fastify.get('/:id', async (request, reply) => {
    const { id } = request.params as { id: string };
    const result = await db.query.shipments.findFirst({
      where: eq(shipments.id, id),
    });
    if (!result) return reply.status(404).send({ error: 'Not found' });
    return result;
  });
}
