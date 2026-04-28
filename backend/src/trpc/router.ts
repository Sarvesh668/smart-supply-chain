import { initTRPC } from '@trpc/server';
import { z } from 'zod';
import { db } from '../db/client';
import { shipments, routeEvents } from '../db/schema';
import { eq } from 'drizzle-orm';

const t = initTRPC.create();

export const appRouter = t.router({
  getShipments: t.procedure.query(async () => {
    return await db.select().from(shipments);
  }),
  
  createShipment: t.procedure
    .input(z.object({
      cargoType: z.string(),
      priority: z.number().min(1).max(10),
      origin: z.string(),
      destination: z.string(),
    }))
    .mutation(async ({ input }) => {
      const result = await db.insert(shipments).values(input).returning();
      return result[0];
    }),

  getRouteEvents: t.procedure
    .input(z.object({ shipmentId: z.string() }))
    .query(async ({ input }) => {
      return await db.select().from(routeEvents).where(eq(routeEvents.shipmentId, input.shipmentId));
    }),
});

export type AppRouter = typeof appRouter;
