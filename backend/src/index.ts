import fastify from 'fastify';
import { fastifyTRPCPlugin } from '@trpc/server/adapters/fastify';
import { appRouter } from './trpc/router';
import fastifyWebsocket from '@fastify/websocket';
import { WSManager, setupWSBridge } from './ws/bridge';
import dotenv from 'dotenv';
import { Queue } from 'bullmq';
import Redis from 'ioredis';

import shipmentRoutes from './routes/shipments';
import routingRoutes from './routes/routing';
import alertRoutes from './routes/alerts';

import { setupAlertWorker } from './workers/alertWorker';
import { setupTickPoller } from './workers/tickPoller';

dotenv.config();

const server = fastify({ logger: true });
const wsManager = new WSManager();

const redisConnection = new Redis(process.env.REDIS_URL || 'redis://localhost:6379', {
  maxRetriesPerRequest: null,
});
const alertQueue = new Queue('alerts', { connection: redisConnection });

// Start background workers
const alertWorker = setupAlertWorker(wsManager);
const { worker: pollerWorker, telemetryQueue } = setupTickPoller();

// Register WebSocket
server.register(fastifyWebsocket);

// Register tRPC
server.register(fastifyTRPCPlugin, {
  prefix: '/trpc',
  trpcOptions: { router: appRouter },
});

// Register Routes
server.register(shipmentRoutes, { prefix: '/api/shipments' });
server.register(routingRoutes, { prefix: '/api/shipments', alertQueue, wsManager });
server.register(alertRoutes, { prefix: '/api/alerts' });

// WebSocket endpoint for frontend
server.register(async (fastify) => {
  fastify.get('/ws', { websocket: true }, (connection, req) => {
    // fastify-websocket v10+ passes the WebSocket instance directly as connection
    wsManager.addClient(connection);
    connection.send(JSON.stringify({ type: 'welcome', msg: 'Connected to Supply Chain Orchestrator' }));
  });
});

const start = async () => {
  try {
    await server.listen({ port: 8080, host: '0.0.0.0' });
    setupWSBridge(server, wsManager);
    console.log('Server listening on http://localhost:8080');
  } catch (err) {
    server.log.error(err);
    process.exit(1);
  }
};

start();
