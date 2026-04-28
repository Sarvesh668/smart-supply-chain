import { WebSocket } from 'ws';
import { FastifyInstance } from 'fastify';

export class WSManager {
  private clients: Set<any> = new Set();

  addClient(socket: any) {
    this.clients.add(socket);
    socket.on('close', () => this.clients.delete(socket));
  }

  broadcast(data: any) {
    const payload = JSON.stringify(data);
    for (const client of this.clients) {
      if (client.readyState === 1) { // OPEN
        client.send(payload);
      }
    }
  }
}

export function setupWSBridge(fastify: FastifyInstance, wsManager: WSManager) {
  const pythonWsUrl = process.env.ROUTING_WS_URL || 'ws://127.0.0.1:8002/ws/risk-stream';
  let pythonWs: WebSocket;

  function connect() {
    console.log(`Connecting to Python WS at ${pythonWsUrl}...`);
    pythonWs = new WebSocket(pythonWsUrl);

    pythonWs.on('message', (data) => {
      try {
        const parsed = JSON.parse(data.toString());
        wsManager.broadcast(parsed);
      } catch (e) {
        console.error('Error parsing Python WS message:', e);
      }
    });

    pythonWs.on('error', (err) => {
      console.error('Python WS Error:', err);
    });

    pythonWs.on('close', () => {
      console.log('Python WS connection closed. Reconnecting in 5s...');
      setTimeout(connect, 5000);
    });
  }

  connect();
}
