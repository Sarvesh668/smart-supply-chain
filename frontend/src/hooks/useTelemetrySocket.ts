import { useEffect, useRef } from 'react';
import { useVehicleStore } from '../store/useVehicleStore';
import { useRouteStore } from '../store/useRouteStore';
import { useAlertStore } from '../store/useAlertStore';

/**
 * Native WebSocket hook for Fastify backend WS connection
 */
export const useTelemetrySocket = () => {
  const updateVehicles = useVehicleStore((s) => s.updateVehicles);
  const setDemoResult = useRouteStore((s) => s.setDemoResult);
  const addAlert = useAlertStore((s) => s.addAlert);
  const wsRef = useRef<WebSocket | null>(null);

  useEffect(() => {
    let reconnectTimeout: NodeJS.Timeout;
    
    function connect() {
      const wsUrl = import.meta.env.VITE_WS_URL || `ws://${window.location.host}/ws`;
      const ws = new WebSocket(wsUrl);
      wsRef.current = ws;

      ws.onopen = () => {
        console.log('✅ Connected to Orchestrator WebSocket');
      };

      ws.onmessage = (event) => {
        try {
          const payload = JSON.parse(event.data);
          
          if (payload.type === 'welcome') {
             console.log(payload.msg);
          } else if (payload.type === 'llm_alert') {
             // Dispatcher alert from Anthropic
             console.log('⚠️ LLM Alert:', payload);
             addAlert({
                type: 'DISRUPTION',
                message: payload.message,
                timestamp: payload.timestamp,
                severity: 0.9
             });
          } else if (payload.type === 'route_update') {
             // We could update demoResult if this is a route update
             console.log('🔄 Route update:', payload);
          } else if (payload.tick !== undefined && payload.zones) {
             // Python risk-stream tick broadcasted
             // Currently we fetch heatmap via REST in App.tsx, but we could also process WS here if we want
          }
        } catch (e) {
           console.error('Error parsing WS message', e);
        }
      };

      ws.onerror = (error) => {
        console.error('❌ WebSocket error', error);
      };

      ws.onclose = () => {
        console.log('❌ WebSocket closed, reconnecting...');
        reconnectTimeout = setTimeout(connect, 5000);
      };
    }
    
    connect();

    return () => {
      clearTimeout(reconnectTimeout);
      if (wsRef.current) {
        wsRef.current.close();
      }
    };
  }, [updateVehicles, setDemoResult, addAlert]);
};