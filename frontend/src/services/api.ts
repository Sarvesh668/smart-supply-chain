import axios from 'axios';

const BACKEND_URL = import.meta.env.VITE_API_URL || 'http://localhost:8080';
const ROUTING_URL = 'http://localhost:8002';
const RL_URL = 'http://localhost:8001';

export const api = {
  runDemo: () => axios.post(`${BACKEND_URL}/api/shipments/demo/route`),
};

export const pythonApi = {
  getDemo: () => axios.post(`${ROUTING_URL}/route/demo`),
  getRlHealth: () => axios.get(`${RL_URL}/health`),
  getRlHistory: (limit = 20) => axios.get(`${RL_URL}/rl/history?limit=${limit}`),
  getHeatmap: () => axios.get(`${ROUTING_URL}/risk/heatmap`),
  injectWeather: () => axios.post(`${ROUTING_URL}/risk/inject/weather`),
  injectTraffic: () => axios.post(`${ROUTING_URL}/risk/inject/traffic`),
  scheduleStorm: () => axios.post(`${ROUTING_URL}/risk/schedule`),
  resetBaseline: () => axios.post(`${ROUTING_URL}/risk/reset`),
};
