import React, { useEffect, useState } from 'react';
import './App.css';
import { DigitalTwinMap } from './components/map/DigitalTwinMap';
import { Sidebar } from './components/dashboard/Sidebar';
import { DemoPanel } from './components/dashboard/DemoPanel';
import { DisruptionAlerts } from './components/dashboard/DisruptionAlerts';
import { RLInsightsPanel } from './components/dashboard/RLInsightsPanel';
import { RouteComparison } from './components/dashboard/RouteComparison';
import { pythonApi } from './services/api';
import { useTelemetrySocket } from './hooks/useTelemetrySocket';
import { useRouteStore } from './store/useRouteStore';
import { useVehicleStore } from './store/useVehicleStore';

function App() {
  const [heatmapData, setHeatmapData] = useState<any[]>([]);
  useTelemetrySocket(); // Connect WS

  const demoResult = useRouteStore((s) => s.demoResult);
  const updateVehicles = useVehicleStore((s) => s.updateVehicles);

  useEffect(() => {
    const fetchHeatmap = async () => {
      try {
        const res = await pythonApi.getHeatmap();
        if (res.data && res.data.zones) {
          setHeatmapData(res.data.zones);
        }
      } catch (err) {
        console.error('Failed to fetch heatmap', err);
      }
    };
    
    fetchHeatmap();
    const interval = setInterval(fetchHeatmap, 15000);
    return () => clearInterval(interval);
  }, []);

  // Truck simulator effect
  useEffect(() => {
    if (!demoResult) return;
    
    const activeRoute = demoResult.comparison?.route_changed 
      ? demoResult.rerouted_route 
      : demoResult.baseline_route;

    if (!activeRoute || !activeRoute.polyline || activeRoute.polyline.length === 0) return;

    let index = 0;
    const path = activeRoute.polyline;
    
    // Put truck at origin immediately
    updateVehicles([{
      id: 'TRK-001',
      lat: path[0].lat,
      lon: path[0].lon,
      bearing: 45,
    }]);

    const interval = setInterval(() => {
      index = (index + 1) % path.length;
      const pt = path[index];
      const prevPt = index > 0 ? path[index - 1] : path[0];
      
      // Calculate bearing
      const dy = pt.lat - prevPt.lat;
      const dx = Math.cos(Math.PI / 180 * prevPt.lat) * (pt.lon - prevPt.lon);
      const bearing = (Math.atan2(dx, dy) * 180) / Math.PI;

      updateVehicles([{
        id: 'TRK-001',
        lat: pt.lat,
        lon: pt.lon,
        bearing: bearing,
      }]);
    }, 500); // Move every 500ms

    return () => clearInterval(interval);
  }, [demoResult, updateVehicles]);

  return (
    <div className="app-layout">
      <Sidebar />
      <div className="main-content">
        <div className="map-wrapper">
          <DigitalTwinMap heatmapData={heatmapData} />
        </div>
        <div className="bottom-bar">
          <DemoPanel />
          <RouteComparison />
          <DisruptionAlerts />
          <RLInsightsPanel />
        </div>
      </div>
    </div>
  );
}

export default App;
