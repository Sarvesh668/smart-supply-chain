import React, { useEffect, useState, useMemo } from 'react';
import Map from 'react-map-gl/maplibre';
import 'maplibre-gl/dist/maplibre-gl.css';
import DeckGL from '@deck.gl/react';
// @ts-ignore
import { PathLayer, ScatterplotLayer } from '@deck.gl/layers';
// @ts-ignore
import { HeatmapLayer } from '@deck.gl/aggregation-layers';
import { ScenegraphLayer } from '@deck.gl/mesh-layers';
import { GLTFLoader } from '@loaders.gl/gltf';
import { useVehicleStore } from '../../store/useVehicleStore';
import { useRouteStore } from '../../store/useRouteStore';

interface Props {
  heatmapData?: Array<{ lat: number; lon: number; composite: number }>;
}

export const DigitalTwinMap: React.FC<Props> = ({ heatmapData }) => {
  const liveVehicles = useVehicleStore((s) => s.liveVehicles);
  const demoResult = useRouteStore((s) => s.demoResult);

  const [viewState, setViewState] = useState({
    longitude: 77.05,  // Centered on Delhi NCR / Gurugram Web
    latitude: 28.45,
    zoom: 10,
    pitch: 45,
    bearing: -10,
  });

  const [hasCentered, setHasCentered] = useState(false);

  const activeTruck = liveVehicles[0];
  useEffect(() => {
    if (activeTruck && !hasCentered) {
      setViewState((prev) => ({
        ...prev,
        longitude: activeTruck.lon,
        latitude: activeTruck.lat,
        zoom: 11,
      }));
      setHasCentered(true);
    }
  }, [activeTruck, hasCentered]);

  const layers = useMemo(() => {
    const result: any[] = [];

    if (heatmapData && heatmapData.length > 0) {
      result.push(
        new HeatmapLayer({
          id: 'risk-heatmap',
          data: heatmapData,
          getPosition: (d: any) => [d.lon, d.lat],
          getWeight: (d: any) => d.composite,
          radiusPixels: 40,
          intensity: 2,
          threshold: 0.1,
          colorRange: [
            [0, 128, 255, 80],
            [0, 255, 128, 100],
            [255, 255, 0, 140],
            [255, 128, 0, 180],
            [255, 0, 0, 220],
          ],
        })
      );
    }

    if (demoResult?.baseline_route?.polyline) {
      const path = demoResult.baseline_route.polyline.map((p) => [p.lon, p.lat]);
      result.push(
        new PathLayer({
          id: 'baseline-route',
          data: [{ path }],
          getPath: (d: any) => d.path,
          getColor: [59, 130, 246, 160],
          getWidth: 4,
          widthUnits: 'pixels',
          jointRounded: true,
          capRounded: true,
          getDashArray: [8, 4],
          dashJustified: true,
        })
      );
    }

    if (demoResult?.rerouted_route?.polyline) {
      const path = demoResult.rerouted_route.polyline.map((p) => [p.lon, p.lat]);
      result.push(
        new PathLayer({
          id: 'rerouted-route',
          data: [{ path }],
          getPath: (d: any) => d.path,
          getColor: [16, 185, 129, 220],
          getWidth: 5,
          widthUnits: 'pixels',
          jointRounded: true,
          capRounded: true,
        })
      );
    }

    if (demoResult?.weather_event?.injected) {
      const w = demoResult.weather_event;
      result.push(
        new ScatterplotLayer({
          id: 'weather-zone',
          data: [{ position: [w.location.lon, w.location.lat], radius: 25000 }],
          getPosition: (d: any) => d.position,
          getRadius: (d: any) => d.radius,
          getFillColor: [245, 158, 11, 50],
          getLineColor: [245, 158, 11, 180],
          lineWidthMinPixels: 2,
          stroked: true,
          filled: true,
          radiusUnits: 'meters',
        })
      );
    }

    if (demoResult?.baseline_route?.polyline?.length) {
      const poly = demoResult.baseline_route.polyline;
      const origin = poly[0];
      const dest = poly[poly.length - 1];
      result.push(
        new ScatterplotLayer({
          id: 'route-markers',
          data: [
            { position: [origin.lon, origin.lat], color: [34, 197, 94], label: 'origin' },
            { position: [dest.lon, dest.lat], color: [239, 68, 68], label: 'dest' },
          ],
          getPosition: (d: any) => d.position,
          getRadius: 600,
          getFillColor: (d: any) => [...d.color, 200],
          getLineColor: [255, 255, 255, 200],
          lineWidthMinPixels: 2,
          stroked: true,
          radiusUnits: 'meters',
        })
      );
    }

    if (liveVehicles.length > 0) {
      const currentZoom = viewState.zoom;
      const dynamicPixelScale = Math.max(1, (16 - currentZoom) * 2.5);

      result.push(
        new ScenegraphLayer({
          id: 'fleet-3d-layer',
          data: liveVehicles,
          scenegraph: '/models/truck.glb',
          loaders: [GLTFLoader],
          getPosition: (d: any) => [d.lon, d.lat, 0],
          getOrientation: (d: any) => [0, -d.bearing, 90],
          sizeUnits: 'pixels' as any,
          sizeScale: dynamicPixelScale,
          _lighting: 'pbr',
          transitions: {
            getPosition: { duration: 50 },
            getOrientation: { duration: 50 },
          },
        })
      );
    }

    return result;
  }, [liveVehicles, demoResult, heatmapData, viewState.zoom]);

  return (
    <div className="map-container">
      <DeckGL
        viewState={viewState as any}
        onViewStateChange={(e) => setViewState(e.viewState as any)}
        controller={true}
        layers={layers}
      >
        <Map mapStyle="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json" />
      </DeckGL>

      {activeTruck && (
        <div className="vehicle-hud">
          <div className="vehicle-hud-header">
            <span className="vehicle-id">{activeTruck.id}</span>
            <span className="status-badge active">● ACTIVE</span>
          </div>
          <div className="vehicle-hud-grid">
            <div className="hud-stat">
              <span className="hud-label">Lat</span>
              <span className="hud-value mono">{activeTruck.lat.toFixed(5)}</span>
            </div>
            <div className="hud-stat">
              <span className="hud-label">Lon</span>
              <span className="hud-value mono">{activeTruck.lon.toFixed(5)}</span>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};