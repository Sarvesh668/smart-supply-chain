import React from 'react';
import { useRouteStore } from '../../store/useRouteStore';

export const RouteComparison: React.FC = () => {
  const demoResult = useRouteStore((s) => s.demoResult);

  if (!demoResult) return null;

  const baseline = demoResult.baseline_route;
  const rerouted = demoResult.rerouted_route;
  if (!baseline || !rerouted) return null;

  const rows = [
    { label: 'ETA', base: `${baseline.eta_minutes?.toFixed(1)} min`, alt: `${rerouted.eta_minutes?.toFixed(1)} min`, icon: '⏱️' },
    { label: 'Distance', base: `${baseline.distance_km?.toFixed(1)} km`, alt: `${rerouted.distance_km?.toFixed(1)} km`, icon: '📏' },
    { label: 'Cost Score', base: baseline.cost_score?.toFixed(2), alt: rerouted.cost_score?.toFixed(2), icon: '💰' },
    { label: 'Nodes', base: baseline.node_count, alt: rerouted.node_count, icon: '📍' },
  ];

  return (
    <div className="panel route-comparison">
      <div className="panel-header">
        <h3>📊 Route Comparison</h3>
      </div>
      <div className="panel-body">
        <table className="comparison-table">
          <thead>
            <tr>
              <th></th>
              <th><span className="route-tag baseline">Baseline</span></th>
              <th><span className="route-tag rerouted">Rerouted</span></th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.label}>
                <td className="comp-label">{row.icon} {row.label}</td>
                <td className="comp-value">{row.base}</td>
                <td className="comp-value highlight">{row.alt}</td>
              </tr>
            ))}
          </tbody>
        </table>

        {/* Weight comparison */}
        {baseline.weights && rerouted.weights && (
          <div className="weights-comparison">
            <h4>RL Weights Applied</h4>
            <div className="weight-bars">
              {Object.keys(rerouted.weights).map((key) => (
                <div key={key} className="weight-bar-row">
                  <span className="weight-key">{key.replace('w_', '')}</span>
                  <div className="weight-bar-track">
                    <div
                      className="weight-bar-fill"
                      style={{ width: `${(rerouted.weights[key] / 2.0) * 100}%` }}
                    />
                  </div>
                  <span className="weight-val">{rerouted.weights[key]?.toFixed(2)}</span>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
