import React, { useState } from 'react';
import { api, pythonApi } from '../../services/api';
import { useRouteStore } from '../../store/useRouteStore';
import { StatCard } from '../common/StatCard';

export const DemoPanel: React.FC = () => {
  const { demoResult, isLoading, error, setDemoResult, setLoading, setError } = useRouteStore();
  const [rlHealth, setRlHealth] = useState<any>(null);

  const handleRunDemo = async () => {
    setLoading(true);
    try {
      // Try backend first, fall back to direct Python
      let result;
      try {
        const res = await api.runDemo();
        result = res.data;
      } catch {
        const res = await pythonApi.getDemo();
        result = res.data;
      }
      setDemoResult(result);

      // Also fetch RL health
      try {
        const rlRes = await pythonApi.getRlHealth();
        setRlHealth(rlRes.data);
      } catch { /* ignore */ }
    } catch (err: any) {
      setError(err.message || 'Failed to run demo');
    }
  };

  const comparison = demoResult?.comparison;

  return (
    <div className="panel demo-panel">
      <div className="panel-header">
        <h3>🎯 Golden Path Demo</h3>
      </div>
      <div className="panel-body">
        <button className="btn-primary" onClick={handleRunDemo} disabled={isLoading}>
          {isLoading ? '⏳ Computing...' : '▶ Run Demo'}
        </button>

        {error && <div className="alert-error">❌ {error}</div>}

        {demoResult && comparison && (
          <div className="demo-results">
            <div className="demo-stats-grid">
              <StatCard
                label="Route Changed"
                value={comparison.route_changed ? 'YES' : 'NO'}
                icon="🔄"
                color={comparison.route_changed ? '#10b981' : '#ef4444'}
              />
              <StatCard
                label="Cost Delta"
                value={comparison.cost_delta_percent?.toFixed(1) || '0'}
                suffix="%"
                icon="💰"
                trend={comparison.cost_delta_percent > 0 ? 'up' : 'down'}
                color="#f59e0b"
              />
              <StatCard
                label="ETA Delta"
                value={comparison.eta_delta_minutes?.toFixed(1) || '0'}
                suffix="min"
                icon="⏱️"
                color="#3b82f6"
              />
              <StatCard
                label="Distance Delta"
                value={comparison.distance_delta_km?.toFixed(1) || '0'}
                suffix="km"
                icon="📏"
                color="#8b5cf6"
              />
            </div>

            {demoResult.rl_service && (
              <div className="rl-service-info">
                <span className="rl-mode-badge">{demoResult.rl_service.mode?.toUpperCase()}</span>
                <span className="rl-confidence">
                  Confidence: {(demoResult.rl_service.confidence * 100).toFixed(0)}%
                </span>
              </div>
            )}

            <div className="demo-reason">
              {comparison.reason || 'Weather reroute scenario'}
            </div>
          </div>
        )}

        {rlHealth && (
          <div className="rl-health-badge">
            🧠 RL: {rlHealth.mode} | {rlHealth.model_version}
          </div>
        )}
      </div>
    </div>
  );
};
