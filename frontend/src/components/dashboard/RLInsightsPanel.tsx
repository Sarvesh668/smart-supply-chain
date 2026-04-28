import React, { useEffect, useState } from 'react';
import { pythonApi } from '../../services/api';
import { useRouteStore } from '../../store/useRouteStore';

export const RLInsightsPanel: React.FC = () => {
  const { rlHistory, rlModelVersion, rlMode, setRlHistory } = useRouteStore();
  const [autoRefresh, setAutoRefresh] = useState(false);

  const fetchHistory = async () => {
    try {
      const res = await pythonApi.getRlHistory(20);
      setRlHistory(res.data.predictions, res.data.model_version, res.data.mode);
    } catch { /* ignore */ }
  };

  useEffect(() => {
    fetchHistory();
    if (autoRefresh) {
      const interval = setInterval(fetchHistory, 5000);
      return () => clearInterval(interval);
    }
  }, [autoRefresh]);

  const latest = rlHistory.length > 0 ? rlHistory[rlHistory.length - 1] : null;

  return (
    <div className="panel rl-insights">
      <div className="panel-header">
        <h3>🧠 RL Insights</h3>
        <label className="toggle-label">
          <input type="checkbox" checked={autoRefresh} onChange={(e) => setAutoRefresh(e.target.checked)} />
          Auto
        </label>
      </div>
      <div className="panel-body">
        <div className="rl-status-bar">
          <span className={`mode-chip ${rlMode}`}>{rlMode.toUpperCase()}</span>
          <span className="model-version">{rlModelVersion}</span>
          <span className="prediction-count">{rlHistory.length} predictions</span>
        </div>

        {latest && (
          <div className="latest-prediction">
            <h4>Latest Prediction</h4>
            <div className="weight-bars">
              {Object.entries(latest.weights).map(([key, value]) => (
                <div key={key} className="weight-bar-row">
                  <span className="weight-key">{key.replace('w_', '')}</span>
                  <div className="weight-bar-track">
                    <div
                      className="weight-bar-fill"
                      style={{
                        width: `${(value / 2.0) * 100}%`,
                        background: getWeightColor(key),
                      }}
                    />
                  </div>
                  <span className="weight-val">{value.toFixed(3)}</span>
                </div>
              ))}
            </div>

            <div className="confidence-meter">
              <span>Confidence</span>
              <div className="confidence-track">
                <div
                  className="confidence-fill"
                  style={{ width: `${latest.confidence * 100}%` }}
                />
              </div>
              <span className="confidence-value">{(latest.confidence * 100).toFixed(0)}%</span>
            </div>

            <div className="inference-time">
              ⚡ {latest.inference_ms.toFixed(1)}ms inference
            </div>
          </div>
        )}

        {rlHistory.length > 1 && (
          <div className="prediction-timeline">
            <h4>Weight Timeline</h4>
            <div className="mini-chart">
              {rlHistory.slice(-10).map((pred, i) => (
                <div key={i} className="timeline-bar-group">
                  {Object.entries(pred.weights).map(([key, value]) => (
                    <div
                      key={key}
                      className="timeline-bar"
                      style={{
                        height: `${(value / 2.0) * 40}px`,
                        background: getWeightColor(key),
                      }}
                      title={`${key}: ${value.toFixed(2)}`}
                    />
                  ))}
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};

function getWeightColor(key: string): string {
  switch (key) {
    case 'w_traffic': return '#3b82f6';
    case 'w_weather': return '#f59e0b';
    case 'w_congestion': return '#ef4444';
    case 'w_priority': return '#8b5cf6';
    default: return '#6b7280';
  }
}
