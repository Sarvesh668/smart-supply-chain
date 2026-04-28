import React from 'react';
import { useAlertStore } from '../../store/useAlertStore';

export const DisruptionAlerts: React.FC = () => {
  const alerts = useAlertStore((s) => s.alerts);

  return (
    <div className="panel disruption-alerts">
      <div className="panel-header">
        <h3>⚠️ Disruptions</h3>
        <span className="alert-count">{alerts.length}</span>
      </div>
      <div className="panel-body">
        {alerts.length === 0 ? (
          <div className="no-alerts">
            <span className="no-alerts-icon">✅</span>
            <span>No active disruptions</span>
          </div>
        ) : (
          <div className="alert-list">
            {alerts.slice(0, 10).map((alert, i) => (
              <div key={i} className={`alert-item ${alert.type?.toLowerCase()}`}>
                <div className="alert-icon">
                  {alert.type === 'WEATHER' ? '⛈️' : alert.type === 'TRAFFIC' ? '🚗' : '🔄'}
                </div>
                <div className="alert-content">
                  <div className="alert-title">{alert.type} Event</div>
                  <div className="alert-detail">
                    {alert.message || `Severity: ${((alert.severity || 0) * 100).toFixed(0)}%`}
                  </div>
                  {alert.lat && alert.lon && (
                    <div className="alert-coords">
                      📍 {alert.lat?.toFixed(3)}, {alert.lon?.toFixed(3)}
                      {alert.radiusKm && ` • ${alert.radiusKm}km radius`}
                    </div>
                  )}
                </div>
                <div className="alert-time">
                  {alert.timestamp ? new Date(alert.timestamp).toLocaleTimeString() : ''}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};
