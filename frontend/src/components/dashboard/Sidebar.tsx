import React from 'react';
import { pythonApi } from '../../services/api';

export const Sidebar: React.FC = () => {
  return (
    <div className="sidebar">
      <div className="sidebar-header">
        <div className="logo">
          <span className="logo-icon">🌐</span>
          <div>
            <h1>SmartSupplyChain</h1>
            <div className="logo-subtitle">Digital Twin</div>
          </div>
        </div>
      </div>
      
      <div className="sidebar-section">
        <h4 className="section-title">System Status</h4>
        <div className="status-grid">
          <div className="status-item">
            <div className="status-dot online"></div>
            <span>RL Brain (v5)</span>
          </div>
          <div className="status-item">
            <div className="status-dot online"></div>
            <span>Routing Engine</span>
          </div>
          <div className="status-item">
            <div className="status-dot online"></div>
            <span>Live Telemetry</span>
          </div>
        </div>
      </div>

      <div className="sidebar-section">
        <h4 className="section-title">Scenario Controls</h4>
        <div className="action-buttons">
          <button className="btn-outline" onClick={() => pythonApi.injectWeather()}>
            💧 Inject Weather — NH-48
          </button>
          <button className="btn-outline" onClick={() => pythonApi.injectTraffic()}>
            🚗 Inject Traffic — Gurugram
          </button>
          <button className="btn-outline" onClick={() => pythonApi.scheduleStorm()}>
            ⏭ Schedule Storm +5 min
          </button>
          <button className="btn-outline danger" onClick={() => pythonApi.resetBaseline()}>
            🔄 Reset to Baseline
          </button>
        </div>
      </div>
    </div>
  );
};
