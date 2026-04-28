import React from 'react';

interface Props {
  label: string;
  value: string | number;
  suffix?: string;
  icon?: string;
  trend?: 'up' | 'down' | 'neutral';
  color?: string;
}

export const StatCard: React.FC<Props> = ({ label, value, suffix, icon, trend, color }) => (
  <div className="stat-card" style={{ borderLeftColor: color || 'var(--accent)' }}>
    <div className="stat-label">
      {icon && <span className="stat-icon">{icon}</span>}
      {label}
    </div>
    <div className="stat-value">
      {value}
      {suffix && <span className="stat-suffix">{suffix}</span>}
      {trend && trend !== 'neutral' && (
        <span className={`stat-trend ${trend}`}>
          {trend === 'up' ? '↑' : '↓'}
        </span>
      )}
    </div>
  </div>
);
