import { create } from 'zustand';
import type { DisruptionAlert } from '../types';

interface AlertStore {
  alerts: DisruptionAlert[];
  addAlert: (alert: DisruptionAlert) => void;
  clearAlerts: () => void;
}

export const useAlertStore = create<AlertStore>((set) => ({
  alerts: [],
  addAlert: (alert) => set((state) => ({
    alerts: alert.type === 'RESET' ? [] : [alert, ...state.alerts].slice(0, 50),
  })),
  clearAlerts: () => set({ alerts: [] }),
}));
