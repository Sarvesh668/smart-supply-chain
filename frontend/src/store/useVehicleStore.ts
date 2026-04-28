import { create } from 'zustand';
import type { Vehicle } from '../types';

export interface VehicleStore {
  liveVehicles: Vehicle[];
  updateVehicles: (vehicles: Vehicle[]) => void;
}

export const useVehicleStore = create<VehicleStore>((set) => ({
  liveVehicles: [],
  updateVehicles: (newVehicles) => set((state) => {
  const map = new Map(state.liveVehicles.map(v => [v.id, v]));
  newVehicles.forEach(v => map.set(v.id, v));
  return { liveVehicles: Array.from(map.values()) };
}),
}));