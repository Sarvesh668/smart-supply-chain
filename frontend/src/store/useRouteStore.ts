import { create } from 'zustand';
import type { DemoRouteResponse, RlWeightPrediction } from '../types';

interface RouteStore {
  demoResult: DemoRouteResponse | null;
  isLoading: boolean;
  error: string | null;
  rlHistory: RlWeightPrediction[];
  rlModelVersion: string;
  rlMode: string;
  
  setDemoResult: (result: DemoRouteResponse) => void;
  setLoading: (loading: boolean) => void;
  setError: (error: string | null) => void;
  setRlHistory: (predictions: RlWeightPrediction[], modelVersion: string, mode: string) => void;
  clearDemo: () => void;
}

export const useRouteStore = create<RouteStore>((set) => ({
  demoResult: null,
  isLoading: false,
  error: null,
  rlHistory: [],
  rlModelVersion: 'unknown',
  rlMode: 'unknown',
  
  setDemoResult: (result) => set({ demoResult: result, isLoading: false, error: null }),
  setLoading: (loading) => set({ isLoading: loading }),
  setError: (error) => set({ error, isLoading: false }),
  setRlHistory: (predictions, modelVersion, mode) => set({ 
    rlHistory: predictions, rlModelVersion: modelVersion, rlMode: mode 
  }),
  clearDemo: () => set({ demoResult: null, error: null }),
}));
