import { create } from 'zustand';
import type { AnalysisResult } from '../types/emotion';
import {
  DEFAULT_FUSION_STRATEGY,
  DEFAULT_TER_MODEL,
  type FusionStrategyKey,
  type TerModelKey,
} from '../config/analysisOptions';

type Status = 'idle' | 'uploading' | 'pending' | 'processing' | 'completed' | 'failed';

interface AnalysisStore {
  status: Status;
  jobId: string | null;
  result: AnalysisResult | null;
  error: string | null;
  audioUrl: string | null;
  selectedTerModel: TerModelKey;
  selectedFusionStrategy: FusionStrategyKey;
  setSelectedTerModel: (m: TerModelKey) => void;
  setSelectedFusionStrategy: (s: FusionStrategyKey) => void;
  uploadFile: (file: File) => Promise<void>;
  reset: () => void;
}

const store = create<AnalysisStore>((set, get) => ({
  status: 'idle',
  jobId: null,
  result: null,
  error: null,
  audioUrl: null,
  selectedTerModel: DEFAULT_TER_MODEL,
  selectedFusionStrategy: DEFAULT_FUSION_STRATEGY,

  setSelectedTerModel: (m) => set({ selectedTerModel: m }),
  setSelectedFusionStrategy: (s) => set({ selectedFusionStrategy: s }),

  uploadFile: async (file: File) => {
    const prevUrl = get().audioUrl;
    if (prevUrl) URL.revokeObjectURL(prevUrl);

    const audioUrl = URL.createObjectURL(file);

    set({ status: 'uploading', result: null, error: null, jobId: null, audioUrl });

    try {
      const formData = new FormData();
      formData.append('file', file);
      formData.append('text_emotion_model', get().selectedTerModel);
      formData.append('fusion_strategy', get().selectedFusionStrategy);
      const uploadRes = await fetch('/api/v1/analyze', { method: 'POST', body: formData });
      if (!uploadRes.ok) {
        const err = await uploadRes.json().catch(() => ({ detail: 'Upload failed' }));
        throw new Error(err.detail || `Upload failed (${uploadRes.status})`);
      }
      const { job_id } = await uploadRes.json();
      set({ status: 'pending', jobId: job_id });

      const poll = async () => {
        const res = await fetch(`/api/v1/analyze/${job_id}`);
        if (!res.ok) throw new Error('Polling failed');
        const data = await res.json();

        if (data.status === 'completed') {
          set({ status: 'completed', result: data.result });
          return;
        }
        if (data.status === 'failed') {
          throw new Error(data.error || 'Analysis failed');
        }
        if (data.status === 'processing') {
          set({ status: 'processing' });
        }

        await new Promise(r => setTimeout(r, 1500));
        if (get().status !== 'idle') {
          await poll();
        }
      };

      await poll();
    } catch (e: any) {
      set({ status: 'failed', error: e.message || String(e) });
    }
  },

  reset: () => {
    const prevUrl = get().audioUrl;
    if (prevUrl) URL.revokeObjectURL(prevUrl);
    // Keep user settings; only clear the analysis state
    set({ status: 'idle', jobId: null, result: null, error: null, audioUrl: null });
  },
}));

if (typeof window !== 'undefined') {
  (window as any).__analysisStore = store;
}

export const useAnalysisStore = store;
