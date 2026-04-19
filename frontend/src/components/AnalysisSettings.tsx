import { useAnalysisStore } from '../stores/analysisStore';
import {
  FUSION_STRATEGY_OPTIONS,
  TER_MODEL_OPTIONS,
  type FusionStrategyKey,
  type TerModelKey,
} from '../config/analysisOptions';

export default function AnalysisSettings() {
  const selectedTerModel = useAnalysisStore(s => s.selectedTerModel);
  const selectedFusionStrategy = useAnalysisStore(s => s.selectedFusionStrategy);
  const setSelectedTerModel = useAnalysisStore(s => s.setSelectedTerModel);
  const setSelectedFusionStrategy = useAnalysisStore(s => s.setSelectedFusionStrategy);

  const terDescription =
    TER_MODEL_OPTIONS.find(o => o.value === selectedTerModel)?.description ?? '';
  const fusionDescription =
    FUSION_STRATEGY_OPTIONS.find(o => o.value === selectedFusionStrategy)?.description ?? '';

  return (
    <div className="bg-zinc-900/50 border border-zinc-800 rounded-2xl p-5 mb-4 space-y-4">
      <div className="text-xs uppercase tracking-wider text-zinc-500 font-semibold">
        Analysis settings
      </div>

      <div className="space-y-1.5">
        <label
          htmlFor="ter-model"
          className="block text-sm font-medium text-zinc-300"
        >
          Text emotion model
        </label>
        <select
          id="ter-model"
          value={selectedTerModel}
          onChange={(e) => setSelectedTerModel(e.target.value as TerModelKey)}
          className="w-full bg-zinc-800 border border-zinc-700 text-zinc-200 rounded-lg
                     px-3 py-2 text-sm focus:outline-none focus:border-purple-400
                     focus:ring-1 focus:ring-purple-400/30 transition-colors"
        >
          {TER_MODEL_OPTIONS.map(opt => (
            <option key={opt.value} value={opt.value}>
              {opt.label}
            </option>
          ))}
        </select>
        <p className="text-xs text-zinc-500 leading-snug">{terDescription}</p>
      </div>

      <div className="space-y-1.5">
        <label
          htmlFor="fusion-strategy"
          className="block text-sm font-medium text-zinc-300"
        >
          SER ↔ TER fusion strategy
        </label>
        <select
          id="fusion-strategy"
          value={selectedFusionStrategy}
          onChange={(e) => setSelectedFusionStrategy(e.target.value as FusionStrategyKey)}
          className="w-full bg-zinc-800 border border-zinc-700 text-zinc-200 rounded-lg
                     px-3 py-2 text-sm focus:outline-none focus:border-purple-400
                     focus:ring-1 focus:ring-purple-400/30 transition-colors"
        >
          {FUSION_STRATEGY_OPTIONS.map(opt => (
            <option key={opt.value} value={opt.value}>
              {opt.label}
            </option>
          ))}
        </select>
        <p className="text-xs text-zinc-500 leading-snug">{fusionDescription}</p>
      </div>
    </div>
  );
}
