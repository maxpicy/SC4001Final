// Must stay in sync with ALLOWED_TER_MODELS + ALLOWED_FUSION_STRATEGIES in backend/app/api/routes/analyze.py.
// The backend may drop TER options when a local checkpoint is missing; we list all statically and let the backend 400 surface mismatches.

export interface OptionDescriptor<V extends string = string> {
  value: V;
  label: string;
  description: string;
}

export type TerModelKey =
  | 'modernbert-large-balanced'
  | 'modernbert-base-balanced'
  | 'j-hartmann';

export const TER_MODEL_OPTIONS: OptionDescriptor<TerModelKey>[] = [
  {
    value: 'modernbert-large-balanced',
    label: 'ModernBERT-large (in-house, balanced)',
    description: 'Default. Best label diversity; ~1.5 GB. Trained on 6-dataset balanced merge.',
  },
  {
    value: 'modernbert-base-balanced',
    label: 'ModernBERT-base (in-house, balanced)',
    description: 'Faster, ~600 MB; comparable accuracy on most words.',
  },
  {
    value: 'j-hartmann',
    label: 'j-hartmann (pretrained baseline)',
    description: 'DistilRoBERTa baseline, ~300 MB. Always available.',
  },
];

export const DEFAULT_TER_MODEL: TerModelKey = 'modernbert-large-balanced';

export type FusionStrategyKey =
  | 'confidence_weighted'
  | 'weighted_avg'
  | 'geometric_mean'
  | 'confidence_weighted_geometric';

export const FUSION_STRATEGY_OPTIONS: OptionDescriptor<FusionStrategyKey>[] = [
  {
    value: 'confidence_weighted',
    label: 'Confidence-weighted (default)',
    description:
      "Adaptive per-window weights from each model's certainty + soft agreement scaling.",
  },
  {
    value: 'weighted_avg',
    label: 'Weighted average (legacy)',
    description: 'Fixed 0.65 / 0.35 audio/text + binary agree/disagree boost.',
  },
  {
    value: 'geometric_mean',
    label: 'Geometric mean',
    description:
      'Multiplicative - both modalities must support a class for it to win.',
  },
  {
    value: 'confidence_weighted_geometric',
    label: 'Confidence-weighted geometric',
    description: 'Geometric mean with adaptive weights and soft agreement modulation.',
  },
];

export const DEFAULT_FUSION_STRATEGY: FusionStrategyKey = 'confidence_weighted';

export function labelForTerModelId(modelIdOrPath: string | undefined): string {
  if (!modelIdOrPath) return '-';
  // Local checkpoints come back as absolute paths; match by basename
  const lower = modelIdOrPath.toLowerCase();
  if (lower.includes('modernbert-large-emotion-balanced')) {
    return TER_MODEL_OPTIONS[0].label;
  }
  if (lower.includes('modernbert-base-emotion-balanced')) {
    return TER_MODEL_OPTIONS[1].label;
  }
  if (lower.includes('j-hartmann')) {
    return TER_MODEL_OPTIONS[2].label;
  }
  return modelIdOrPath.length > 40 ? '…' + modelIdOrPath.slice(-37) : modelIdOrPath;
}

export function labelForFusionStrategy(value: string | undefined): string {
  if (!value) return '-';
  const found = FUSION_STRATEGY_OPTIONS.find(o => o.value === value);
  return found?.label ?? value;
}
