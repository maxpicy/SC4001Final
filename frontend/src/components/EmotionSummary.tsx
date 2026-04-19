import type { AnalysisResult, AnnotatedWord } from '../types/emotion';
import { EMOTION_HEX } from '../utils/emotionColors';
import {
  labelForFusionStrategy,
  labelForTerModelId,
} from '../config/analysisOptions';

interface Props {
  result: AnalysisResult;
}

export default function EmotionSummary({ result }: Props) {
  const { summary, metadata } = result;
  const dist = summary.emotion_distribution;

  const sorted = Object.entries(dist)
    .sort(([, a], [, b]) => b - a)
    .filter(([, v]) => v > 0.005);

  const total = Object.values(dist).reduce((a, b) => a + b, 0) || 1;

  return (
    <div className="space-y-6">
      <div className="flex items-center gap-3">
        <h2 className="text-xl font-semibold text-zinc-200">Emotion Summary</h2>
      </div>

      <div className="flex items-center gap-3">
        <div
          className="w-5 h-5 rounded-full"
          style={{ backgroundColor: EMOTION_HEX[summary.dominant_emotion] || '#888' }}
        />
        <span className="text-lg font-medium text-zinc-200 capitalize">
          {summary.dominant_emotion}
        </span>
        <span className="text-sm text-zinc-500">dominant emotion</span>
      </div>

      <div>
        <div className="flex rounded-lg overflow-hidden h-6">
          {sorted.map(([emotion, value]) => (
            <div
              key={emotion}
              className="relative group"
              style={{
                width: `${(value / total) * 100}%`,
                backgroundColor: EMOTION_HEX[emotion] || '#888',
                minWidth: value > 0.02 ? '2px' : undefined,
              }}
            >
              <div className="absolute bottom-full left-1/2 -translate-x-1/2 mb-1 hidden group-hover:block z-10">
                <div className="bg-zinc-900 border border-zinc-700 rounded px-2 py-0.5 text-xs text-zinc-200 whitespace-nowrap shadow-lg">
                  {emotion} {(value * 100).toFixed(1)}%
                </div>
              </div>
            </div>
          ))}
        </div>
        <div className="flex flex-wrap gap-x-4 gap-y-1 mt-2">
          {sorted.map(([emotion, value]) => (
            <span key={emotion} className="flex items-center gap-1.5 text-xs text-zinc-400">
              <span
                className="w-2.5 h-2.5 rounded-full inline-block shrink-0"
                style={{ backgroundColor: EMOTION_HEX[emotion] }}
              />
              {emotion}
              <span className="text-zinc-600">{(value * 100).toFixed(1)}%</span>
            </span>
          ))}
        </div>
      </div>

      <div className="grid grid-cols-2 gap-3">
        <StatCard label="Transitions" value={String(summary.transition_count)} />
        <StatCard label="Unique Emotions" value={String(summary.unique_emotions.length)} />
        <StatCard label="Duration" value={`${metadata.audio_duration_seconds.toFixed(1)}s`} />
        <StatCard label="Processing" value={`${metadata.processing_time_seconds.toFixed(1)}s`} />
        {metadata.num_speakers != null && (
          <StatCard label="Speakers" value={String(metadata.num_speakers)} />
        )}
        {metadata.text_emotion_model && (
          <AgreementCard words={result.annotated_words} />
        )}
      </div>

      {(metadata.text_emotion_model || metadata.fusion_strategy) && (
        <div className="rounded-lg bg-zinc-800/40 border border-zinc-800 p-3 space-y-1.5">
          <div className="text-[10px] uppercase tracking-wider text-zinc-500 font-semibold">
            Active settings
          </div>
          {metadata.text_emotion_model && (
            <div className="flex items-center justify-between text-xs">
              <span className="text-zinc-500">TER model</span>
              <span className="text-zinc-200 text-right truncate ml-2 max-w-[180px]"
                    title={metadata.text_emotion_model}>
                {labelForTerModelId(metadata.text_emotion_model)}
              </span>
            </div>
          )}
          {metadata.fusion_strategy && (
            <div className="flex items-center justify-between text-xs">
              <span className="text-zinc-500">Fusion strategy</span>
              <span className="text-zinc-200 text-right">
                {labelForFusionStrategy(metadata.fusion_strategy)}
              </span>
            </div>
          )}
        </div>
      )}

      <div className="text-xs text-zinc-600 space-y-0.5 pt-2 border-t border-zinc-800">
        <p>ASR: {metadata.asr_model}</p>
        <p>SER: {metadata.ser_model}</p>
        {metadata.diarization_model && (
          <p>Diarization: {metadata.diarization_model}</p>
        )}
        <p>Window: {metadata.config.window_size}s / Hop: {metadata.config.hop_size}s / EMA: {metadata.config.ema_alpha}</p>
        {metadata.fusion_weights && (
          <p>Fusion priors: {metadata.fusion_weights.audio_weight} audio / {metadata.fusion_weights.text_weight} text</p>
        )}
      </div>
    </div>
  );
}

function StatCard({ label, value }: { label: string; value: string }) {
  return (
    <div className="bg-zinc-800/50 rounded-lg p-3 text-center">
      <div className="text-xl font-bold text-zinc-200">{value}</div>
      <div className="text-xs text-zinc-500">{label}</div>
    </div>
  );
}

function AgreementCard({ words }: { words: AnnotatedWord[] }) {
  const multimodal = words.filter(w => w.modality_agreement !== 'audio_only');
  if (multimodal.length === 0) return null;
  const agreed = multimodal.filter(w => w.modality_agreement === 'agree').length;
  const pct = ((agreed / multimodal.length) * 100).toFixed(0);
  return (
    <div className="bg-zinc-800/50 rounded-lg p-3 text-center">
      <div className="text-xl font-bold text-zinc-200">{pct}%</div>
      <div className="text-xs text-zinc-500">Audio-Text Agreement</div>
    </div>
  );
}
