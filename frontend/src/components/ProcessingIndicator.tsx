import { useAnalysisStore } from '../stores/analysisStore';

const STATUS_TEXT: Record<string, string> = {
  uploading: 'Uploading audio...',
  pending: 'Queued for analysis...',
  processing: 'Analyzing speech & emotions...',
};

export default function ProcessingIndicator() {
  const status = useAnalysisStore(s => s.status);
  const text = STATUS_TEXT[status] || 'Processing...';

  return (
    <div className="flex flex-col items-center justify-center py-20 gap-6">
      <div className="relative w-16 h-16">
        <div className="absolute inset-0 rounded-full border-2 border-purple-500/30 animate-ping" />
        <div className="absolute inset-2 rounded-full border-2 border-purple-400/50 animate-pulse" />
        <div className="absolute inset-4 rounded-full bg-purple-500/20 animate-pulse" />
      </div>
      <p className="text-lg text-zinc-300">{text}</p>
      <p className="text-sm text-zinc-500">
        {status === 'processing'
          ? 'Running ASR transcription and emotion detection on GPU...'
          : 'This may take a moment on first run while models load.'}
      </p>
    </div>
  );
}
