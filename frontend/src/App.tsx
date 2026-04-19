import { useAnalysisStore } from './stores/analysisStore';
import AudioUploader from './components/AudioUploader';
import AudioPlayer from './components/AudioPlayer';
import ProcessingIndicator from './components/ProcessingIndicator';
import AnnotatedTranscript from './components/AnnotatedTranscript';
import EmotionSummary from './components/EmotionSummary';
import AnalysisSettings from './components/AnalysisSettings';

function App() {
  const status = useAnalysisStore(s => s.status);
  const result = useAnalysisStore(s => s.result);
  const error = useAnalysisStore(s => s.error);
  const audioUrl = useAnalysisStore(s => s.audioUrl);
  const reset = useAnalysisStore(s => s.reset);

  const isProcessing = status === 'uploading' || status === 'pending' || status === 'processing';
  const showUploader = status === 'idle' || status === 'failed';
  const showResults = status === 'completed' && result;

  return (
    <div className="min-h-screen bg-[#0f0f13]">
      <header className="border-b border-zinc-800 bg-[#0f0f13]/80 backdrop-blur-sm sticky top-0 z-50">
        <div className="max-w-5xl mx-auto px-6 py-4 flex items-center justify-between">
          <h1 className="text-xl font-bold text-zinc-100 tracking-tight">
            EmotiSpeech
          </h1>
          {showResults && (
            <button
              onClick={reset}
              className="text-sm px-4 py-1.5 rounded-lg bg-zinc-800 text-zinc-300 hover:bg-zinc-700 transition-colors"
            >
              New Analysis
            </button>
          )}
        </div>
      </header>

      <main className="max-w-5xl mx-auto px-6 py-8">
        {showUploader && (
          <div className="max-w-2xl mx-auto">
            {error && (
              <div className="mb-4 p-3 rounded-lg bg-red-500/10 border border-red-500/30 text-red-400 text-sm">
                {error}
              </div>
            )}
            <AnalysisSettings />
            <AudioUploader />
          </div>
        )}

        {audioUrl && (isProcessing || showResults) && (
          <div className="mb-6">
            <AudioPlayer audioUrl={audioUrl} />
          </div>
        )}

        {isProcessing && <ProcessingIndicator />}

        {showResults && (
          <div className="grid grid-cols-1 lg:grid-cols-[1fr_300px] gap-6">
            <div className="bg-zinc-900/50 border border-zinc-800 rounded-2xl p-6 min-w-0">
              <AnnotatedTranscript result={result} />
            </div>

            <div className="bg-zinc-900/50 border border-zinc-800 rounded-2xl p-6 h-fit lg:sticky lg:top-20">
              <EmotionSummary result={result} />
            </div>
          </div>
        )}
      </main>
    </div>
  );
}

export default App;
