import { useCallback, useRef, useState } from 'react';
import { useAnalysisStore } from '../stores/analysisStore';

export default function AudioUploader() {
  const uploadFile = useAnalysisStore(s => s.uploadFile);
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragOver, setDragOver] = useState(false);

  const handleFile = useCallback((file: File) => {
    if (!file.type.startsWith('audio/') && !file.name.match(/\.(wav|mp3|flac|ogg|m4a|webm)$/i)) {
      alert('Please select an audio file.');
      return;
    }
    uploadFile(file);
  }, [uploadFile]);

  const onDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setDragOver(false);
    const file = e.dataTransfer.files[0];
    if (file) handleFile(file);
  }, [handleFile]);

  return (
    <div
      className={`
        border-2 border-dashed rounded-2xl p-12 text-center cursor-pointer
        transition-all duration-200
        ${dragOver
          ? 'border-purple-400 bg-purple-400/10 scale-[1.01]'
          : 'border-zinc-700 hover:border-zinc-500 hover:bg-zinc-800/50'}
      `}
      onDragOver={e => { e.preventDefault(); setDragOver(true); }}
      onDragEnter={() => setDragOver(true)}
      onDragLeave={() => setDragOver(false)}
      onDrop={onDrop}
      onClick={() => inputRef.current?.click()}
    >
      <input
        ref={inputRef}
        type="file"
        accept="audio/*"
        className="hidden"
        onChange={e => {
          const file = e.target.files?.[0];
          if (file) handleFile(file);
          e.target.value = '';
        }}
      />
      <div className="text-4xl mb-4 opacity-50">
        <svg xmlns="http://www.w3.org/2000/svg" className="w-12 h-12 mx-auto" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
          <path strokeLinecap="round" strokeLinejoin="round" d="M3 16.5v2.25A2.25 2.25 0 0 0 5.25 21h13.5A2.25 2.25 0 0 0 21 18.75V16.5m-13.5-9L12 3m0 0 4.5 4.5M12 3v13.5" />
        </svg>
      </div>
      <p className="text-lg text-zinc-300 mb-1">
        Drop an audio file here or click to browse
      </p>
      <p className="text-sm text-zinc-500">
        Supports WAV, MP3, FLAC, OGG, M4A (max 50 MB)
      </p>
    </div>
  );
}
