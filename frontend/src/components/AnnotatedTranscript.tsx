import React, { useMemo, useState, useRef, useCallback } from 'react';
import type { AnalysisResult, AnnotatedWord } from '../types/emotion';
import {
  computeWordColor,
  fillNullColors,
  smoothColors,
  findPhraseForWord,
  splitBySpeechPauses,
  rgbString,
  EMOTION_HEX,
  type RGB,
} from '../utils/emotionColors';

const SPEAKER_COLORS = [
  '#a78bfa', '#34d399', '#f472b6', '#fbbf24',
  '#60a5fa', '#fb923c', '#2dd4bf', '#e879f9',
];

function speakerColor(speaker: string): string {
  let hash = 0;
  for (let i = 0; i < speaker.length; i++) {
    hash = (hash * 31 + speaker.charCodeAt(i)) | 0;
  }
  return SPEAKER_COLORS[Math.abs(hash) % SPEAKER_COLORS.length];
}

function speakerDisplayName(speaker: string): string {
  // pyannote uses names like SPEAKER_00
  const match = speaker.match(/(\d+)$/);
  if (match) return `Speaker ${parseInt(match[1], 10) + 1}`;
  return speaker;
}

interface Props {
  result: AnalysisResult;
}

function isZeroDuration(word: AnnotatedWord): boolean {
  return word.start_time === word.end_time && word.confidence === 0;
}

function hasSpeakers(words: AnnotatedWord[]): boolean {
  return words.some(w => w.speaker && w.speaker.length > 0);
}

export default function AnnotatedTranscript({ result }: Props) {
  const { annotated_words, phrases, summary } = result;

  const { groups, groupColors } = useMemo(() => {
    const rawColors: (RGB | null)[] = annotated_words.map(word => {
      if (isZeroDuration(word)) return null;
      const phrase = findPhraseForWord(word, phrases);
      return computeWordColor(word, phrase, summary);
    });
    const filled = fillNullColors(rawColors);
    const smoothed = smoothColors(filled);

    const groups = splitBySpeechPauses(annotated_words, phrases);

    let idx = 0;
    const groupColors: RGB[][] = [];
    for (const group of groups) {
      groupColors.push(smoothed.slice(idx, idx + group.length));
      idx += group.length;
    }

    return { groups, groupColors };
  }, [annotated_words, phrases, summary]);

  const showSpeakers = hasSpeakers(annotated_words);

  const speakerGroups = useMemo(() => {
    if (!showSpeakers) return null;

    const allWords = groups.flat();
    const allColors = groupColors.flat();

    const result: { speaker: string; words: AnnotatedWord[]; colors: RGB[] }[] = [];
    let currentSpeaker = allWords[0]?.speaker || '';
    let currentWords: AnnotatedWord[] = [];
    let currentColors: RGB[] = [];

    for (let i = 0; i < allWords.length; i++) {
      const wordSpeaker = allWords[i].speaker || '';
      if (wordSpeaker !== currentSpeaker && currentWords.length > 0) {
        result.push({ speaker: currentSpeaker, words: currentWords, colors: currentColors });
        currentSpeaker = wordSpeaker;
        currentWords = [];
        currentColors = [];
      }
      currentWords.push(allWords[i]);
      currentColors.push(allColors[i]);
    }
    if (currentWords.length > 0) {
      result.push({ speaker: currentSpeaker, words: currentWords, colors: currentColors });
    }

    return result;
  }, [showSpeakers, groups, groupColors]);

  if (!annotated_words.length) {
    return <p className="text-zinc-500 italic">No words detected.</p>;
  }

  return (
    <div className="space-y-4">
      <h2 className="text-xl font-semibold text-zinc-200 flex items-center gap-2">
        <svg xmlns="http://www.w3.org/2000/svg" className="w-5 h-5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
          <path strokeLinecap="round" strokeLinejoin="round" d="M19.5 14.25v-2.625a3.375 3.375 0 0 0-3.375-3.375h-1.5A1.125 1.125 0 0 1 13.5 7.125v-1.5a3.375 3.375 0 0 0-3.375-3.375H8.25m0 12.75h7.5m-7.5 3H12M10.5 2.25H5.625c-.621 0-1.125.504-1.125 1.125v17.25c0 .621.504 1.125 1.125 1.125h12.75c.621 0 1.125-.504 1.125-1.125V11.25a9 9 0 0 0-9-9Z" />
        </svg>
        Annotated Transcript
      </h2>

      <div className="space-y-1">
        {showSpeakers && speakerGroups ? (
          speakerGroups.map((group, i) => (
            <div key={i}>
              {(i === 0 || group.speaker !== speakerGroups[i - 1].speaker) && group.speaker && (
                <div className="flex items-center gap-2 mt-3 mb-1 first:mt-0">
                  <span
                    className="w-2.5 h-2.5 rounded-full shrink-0"
                    style={{ backgroundColor: speakerColor(group.speaker) }}
                  />
                  <span
                    className="text-xs font-semibold tracking-wide"
                    style={{ color: speakerColor(group.speaker) }}
                  >
                    {speakerDisplayName(group.speaker)}
                  </span>
                </div>
              )}
              <ClauseBlock words={group.words} colors={group.colors} />
            </div>
          ))
        ) : (
          groups.map((groupWords, gi) => (
            <ClauseBlock
              key={gi}
              words={groupWords}
              colors={groupColors[gi]}
            />
          ))
        )}
      </div>

      <div className="flex flex-wrap gap-3 pt-4 border-t border-zinc-800">
        {Object.entries(EMOTION_HEX).map(([emotion, hex]) => (
          <span key={emotion} className="flex items-center gap-1.5 text-xs text-zinc-400">
            <span className="w-3 h-3 rounded-full inline-block" style={{ backgroundColor: hex }} />
            {emotion}
          </span>
        ))}
      </div>
    </div>
  );
}

function ClauseBlock({ words, colors }: { words: AnnotatedWord[]; colors: RGB[] }) {
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);
  const [tooltipPos, setTooltipPos] = useState<{ x: number; y: number; flip: boolean } | null>(null);
  const containerRef = useRef<HTMLDivElement>(null);

  const handleMouseEnter = useCallback((e: React.MouseEvent, idx: number) => {
    setHoveredIdx(idx);
    if (containerRef.current) {
      const rect = (e.target as HTMLElement).getBoundingClientRect();
      const containerRect = containerRef.current.getBoundingClientRect();
      const rawX = rect.left + rect.width / 2 - containerRect.left;
      const x = Math.max(90, Math.min(rawX, containerRect.width - 90));
      const y = rect.top - containerRect.top;
      const flipBelow = rect.top < 200;
      setTooltipPos({
        x,
        y: flipBelow ? y + rect.height : y,
        flip: flipBelow,
      });
    }
  }, []);

  const handleMouseLeave = useCallback(() => {
    setHoveredIdx(null);
    setTooltipPos(null);
  }, []);

  return (
    <div
      ref={containerRef}
      className="relative text-[1.05rem] font-medium leading-[2.2] py-0.5"
    >
      {words.map((word, i) => {
        const color = colors[i];
        const prevColor = i > 0 ? colors[i - 1] : color;
        const nextColor = i < colors.length - 1 ? colors[i + 1] : color;

        const bg = `linear-gradient(to right, ${rgbString(mixInline(prevColor, color, 0.6))} 0%, ${rgbString(color)} 30%, ${rgbString(color)} 70%, ${rgbString(mixInline(color, nextColor, 0.4))} 100%)`;

        return (
          <span
            key={i}
            className="cursor-default"
            style={{
              background: bg,
              padding: '4px 2px',
              borderRadius: 0,
              color: '#1a1a1a',
              boxDecorationBreak: 'clone',
              WebkitBoxDecorationBreak: 'clone' as any,
              ...(hoveredIdx === i
                ? { outline: '2px solid rgba(255,255,255,0.35)', outlineOffset: '-1px' }
                : {}),
            }}
            onMouseEnter={(e) => handleMouseEnter(e, i)}
            onMouseLeave={handleMouseLeave}
          >
            {word.word}
          </span>
        );
      }).reduce<React.ReactNode[]>((acc, span, i) => {
        // Thin space between words so the gradient tiles seamlessly
        if (i > 0) acc.push(<span key={`sp-${i}`} style={{
          background: rgbString(mixInline(colors[i - 1], colors[i], 0.5)),
          padding: '4px 1px',
        }}>{' '}</span>);
        acc.push(span);
        return acc;
      }, [])}

      {hoveredIdx !== null && tooltipPos && (
        <span
          className="absolute z-50 pointer-events-none"
          style={{
            left: `${tooltipPos.x}px`,
            top: `${tooltipPos.y}px`,
            transform: tooltipPos.flip
              ? 'translate(-50%, 8px)'
              : 'translate(-50%, -100%) translateY(-8px)',
          }}
        >
          <WordTooltip word={words[hoveredIdx]} />
        </span>
      )}
    </div>
  );
}

// Local copy to avoid a circular import
function mixInline(a: RGB, b: RGB, t: number): RGB {
  return a.map((c, i) => Math.round(c + (b[i] - c) * t)) as RGB;
}

function WordTooltip({ word }: { word: AnnotatedWord }) {
  const probs = word.emotion_probabilities;
  const sorted = Object.entries(probs)
    .sort(([, a], [, b]) => b - a)
    .filter(([, v]) => v > 0.01)
    .slice(0, 5);

  return (
    <div className="bg-zinc-900/95 backdrop-blur border border-zinc-700 rounded-lg px-3 py-2.5 shadow-2xl min-w-[180px] text-left">
      <div className="text-xs font-bold text-zinc-100 mb-1 flex items-center gap-1.5">
        <span
          className="w-2.5 h-2.5 rounded-full inline-block shrink-0"
          style={{ backgroundColor: EMOTION_HEX[word.emotion] || '#888' }}
        />
        {word.emotion}
        <span className="text-zinc-400 font-normal ml-auto">
          {(word.confidence * 100).toFixed(0)}%
        </span>
      </div>
      {word.speaker && (
        <div className="flex items-center gap-1.5 text-[10px] mb-1.5 pb-1.5 border-b border-zinc-800">
          <span
            className="w-2 h-2 rounded-full inline-block shrink-0"
            style={{ backgroundColor: speakerColor(word.speaker) }}
          />
          <span style={{ color: speakerColor(word.speaker) }}>
            {speakerDisplayName(word.speaker)}
          </span>
        </div>
      )}
      {word.modality_agreement && word.modality_agreement !== 'audio_only' && (
        <div className="flex items-center gap-1.5 text-[10px] mb-2 pb-1.5 border-b border-zinc-800">
          <span
            className="w-2 h-2 rounded-full inline-block shrink-0"
            style={{ backgroundColor: word.modality_agreement === 'agree' ? '#4ade80' : '#fb923c' }}
          />
          {word.modality_agreement === 'agree' ? (
            <span className="text-green-400">Audio + Text agree</span>
          ) : (
            <span className="text-orange-400">
              Audio: {word.audio_emotion} / Text: {word.text_emotion}
            </span>
          )}
        </div>
      )}
      {word.modality_agreement === 'audio_only' && (
        <div className="flex items-center gap-1.5 text-[10px] mb-2 pb-1.5 border-b border-zinc-800">
          <span className="w-2 h-2 rounded-full inline-block shrink-0 bg-zinc-600" />
          <span className="text-zinc-500">Audio only</span>
        </div>
      )}
      <div className="space-y-1">
        {sorted.map(([emotion, prob]) => (
          <div key={emotion} className="flex items-center gap-2 text-[11px]">
            <span className="text-zinc-400 w-16 text-right">{emotion}</span>
            <div className="flex-1 h-1.5 bg-zinc-800 rounded-full overflow-hidden">
              <div
                className="h-full rounded-full"
                style={{
                  width: `${Math.max(prob * 100, 2)}%`,
                  backgroundColor: EMOTION_HEX[emotion] || '#888',
                }}
              />
            </div>
            <span className="text-zinc-500 w-8 text-right font-mono">
              {(prob * 100).toFixed(0)}%
            </span>
          </div>
        ))}
      </div>

      <FusionBreakdown word={word} />

      <div className="text-[10px] text-zinc-600 mt-1.5 pt-1.5 border-t border-zinc-800">
        {word.start_time.toFixed(1)}s &ndash; {word.end_time.toFixed(1)}s
      </div>
    </div>
  );
}

function FusionBreakdown({ word }: { word: AnnotatedWord }) {
  if (
    word.audio_certainty === undefined &&
    word.text_certainty === undefined &&
    word.fusion_weight_audio === undefined
  ) {
    return null;
  }

  const audioCert = word.audio_certainty ?? 0;
  const textCert = word.text_certainty ?? 0;
  const agreeStrength = word.agreement_strength ?? 0;
  const wAudio = word.fusion_weight_audio ?? 0;
  const wText = word.fusion_weight_text ?? 0;

  return (
    <div className="mt-2 pt-2 border-t border-zinc-800 space-y-1.5">
      <div className="text-[9px] uppercase tracking-wider text-zinc-500 font-semibold">
        Fusion breakdown
      </div>

      <ModalityRow
        label="Audio"
        certainty={audioCert}
        confidence={word.audio_confidence}
        emotion={word.audio_emotion}
      />
      <ModalityRow
        label="Text"
        certainty={textCert}
        confidence={word.text_confidence}
        emotion={word.text_emotion}
      />

      <div className="grid grid-cols-2 gap-2 mt-1.5 text-[10px] text-zinc-400">
        <div className="flex items-center justify-between">
          <span className="text-zinc-500">Agreement</span>
          <span className="font-mono text-zinc-300">{agreeStrength.toFixed(2)}</span>
        </div>
        <div className="flex items-center justify-between">
          <span className="text-zinc-500">Weights</span>
          <span className="font-mono text-zinc-300">
            {wAudio.toFixed(2)} / {wText.toFixed(2)}
          </span>
        </div>
      </div>
    </div>
  );
}

function ModalityRow({
  label,
  certainty,
  confidence,
  emotion,
}: {
  label: string;
  certainty: number;
  confidence: number;
  emotion: string;
}) {
  return (
    <div className="flex items-center gap-2 text-[10px]">
      <span className="text-zinc-500 w-10 text-right">{label}</span>
      <div className="flex-1 h-1 bg-zinc-800 rounded-full overflow-hidden">
        <div
          className="h-full rounded-full bg-zinc-500"
          style={{ width: `${Math.max(certainty * 100, 2)}%` }}
          title={`certainty = 1 - H(p)/log(K) = ${certainty.toFixed(3)}`}
        />
      </div>
      <span className="font-mono text-zinc-400 w-8 text-right">
        {(certainty * 100).toFixed(0)}%
      </span>
      <span className="flex items-center gap-1 w-[78px] truncate">
        <span
          className="w-1.5 h-1.5 rounded-full inline-block shrink-0"
          style={{ backgroundColor: EMOTION_HEX[emotion] || '#888' }}
        />
        <span className="text-zinc-400 truncate">{emotion}</span>
        <span className="font-mono text-zinc-500 ml-auto">
          {(confidence * 100).toFixed(0)}%
        </span>
      </span>
    </div>
  );
}
