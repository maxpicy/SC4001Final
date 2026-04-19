import type { AnnotatedWord, EmotionPhrase, AnalysisSummary } from '../types/emotion';

export type RGB = [number, number, number];

export const EMOTION_COLORS: Record<string, RGB> = {
  angry:     [226, 75, 74],
  disgusted: [99, 153, 34],
  fearful:   [127, 119, 221],
  happy:     [239, 159, 39],
  neutral:   [136, 135, 128],
  other:     [93, 202, 165],
  sad:       [55, 138, 221],
  surprised: [212, 83, 126],
  unknown:   [180, 178, 169],
};

export const EMOTION_HEX: Record<string, string> = {
  angry:     '#E24B4A',
  disgusted: '#639922',
  fearful:   '#7F77DD',
  happy:     '#EF9F27',
  neutral:   '#888780',
  other:     '#5DCAA5',
  sad:       '#378ADD',
  surprised: '#D4537E',
  unknown:   '#B4B2A9',
};

function blendColor(probs: Record<string, number>): RGB {
  let r = 0, g = 0, b = 0;
  for (const [emotion, weight] of Object.entries(probs)) {
    const c = EMOTION_COLORS[emotion];
    if (!c) continue;
    r += c[0] * weight;
    g += c[1] * weight;
    b += c[2] * weight;
  }
  return [Math.round(r), Math.round(g), Math.round(b)];
}

/** Desaturate toward neutral gray when confidence is low. */
function applyConfidence(color: RGB, confidence: number): RGB {
  const gray: RGB = [210, 210, 207];
  const factor = Math.pow(Math.max(confidence, 0.05), 0.5);
  return color.map((c, i) =>
    Math.round(gray[i] + (c - gray[i]) * factor)
  ) as RGB;
}

export function mixColors(a: RGB, b: RGB, t: number): RGB {
  return a.map((c, i) => Math.round(c + (b[i] - c) * t)) as RGB;
}

export function rgbString(c: RGB): string {
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}

function makePhraseProbVector(phrase: EmotionPhrase): Record<string, number> {
  const probs: Record<string, number> = {};
  const remaining = (1 - phrase.avg_confidence) / 8;
  for (const key of Object.keys(EMOTION_COLORS)) {
    probs[key] = key === phrase.emotion ? phrase.avg_confidence : remaining;
  }
  return probs;
}

export function findPhraseForWord(
  word: AnnotatedWord,
  phrases: EmotionPhrase[],
): EmotionPhrase | null {
  for (const phrase of phrases) {
    if (word.start_time >= phrase.start_time - 0.01 &&
        word.end_time <= phrase.end_time + 0.01) {
      return phrase;
    }
  }
  return null;
}

const WORD_WEIGHT = 0.65;
const PHRASE_WEIGHT = 0.25;
const OVERALL_WEIGHT = 0.10;

export function computeWordColor(
  word: AnnotatedWord,
  phrase: EmotionPhrase | null,
  summary: AnalysisSummary,
): RGB {
  const finalProbs: Record<string, number> = {};
  const wordProbs = word.emotion_probabilities as unknown as Record<string, number>;
  const overallProbs = summary.emotion_distribution as unknown as Record<string, number>;

  if (phrase) {
    const phraseProbs = makePhraseProbVector(phrase);
    for (const key of Object.keys(EMOTION_COLORS)) {
      finalProbs[key] = (wordProbs[key] ?? 0) * WORD_WEIGHT
        + (phraseProbs[key] ?? 0) * PHRASE_WEIGHT
        + (overallProbs[key] ?? 0) * OVERALL_WEIGHT;
    }
  } else {
    for (const key of Object.keys(EMOTION_COLORS)) {
      finalProbs[key] = (wordProbs[key] ?? 0) * (WORD_WEIGHT + PHRASE_WEIGHT)
        + (overallProbs[key] ?? 0) * OVERALL_WEIGHT;
    }
  }

  const blended = blendColor(finalProbs);
  return applyConfidence(blended, word.confidence);
}

export function fillNullColors(colors: (RGB | null)[]): RGB[] {
  const filled = [...colors] as (RGB | null)[];
  for (let i = 0; i < filled.length; i++) {
    if (!filled[i] && i > 0 && filled[i - 1]) filled[i] = filled[i - 1];
  }
  for (let i = filled.length - 2; i >= 0; i--) {
    if (!filled[i] && filled[i + 1]) filled[i] = filled[i + 1];
  }
  return filled.map(c => c ?? EMOTION_COLORS.neutral) as RGB[];
}

export function smoothColors(colors: RGB[]): RGB[] {
  if (colors.length <= 2) return colors;
  const result: RGB[] = [colors[0]];
  for (let i = 1; i < colors.length - 1; i++) {
    result.push(mixColors(
      mixColors(colors[i - 1], colors[i], 0.67),
      colors[i + 1],
      0.17,
    ));
  }
  result.push(colors[colors.length - 1]);
  return result;
}

export function splitBySpeechPauses(
  words: AnnotatedWord[],
  phrases: EmotionPhrase[],
): AnnotatedWord[][] {
  if (words.length === 0) return [];

  const phraseBoundaries = new Set<number>();
  let wi = 0;
  for (const phrase of phrases) {
    while (wi < words.length && words[wi].start_time < phrase.end_time - 0.01) wi++;
    if (wi > 0 && wi < words.length) phraseBoundaries.add(wi);
  }

  const groups: AnnotatedWord[][] = [];
  let current: AnnotatedWord[] = [words[0]];

  for (let i = 1; i < words.length; i++) {
    const gap = words[i].start_time - words[i - 1].end_time;
    const isPhraseBoundary = phraseBoundaries.has(i);

    const isPause = gap > 0.25;
    const isNaturalBreak = isPhraseBoundary && current.length >= 4;
    const tooLong = current.length >= 16;

    if (isPause || isNaturalBreak || tooLong) {
      groups.push(current);
      current = [];
    }

    current.push(words[i]);
  }

  if (current.length > 0) {
    groups.push(current);
  }

  const merged: AnnotatedWord[][] = [];
  for (const group of groups) {
    if (merged.length > 0 && group.length < 3) {
      merged[merged.length - 1] = merged[merged.length - 1].concat(group);
    } else {
      merged.push(group);
    }
  }

  return merged;
}
