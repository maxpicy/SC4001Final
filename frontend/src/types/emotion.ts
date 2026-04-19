export interface EmotionProbabilities {
  angry: number;
  disgusted: number;
  fearful: number;
  happy: number;
  neutral: number;
  other: number;
  sad: number;
  surprised: number;
  unknown: number;
}

export const EMOTION_KEYS: (keyof EmotionProbabilities)[] = [
  'angry', 'disgusted', 'fearful', 'happy',
  'neutral', 'other', 'sad', 'surprised', 'unknown',
];

export interface AnnotatedWord {
  word: string;
  start_time: number;
  end_time: number;
  emotion: string;
  confidence: number;
  emotion_probabilities: EmotionProbabilities;
  speaker?: string;
  audio_emotion: string;
  audio_confidence: number;
  text_emotion: string;
  text_confidence: number;
  modality_agreement: 'agree' | 'disagree' | 'audio_only';
  // Only set when modality_agreement is 'agree' or 'disagree'
  audio_certainty?: number;
  text_certainty?: number;
  agreement_strength?: number;
  fusion_weight_audio?: number;
  fusion_weight_text?: number;
}

export interface TextEmotionSegment {
  text: string;
  start_time: number;
  end_time: number;
  dominant: string;
  confidence: number;
  probabilities: EmotionProbabilities;
}

export interface EmotionWindow {
  start_time: number;
  end_time: number;
  dominant: string;
  confidence: number;
  probabilities: EmotionProbabilities;
}

export interface EmotionPhrase {
  text: string;
  start_time: number;
  end_time: number;
  emotion: string;
  avg_confidence: number;
  speaker?: string;
}

export interface SpeakerSegment {
  speaker: string;
  start_time: number;
  end_time: number;
}

export interface AnalysisMetadata {
  audio_file: string;
  audio_duration_seconds: number;
  asr_model: string;
  ser_model: string;
  config: {
    window_size: number;
    hop_size: number;
    ema_alpha: number;
  };
  processing_time_seconds: number;
  text_emotion_model?: string;
  fusion_weights?: {
    audio_weight: number;
    text_weight: number;
  };
  fusion_strategy?: string;
  diarization_model?: string;
  num_speakers?: number;
}

export interface AnalysisSummary {
  dominant_emotion: string;
  emotion_distribution: EmotionProbabilities;
  transition_count: number;
  unique_emotions: string[];
}

export interface AnalysisResult {
  metadata: AnalysisMetadata;
  transcript: string;
  annotated_words: AnnotatedWord[];
  emotion_timeline: EmotionWindow[];
  phrases: EmotionPhrase[];
  summary: AnalysisSummary;
  text_emotions: TextEmotionSegment[];
  speaker_segments?: SpeakerSegment[];
}

export interface JobStatus {
  job_id: string;
  status: 'pending' | 'processing' | 'completed' | 'failed';
  result: AnalysisResult | null;
  error: string | null;
}
