# EmotiSpeech

Word-level multimodal speech emotion recognition. Combines Whisper ASR, `emotion2vec+` SER, a ModernBERT text-emotion classifier, and a confidence-aware fusion layer into a FastAPI + React web app.

## Getting started

### Prerequisites

- **Python 3.10+** (conda recommended)
- **CUDA-capable GPU** with 4+ GB VRAM
- **Node.js 18+**

### 1. Install backend

```bash
conda create -n SC4001 python=3.10 -y
conda activate SC4001

pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128

cd backend
pip install -e .
```

### 2. Install frontend

```bash
cd frontend
npm install
```

### 3. (Optional) Set up `.env`

Create `backend/.env` for speaker diarization (gated model):

```ini
HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

The pipeline runs without this token; diarization is skipped with a warning.

### 4. Start the backend

```bash
cd backend
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

First startup loads all models (~18 s). Subsequent runs reuse cached weights from `~/.cache/huggingface`.

### 5. Start the frontend (separate terminal)

```bash
cd frontend
npm run dev
```

Open **http://localhost:5173**.

### CLI alternative

```bash
cd backend
python cli.py analyze path/to/audio.wav
```

Run `python cli.py analyze --help` for the full flag list.

## Project structure

```
SC4001/
├── backend/
│   ├── app/
│   │   ├── main.py                     # FastAPI entry point
│   │   ├── api/routes/analyze.py       # Upload + polling + form validation
│   │   ├── core/
│   │   │   ├── config.py               # PipelineConfig
│   │   │   └── events.py               # Model loading at startup
│   │   ├── models/emotion.py           # Data models + emotion colors
│   │   └── services/
│   │       ├── pipeline.py             # Orchestrator
│   │       ├── asr_service.py          # Whisper large-v3-turbo
│   │       ├── ser_service.py          # emotion2vec+ rolling window
│   │       ├── text_emotion_service.py # Encoder TER
│   │       ├── vad_service.py          # FSMN-VAD
│   │       ├── diarization_service.py  # pyannote 3.1 (optional)
│   │       └── fusion_service.py       # 4 fusion strategies
│   ├── cli.py                          # CLI interface
│   ├── training/                       # NSCC training pipeline + eval
│   │   ├── nscc/                       # PBS scripts + training code
│   │   ├── scripts/                    # Local A/B eval
│   │   ├── checkpoints/                # Downloaded models (gitignored)
│   │   └── eval/                       # A/B results
│   ├── tests/                          # Unit + API tests
│   └── pyproject.toml
├── frontend/
│   ├── src/
│   │   ├── App.tsx
│   │   ├── components/
│   │   │   ├── AnalysisSettings.tsx    # TER model + fusion pickers
│   │   │   ├── AudioUploader.tsx
│   │   │   ├── AudioPlayer.tsx
│   │   │   ├── AnnotatedTranscript.tsx # Word tooltip + fusion breakdown
│   │   │   ├── EmotionSummary.tsx      # Sidebar
│   │   │   └── ProcessingIndicator.tsx
│   │   ├── stores/analysisStore.ts     # Zustand state
│   │   ├── config/analysisOptions.ts   # Picker constants
│   │   ├── types/emotion.ts
│   │   └── utils/emotionColors.ts      # Gradient algorithm
│   ├── vite.config.ts
│   └── package.json
└── docs/
    └── plans/                          # Design docs
```
