"""Label mappings for text emotion fine-tuning. Used by prepare_data.py and train.py. Replicates j-hartmann's scheme."""
from __future__ import annotations

# Must match ENCODER_TO_SERVICE_LABEL in backend/app/services/text_emotion_service.py
EKMAN_LABELS = [
    "anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise",
]

LABEL_TO_ID = {label: i for i, label in enumerate(EKMAN_LABELS)}
ID_TO_LABEL = {i: label for i, label in enumerate(EKMAN_LABELS)}


# GoEmotions 28 fine-grained -> 7. `desire`, `disapproval` dropped (no clean Ekman mapping).
GO_EMOTIONS_TO_EKMAN: dict[str, str] = {
    "anger": "anger",
    "annoyance": "anger",
    "disgust": "disgust",
    "fear": "fear",
    "nervousness": "fear",
    "joy": "joy",
    "amusement": "joy",
    "excitement": "joy",
    "gratitude": "joy",
    "love": "joy",
    "optimism": "joy",
    "pride": "joy",
    "admiration": "joy",
    "approval": "joy",
    "relief": "joy",
    "caring": "joy",
    "neutral": "neutral",
    "sadness": "sadness",
    "disappointment": "sadness",
    "grief": "sadness",
    "remorse": "sadness",
    "embarrassment": "sadness",
    "surprise": "surprise",
    "realization": "surprise",
    "curiosity": "surprise",
    "confusion": "surprise",
}

# MELD uses the Ekman+neutral names already
MELD_RENAME: dict[str, str] = {
    "anger": "anger",
    "disgust": "disgust",
    "fear": "fear",
    "joy": "joy",
    "neutral": "neutral",
    "sadness": "sadness",
    "surprise": "surprise",
}

# Crowdflower -> Ekman+neutral. `worry` routed into fear per j-hartmann's choice. `empty` dropped.
CROWDFLOWER_TO_EKMAN: dict[str, str] = {
    "anger":     "anger",
    "hate":      "anger",
    "boredom":   "sadness",
    "sadness":   "sadness",
    "happiness": "joy",
    "fun":       "joy",
    "love":      "joy",
    "enthusiasm": "joy",
    "relief":    "joy",
    "surprise":  "surprise",
    "worry":     "fear",
    "neutral":   "neutral",
}

# Saravia has no neutral and no disgust in source labels
SARAVIA_TO_EKMAN: dict[str, str] = {
    "anger":   "anger",
    "fear":    "fear",
    "joy":     "joy",
    "love":    "joy",
    "sadness": "sadness",
    "surprise": "surprise",
}

# ISEAR -> Ekman+neutral. shame and guilt dropped (no clean Ekman mapping).
ISEAR_TO_EKMAN: dict[str, str] = {
    "joy":     "joy",
    "fear":    "fear",
    "anger":   "anger",
    "sadness": "sadness",
    "disgust": "disgust",
}

# TweetEval is the parquet-accessible substitute for SemEval-2018 Task 1 EI-reg English
# (original is HF script-based and broken in datasets >=4.x). optimism -> joy.
TWEET_EVAL_TO_EKMAN: dict[str, str] = {
    "anger":    "anger",
    "joy":      "joy",
    "optimism": "joy",
    "sadness":  "sadness",
}
