# Emotion-Aware Structured Journaling Assistant

This project is a webcam-based emotion-aware journaling assistant. It asks structured reflection questions, captures facial emotion while the user answers, supports text and voice input, computes stress/happiness/productivity scores, and exports a final journal summary.

## Runtime Pipeline

1. `JournalAssistBot.py` starts the application.
2. `EmotionTracker.py` opens the webcam and detects the user's face with YOLO.
3. `Inference.py` loads the trained emotion checkpoint and predicts facial emotion from the cropped face.
4. `VoiceEngine.py` optionally records user speech and transcribes it with local Whisper.
5. `ScoreEngine.py` combines text hints and facial emotion into journal scores.
6. `LLMClient.py` sends structured context to OpenRouter for assistant replies.
7. `JournalExporter.py` saves the final session into `Results/sessions`.

## Repository Contents

```text
config.py
config.yml
Inference.py
EmotionTracker.py
JournalAssistBot.py
JournalExporter.py
LLMClient.py
ScoreEngine.py
VoiceEngine.py
Modelweights/
Results/
```

Training datasets and training-only folders are intentionally not included in this runtime repository.

## Setup

Create the Conda environment:

```bash
conda env create -f environment.yml
conda activate cs731
```

If the environment already exists:

```bash
conda env update -f environment.yml --prune
conda activate cs731
```

Install Linux system packages needed for local voice mode:

```bash
sudo apt install espeak-ng libportaudio2 portaudio19-dev libsndfile1 ffmpeg
```

Create your local environment file:

```bash
cp .env.example .env
```

Then edit `.env` and add your OpenRouter API key:

```text
OPENROUTER_API_KEY=your_key_here
```

Do not commit `.env`.

## Run

Run from the repository root:

```bash
python JournalAssistBot.py
```

The app will ask:

```text
Input mode [text/voice/hybrid] (default text):
Speak assistant replies aloud? [y/N]:
```

Recommended first test:

```text
Input mode: text
Speak assistant replies aloud: N
```

Then test voice:

```text
Input mode: voice
Speak assistant replies aloud: y
```

## Model Weights

Runtime model files are expected here:

```text
Modelweights/Yolo/yolov8n-face.pt
Modelweights/convnextv2/checkpoints/3.pt
```

The app reads these paths from `config.yml`.

## Outputs

Journal output files are saved to:

```text
Results/sessions/
```

Generated `.json`, `.docx`, and audio files are ignored by Git.

## Notes For Teammates

- Run commands from the repository root so relative paths in `config.yml` resolve correctly.
- Keep `.env` private.
- Do not commit training datasets, generated journals, cache files, or old checkpoints.
- If OpenRouter free model routing fails, update `openrouter.textmodel` in `config.yml`.
