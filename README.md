# Emotion-Aware Structured Journaling Assistant

This project is a webcam-based emotion-aware journaling assistant. It now runs as an open-ended journal companion: the user writes or speaks freely about their day, the app captures facial emotion as a soft context signal, computes stress/happiness/productivity scores, and exports a first-person journal summary with a bullet-point To-Do Brief.

## Runtime Pipeline

1. `JournalBotGUI.py` starts the desktop GUI, or `JournalAssistBot.py` starts the terminal app.
2. `JournalSession.py` coordinates one journal session for GUI callers.
3. `ConversationFlow.py` stores open-ended journaling prompts, low-interruption coach rules, and emotion-pattern helpers.
4. `EmotionTracker.py` opens the webcam and detects the user's face with YOLO.
5. `Inference.py` loads the trained emotion checkpoint and predicts facial emotion from the cropped face.
6. `VoiceEngine.py` optionally records user speech and transcribes it with local Whisper.
7. `ScoreEngine.py` combines text hints and facial emotion into journal scores.
8. `LLMClient.py` sends structured context to OpenRouter for quiet coach prompts and final summaries.
9. `JournalExporter.py` saves the final session into `Results/sessions`.

## Repository Contents

```text
config.py
config.yml
Inference.py
EmotionTracker.py
JournalAssistBot.py
JournalBotGUI.py
ConversationFlow.py
gui/
  theme.py
  session_page.py
  history_page.py
  summary_format.py
JournalFlow.py
JournalHistory.py
JournalSession.py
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

Run the desktop GUI from the repository root:

```bash
python JournalBotGUI.py
```

The GUI has two pages:

- Session page: reflection mode selection, webcam preview, scrollable journal chat, typed answers, voice answers, and final results.
- Calendar page: previous saved sessions grouped by date from `Results/sessions/*.json`.

The session page asks what kind of day the user is reflecting on:

- Study
- Work
- General

The assistant uses that context to keep the journal relevant without labeling the user's identity.

You can still run the original terminal version:

```bash
python JournalAssistBot.py
```

The terminal app will ask:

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

## Voice Mode Test

Before running the full webcam journal in voice mode, test the local voice stack by itself:

```bash
python VoiceSelfTest.py --record-seconds 4
```

This checks:

- visible microphone and speaker devices
- local Faster-Whisper speech-to-text
- local Kokoro text-to-speech
- short microphone recording and transcription
- short spoken playback

The main app runs local Whisper transcription through `VoiceTranscribe.py` in a
separate helper process. This keeps the webcam/OpenCV runtime separate from the
audio/PyAV runtime and avoids common macOS duplicate AVFoundation warnings.

Useful variants:

```bash
python VoiceSelfTest.py --skip-speak
python VoiceSelfTest.py --skip-record
python VoiceSelfTest.py --record-seconds 8
```

If the test says no audio devices are available:

- macOS: enable Microphone access for Terminal, iTerm, VS Code, or the app you are running from.
- Windows: check Settings > Privacy & security > Microphone.
- Linux: check that PortAudio/PulseAudio/PipeWire can see the microphone and speakers.

## Model Weights

Runtime model files are expected here:

```text
Modelweights/Yolo/yolov8n-face.pt
Modelweights/efficientnet_b0/best.pt
```

The app reads these paths from `config.yml`.

## Outputs

Journal output files are saved to:

```text
Results/sessions/
```

Generated `.json` and audio files are ignored by Git. Normal app sessions do not generate `.docx` files.

## Notes For Teammates

- Run commands from the repository root so relative paths in `config.yml` resolve correctly.
- Keep `.env` private.
- Do not commit training datasets, generated journals, cache files, or old checkpoints.
- If OpenRouter free model routing fails, update `openrouter.textmodel` in `config.yml`.
- Live assistant prompts use `openrouter.chatmodel`; final journal generation uses `openrouter.summarymodel`.
