# Journal.AI

![Demo screenshot](Journaltheme.png)

Journal.AI is an emotion-aware AI journaling system developed for the COMPSYS 731 Human-Robot Interaction project at the University of Auckland.
Unlike traditional journaling, Journal.AI reduces the friction of writing by allowing users to naturally speak or type their thoughts while the system performs real-time emotional understanding and reflective conversation support.

The system combines:

* 🎙️ Voice and text journaling
* 😊 Real-time facial emotion recognition
* 🧠 LLM-powered conversational reflection
* 📊 Wellbeing scoring and insights
* 📝 Structured journal summaries and To-Do briefs

## Features

- Desktop GUI for live journaling and session history.
- Text, voice, and hybrid input modes.
- Local Faster-Whisper speech-to-text for voice answers.
- Local Kokoro text-to-speech for spoken assistant replies.
- YOLOv8 face detection from the webcam.
- Custom-trained emotion classifier for cropped face images.
- Stress, happiness, productivity, and overall-day scoring.
- Open-ended conversation flow with low-interruption follow-up prompts.
- Final first-person journal summary with a To-Do Brief.
- JSON session export and calendar-style history view.

## How It Works

```text
User types or speaks in the GUI
-> voice answers are transcribed locally with Faster-Whisper
-> webcam frames are scanned with YOLOv8 face detection
-> the cropped face is classified by the custom emotion model
-> ScoreEngine combines text hints and facial emotion signals
-> ConversationFlow decides whether to reflect or ask a gentle follow-up
-> LLMClient generates the assistant reply and final summary
-> JournalExporter saves the session to Results/sessions/
```

## Repository Structure

```text
JournalBotGUI.py          Main App entry point
JournalSession.py         Main GUI session controller
ConversationFlow.py       Open-ended conversation decisions
EmotionTracker.py         Webcam, YOLO face detection, emotion capture
Inference.py              Emotion model loading and prediction
ScoreEngine.py            Stress, happiness, productivity, overall scoring
VoiceEngine.py            Local microphone, Whisper STT, Kokoro TTS
LLMClient.py              OpenRouter chat and summary generation
JournalExporter.py        Session export
JournalHistory.py         Saved-session loading
gui/                      CustomTkinter pages and UI formatting
config.yml                Runtime configuration
environment.yml           Conda environment
requirements.txt          Pip dependency list
```

Training datasets and training-only folders are intentionally not included in this runtime repository.

## Requirements

- Python 3.9
- Conda or Miniconda
- Webcam access
- Microphone and speaker access for voice mode
- OpenRouter API key for LLM replies and summaries
- Model weight files placed in the expected `Modelweights/` folders

## Setup

Clone the repository and enter the project folder:

```bash
git clone <your-repo-url>
cd project-1-emotion-aware-chatbot-team04
```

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

Create a local `.env` file:

```bash
cp .env.example .env
```

Add your OpenRouter API key:

```text
OPENROUTER_API_KEY=your_key_here
```

Do not commit `.env`.

The included `environment.yml` is the preferred setup for the project environment. It includes CUDA-oriented PyTorch packages, so if setup fails on macOS or a CPU-only machine, use the manual fallback below:

```bash
conda create -n cs731 python=3.9
conda activate cs731
python -m pip install torch torchvision torchaudio
python -m pip install -r requirements.txt
```

For GPU-specific PyTorch commands, use the official PyTorch install selector: https://pytorch.org/get-started/locally/

## Platform Notes

### macOS

Install Conda or Miniconda, then create the environment using `environment.yml`. If the CUDA-based environment fails on macOS, use the manual fallback in the setup section.

If webcam or microphone access fails, allow access for Terminal, iTerm, VS Code, or whichever app launches the project:

```text
System Settings -> Privacy & Security -> Camera
System Settings -> Privacy & Security -> Microphone
```

If `python` is not available, use:

```bash
python3 JournalBotGUI.py
```

### Windows

Use Anaconda Prompt or Miniconda Prompt for setup:

```bat
conda env create -f environment.yml
conda activate cs731
python JournalBotGUI.py
```

If microphone or camera access fails, check:

```text
Settings -> Privacy & security -> Camera
Settings -> Privacy & security -> Microphone
```

For best results, run commands from the repository root so paths in `config.yml` resolve correctly.

If the Conda environment fails on a CPU-only Windows machine, use the manual fallback in the setup section.

### Linux

Install the system packages needed for local audio and voice mode:

```bash
sudo apt update
sudo apt install espeak-ng libportaudio2 portaudio19-dev libsndfile1 ffmpeg
```

Then create and activate the Conda environment:

```bash
conda env create -f environment.yml
conda activate cs731
python JournalBotGUI.py
```

If audio devices are not detected, check PulseAudio/PipeWire/PortAudio setup and make sure the current user can access the microphone.

If you are not using an NVIDIA GPU, use the manual fallback in the setup section or choose the correct PyTorch command from the official installer.

## Model Weights

Model weight files are usually too large for normal GitHub commits. We have hosted them separately on Google Drive

Here is the Google Drive link:

```text
Model weights download: https://drive.google.com/drive/folders/1_mGz-nNVru5bhBIinqI_-cj6ovjVDSqE?usp=share_link
```

After downloading, place the files exactly like this:

```text
Modelweights/
  Yolo/
    yolov8n-face.pt
  convnextv2_tiny/
    best.pt
```

These paths match `config.yml`:

```yaml
emotion:
  checkpointpath: Modelweights/convnextv2_tiny/best.pt
  yoloweightspath: Modelweights/Yolo/yolov8n-face.pt
```

The app will not run the webcam emotion pipeline correctly unless both weight files are present.

## Run The App

Start the GUI from the repository root:

```bash
python JournalBotGUI.py
```

On macOS or Linux, use this if needed:

```bash
python3 JournalBotGUI.py
```

(optional)Recommended first test:

```text
Reflection mode: General
Input mode: text
Speak assistant replies aloud: off
```

Then test voice mode:

```text
Input mode: voice
Speak assistant replies aloud: on
```

The GUI includes:

- Session page for live journaling, webcam preview, text input, voice input, and final result.
- Calendar/history page for saved sessions from `Results/sessions/*.json`.

## Voice Mode Test (optional)

Before using voice in the full app, test the local voice stack:

```bash
python VoiceSelfTest.py --record-seconds 4
```

Use `python3` instead of `python` if your system requires it.

This checks:

- microphone and speaker devices
- local Faster-Whisper speech-to-text
- local Kokoro text-to-speech
- short microphone recording and transcription
- spoken playback

Useful variants:

```bash
python VoiceSelfTest.py --skip-speak
python VoiceSelfTest.py --skip-record
python VoiceSelfTest.py --record-seconds 8
```

## Outputs

Saved journal sessions are written to:

```text
Results/sessions/
```

Generated session files are ignored by Git so private journal outputs are not committed accidentally.

## Troubleshooting

- Run all commands from the repository root.
- Make sure `.env` contains a valid `OPENROUTER_API_KEY`.
- Make sure both model weight files are in the exact `Modelweights/` paths shown above.
- If the webcam fails, check OS camera permissions and `emotion.cameraindex` in `config.yml`.
- If voice recording fails, test with `VoiceSelfTest.py` first.
- If OpenRouter model routing fails, update the model setting in `config.yml`.

## Project Contribution

- Aditya (aary998)
- Andrew (ayoa849)
- Pranal (ping440)
