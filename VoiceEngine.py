"""
Local voice input and local voice output layer.

What this file does:
1. It records audio from the microphone using `sounddevice`.
2. It saves that short recording as a temporary `.wav` file.
3. It transcribes the `.wav` file locally using `faster-whisper`.
4. It converts assistant text into speech locally using `Kokoro`.
5. It plays the generated speech through the computer speakers using `sounddevice`.
6. It deletes temporary recording files after transcription.

Why this file exists:
- Voice is a core part of the journaling assistant.
- `JournalAssistBot.py` should not contain microphone, transcription, or playback details.
- Keeping voice logic in one file makes the main pipeline easier to understand.

Why this version is simplified:
- It only supports local voice.
- It does not use OpenRouter for speech-to-text.
- It does not use OpenRouter for text-to-speech.
- The only speech-to-text engine is `faster-whisper`.
- The only text-to-speech engine is `Kokoro`.

How this file connects to the full app:
1. `JournalAssistBot.py` creates `Voice = VoiceEngine(...)`.
2. When the user should answer by voice, `JournalAssistBot.py` calls `Voice.Listen()`.
3. `Listen()` records the microphone and returns transcribed text.
4. When the assistant should speak, `JournalAssistBot.py` calls `Voice.Speak(Text)`.
5. `Speak(Text)` generates local speech and plays it.

Important Python syntax used here:
- `class VoiceEngine:` defines a reusable object type.
- `def Name(...):` defines a function or method.
- `self.Value` stores data inside the current object.
- `try ... except ...` catches errors so the app can continue.
- `try ... finally ...` guarantees cleanup code runs even if transcription fails.
- `return Value` sends a result back to the caller.
"""

# Import `os` so temporary audio files can be deleted after use.
import os

# Import `json` so subprocess transcription results can be parsed cleanly.
import json

# Import `sys` so subprocess transcription uses the same Python environment.
import sys

# Import `subprocess` so Whisper can run outside the OpenCV webcam process.
import subprocess

# Import `warnings` so known third-party library warnings can be kept out of the demo flow.
import warnings

# Import `tempfile` so Python can create safe temporary `.wav` files.
import tempfile

# Import `numpy` because Kokoro audio and playback audio are handled as numeric arrays.
import numpy as np

# Import `sounddevice` because it records from the microphone and plays through speakers.
import sounddevice as sd

# Import `soundfile` because it writes microphone audio into `.wav` files for Whisper.
import soundfile as sf

# Import the project config helper so voice settings can live in `config.yml`.
from config import Config


# Keep common third-party model warnings from cluttering the terminal during demos.
warnings.filterwarnings(
    "ignore",
    message="dropout option adds dropout after all but last recurrent layer.*",
)
warnings.filterwarnings(
    "ignore",
    message="`torch.nn.utils.weight_norm` is deprecated.*",
)


# Define the voice engine class used by the main journaling app.
class VoiceEngine:
    """
    Local voice engine for one journal session.

    What this class stores:
    - Whether voice input is enabled.
    - Whether voice output is enabled.
    - Microphone recording settings.
    - Faster-Whisper model settings.
    - Kokoro voice settings.
    - Lazy-loaded model objects.

    Why lazy loading is used:
    - Whisper and Kokoro can take time to load.
    - The app should not load them unless voice is actually used.
    """

    # `__init__` is the constructor; Python calls it automatically when `VoiceEngine(...)` is created.
    def __init__(self, InputEnabled=True, OutputEnabled=False):
        """
        Create the local voice engine and read settings.

        Parameters:
        - `InputEnabled`: whether microphone input should be allowed.
        - `OutputEnabled`: whether assistant replies should be spoken aloud.

        Step-by-step:
        1. Read voice settings from `config.yml`.
        2. Store microphone and playback settings.
        3. Store Whisper settings.
        4. Store Kokoro settings.
        5. Set model objects to `None` so they can load later on first use.
        """

        # Create a config reader object.
        ConfigObject = Config()

        # Store whether `Listen()` should actually use the microphone.
        self.InputEnabled = InputEnabled

        # Store whether `Speak(Text)` should actually produce audio.
        self.OutputEnabled = OutputEnabled

        # Store the fixed backend name because this simplified file is local-only.
        self.BackEnd = "local"

        # Read how many seconds to record for each voice answer.
        self.RecordSeconds = float(ConfigObject.Get("voice.recordseconds", 8))

        # Read the microphone recording sample rate.
        self.SampleRate = int(ConfigObject.Get("voice.samplerate", 48000))

        # Read the speaker playback sample rate.
        self.PlaybackRate = int(ConfigObject.Get("voice.playbackrate", 48000))

        # Read the local Faster-Whisper model name.
        self.SttModelName = ConfigObject.Get("voice.local.sttmodel", "base.en")

        # Read whether Faster-Whisper should run on CPU or CUDA.
        self.SttDevice = ConfigObject.Get("voice.local.sttdevice", "cpu")

        # Read the Faster-Whisper compute type.
        self.SttCompute = ConfigObject.Get("voice.local.sttcompute", "int8")

        # Read whether speech-to-text should run in a separate process.
        self.SttSeparateProcess = bool(ConfigObject.Get("voice.local.sttseparateprocess", True))

        # Read the Kokoro language code.
        self.TtsLanguage = ConfigObject.Get("voice.local.kokorolang", "a")

        # Read the Kokoro voice name.
        self.TtsVoice = ConfigObject.Get("voice.local.kokorovoice", "af_heart")

        # Store the native sample rate commonly produced by Kokoro.
        self.TtsNativeRate = 24000

        # Start with no loaded Faster-Whisper model.
        self.SttModel = None

        # Start with no loaded Kokoro pipeline.
        self.TtsPipeline = None

        # Cache device checks so repeated questions do not print the same setup warning.
        self.AudioDeviceCache = {}

    # Define a public method that tells the rest of the app which voice backend is active.
    def BackendName(self):
        """
        Return the active voice backend name.

        Why this exists:
        - `JournalAssistBot.py` stores this value in export metadata.
        - Since this file is local-only, the answer is always `"local"`.
        """

        # Return the fixed backend name.
        return self.BackEnd

    # Define a method that asks the operating system whether a device is available.
    def HasAudioDevice(self, Kind, Quiet=False):
        """
        Return whether a default input or output audio device is available.

        Parameters:
        - `Kind`: either `"input"` or `"output"`.
        - `Quiet`: whether to avoid printing setup messages.
        """

        # Return a cached result when available.
        if Kind in self.AudioDeviceCache:
            return self.AudioDeviceCache[Kind]

        # Decide which device capability should be checked.
        ChannelKey = "max_input_channels" if Kind == "input" else "max_output_channels"

        # Ask sounddevice for the default device of the requested kind.
        try:
            DeviceInfo = sd.query_devices(kind=Kind)
        except Exception as Error:
            if not Quiet:
                print(f"No default {Kind} device available: {Error}")
            self.AudioDeviceCache[Kind] = False
            return False

        # Some environments return an empty object instead of raising an error.
        if not DeviceInfo:
            if not Quiet:
                print(f"No default {Kind} device available.")
            self.AudioDeviceCache[Kind] = False
            return False

        # A usable device should have at least one channel for the requested direction.
        if int(DeviceInfo.get(ChannelKey, 0)) <= 0:
            if not Quiet:
                print(f"Default {Kind} device has no usable channels.")
            self.AudioDeviceCache[Kind] = False
            return False

        # Return success if the default device looks usable.
        self.AudioDeviceCache[Kind] = True
        return True

    # Define a method that asks the operating system for the microphone's preferred sample rate.
    def GetDefaultInputRate(self):
        """
        Return the default sample rate of the active input device.

        Why this exists:
        - Some Linux microphones reject 16000 Hz directly.
        - The device usually accepts its own default rate, commonly 48000 Hz.
        - Faster-Whisper can transcribe a 48000 Hz `.wav` file, so direct 16000 Hz recording is not required.
        """

        # Use `try ... except` because audio-device queries can fail on some systems.
        try:

            # Ask `sounddevice` for the current default input device information.
            DeviceInfo = sd.query_devices(kind="input")

            # Read the device's preferred sample rate and convert it into an integer.
            DefaultRate = int(DeviceInfo["default_samplerate"])

            # Return the detected default input rate.
            return DefaultRate

        # Catch device-query errors.
        except Exception as Error:

            # Print the problem so audio setup issues are visible.
            print(f"Could not read default microphone sample rate: {Error}")

            # Fall back to the configured sample rate.
            return self.SampleRate

    # Define a method that loads Faster-Whisper only when needed.
    def LoadSttModel(self):
        """
        Load the local speech-to-text model.

        Return value:
        - `True` if the model is available.
        - `False` if the model failed to load.
        """

        # If the model was already loaded earlier, return success immediately.
        if self.SttModel is not None:
            return True

        # Use `try ... except` so a missing package or model problem does not crash the app.
        try:

            # Import Faster-Whisper here so startup stays lighter when voice is not used.
            from faster_whisper import WhisperModel

            # Tell the user why the app may pause for a moment.
            print("Loading local speech-to-text model...")

            # Create the Whisper model object with the configured model name, device, and compute type.
            self.SttModel = WhisperModel(
                self.SttModelName,
                device=self.SttDevice,
                compute_type=self.SttCompute,
            )

            # Return success.
            return True

        # Catch any model loading error.
        except Exception as Error:

            # Print the exact error so setup problems are easier to diagnose.
            print(f"Local speech-to-text unavailable: {Error}")

            # Return failure.
            return False

    # Define a method that loads Kokoro only when needed.
    def LoadTtsModel(self):
        """
        Load the local text-to-speech model.

        Return value:
        - `True` if Kokoro is available.
        - `False` if Kokoro failed to load.
        """

        # If the pipeline was already loaded earlier, return success immediately.
        if self.TtsPipeline is not None:
            return True

        # Use `try ... except` so voice-output setup problems do not crash the full app.
        try:

            # Import Kokoro here so startup stays lighter when voice output is disabled.
            from kokoro import KPipeline

            # Tell the user why the app may pause for a moment.
            print("Loading local text-to-speech model...")

            # Create the Kokoro pipeline using the configured language code.
            self.TtsPipeline = KPipeline(lang_code=self.TtsLanguage)

            # Return success.
            return True

        # Catch any Kokoro loading error.
        except Exception as Error:

            # Print the exact error so package or model issues are visible.
            print(f"Local text-to-speech unavailable: {Error}")

            # Return failure.
            return False

    # Define a method that records microphone audio at one specific sample rate.
    def RecordAtRate(self, SampleRate):
        """
        Record one microphone clip at a specific sample rate.

        Parameters:
        - `SampleRate`: the sample rate to request from the microphone.

        Return value:
        - Path to the temporary `.wav` file.

        Important:
        - This function does not catch errors.
        - `RecordFile(...)` catches errors so it can try another sample rate.
        """

        # Calculate how many audio samples are needed for the requested duration.
        SampleCount = int(self.RecordSeconds * SampleRate)

        # Record mono audio from the default microphone as 32-bit floating point samples.
        Audio = sd.rec(
            SampleCount,
            samplerate=SampleRate,
            channels=1,
            dtype="float32",
        )

        # Wait until the recording is complete.
        sd.wait()

        # Create a temporary file name ending in `.wav`.
        TempFile = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)

        # Store the path before closing the file handle.
        TempPath = TempFile.name

        # Close the temporary file handle so `soundfile` can write to that path.
        TempFile.close()

        # Write the recorded audio to disk as a wave file at the actual recorded sample rate.
        sf.write(TempPath, Audio, SampleRate)

        # Return the path so Whisper can transcribe it.
        return TempPath

    # Define a method that records microphone audio into a temporary file.
    def RecordFile(self):
        """
        Record one microphone clip and save it as a temporary `.wav` file.

        Return value:
        - Path to the temporary `.wav` file if recording worked.
        - Empty string if recording failed.
        """

        # Tell the user when recording starts.
        print(f"Recording for {self.RecordSeconds:.0f} seconds. Speak now...")

        # Stop early with a clear message if no microphone is available.
        if not self.HasAudioDevice("input"):
            return ""

        # Build a list of sample rates to try.
        CandidateRates = [
            self.SampleRate,
            self.GetDefaultInputRate(),
            48000,
            44100,
        ]

        # Start an empty list for cleaned sample rates.
        CleanRates = []

        # Loop through candidate rates and remove duplicates while preserving order.
        for Rate in CandidateRates:

            # Skip empty or invalid rates.
            if not Rate:
                continue

            # Convert the rate into an integer.
            Rate = int(Rate)

            # Add the rate only if it was not already added.
            if Rate not in CleanRates:
                CleanRates.append(Rate)

        # Store the last error so we can print it if all rates fail.
        LastError = None

        # Try each sample rate until one works.
        for Rate in CleanRates:

            # Use `try ... except` so a rejected sample rate does not stop the fallback attempts.
            try:

                # Tell the user which sample rate is being requested.
                print(f"Trying microphone sample rate: {Rate} Hz")

                # Try recording at this sample rate.
                return self.RecordAtRate(Rate)

            # Catch recording or file-writing errors for this one rate.
            except Exception as Error:

                # Store the error for the final failure message.
                LastError = Error

                # Print the failed rate so the user knows what happened.
                print(f"Microphone recording failed at {Rate} Hz: {Error}")

        # If every candidate failed, print the final error.
        print(f"Microphone recording failed: {LastError}")

        # Return empty text so the main app can fall back to typed input.
        return ""

    # Define a method that converts any audio-like object into a simple NumPy array.
    def NormalizeAudio(self, Audio):
        """
        Convert generated audio into a clean `float32` NumPy array.

        Why this exists:
        - Kokoro may return audio as a NumPy array or a PyTorch tensor.
        - `sounddevice.play(...)` works well with NumPy arrays.
        """

        # If the object is a PyTorch tensor, detach it from gradients and move it to CPU memory.
        if hasattr(Audio, "detach"):
            Audio = Audio.detach().cpu().numpy()

        # Convert the audio into a NumPy float32 array.
        AudioArray = np.asarray(Audio, dtype="float32")

        # Remove unnecessary dimensions so playback receives a simple one-dimensional signal when possible.
        AudioArray = np.squeeze(AudioArray)

        # Return the normalized audio array.
        return AudioArray

    # Define a method that changes audio sample rate using simple linear interpolation.
    def ResampleAudio(self, Audio, SourceRate, TargetRate):
        """
        Resample audio from one sample rate to another.

        Why this exists:
        - Kokoro commonly produces 24000 Hz audio.
        - Some Linux audio devices reject 24000 Hz playback.
        - Playing at 48000 Hz is usually more compatible.
        """

        # If source and target rates are already equal, return the audio unchanged.
        if SourceRate == TargetRate:
            return Audio

        # If the audio is empty, return it unchanged.
        if len(Audio) == 0:
            return Audio

        # Calculate the target number of samples.
        TargetLength = int(len(Audio) * TargetRate / SourceRate)

        # Create evenly spaced source positions.
        SourcePositions = np.linspace(0, len(Audio) - 1, num=len(Audio))

        # Create evenly spaced target positions.
        TargetPositions = np.linspace(0, len(Audio) - 1, num=TargetLength)

        # Interpolate the source waveform onto the target positions.
        Resampled = np.interp(TargetPositions, SourcePositions, Audio)

        # Return the resampled audio as float32 for playback.
        return Resampled.astype("float32")

    # Define a method that plays generated audio.
    def PlayAudio(self, Audio, SourceRate):
        """
        Play one generated audio array through the speakers.

        Parameters:
        - `Audio`: waveform samples.
        - `SourceRate`: sample rate of those samples.
        """

        # Use `try ... except` so speaker errors do not crash the journaling session.
        try:

            # Convert tensor/list/audio-like input into a clean NumPy array.
            Audio = self.NormalizeAudio(Audio)

            # Resample to the configured playback rate for better Linux compatibility.
            Audio = self.ResampleAudio(Audio, SourceRate, self.PlaybackRate)

            # Play the audio through the default output device.
            sd.play(Audio, self.PlaybackRate)

            # Wait until playback finishes before returning.
            sd.wait()

        # Catch playback errors such as invalid sample rate or missing output device.
        except Exception as Error:

            # Print the error but allow the rest of the app to continue.
            print(f"Speech playback failed: {Error}")

    # Define a method that transcribes one recorded wave file.
    def TranscribeFile(self, AudioPath):
        """
        Transcribe one `.wav` recording using local Faster-Whisper.

        Parameters:
        - `AudioPath`: path to the temporary wave recording.

        Return value:
        - Transcript text if transcription worked.
        - Empty string if transcription failed.
        """

        # Keep PyAV/Faster-Whisper outside the webcam process when configured.
        if self.SttSeparateProcess:
            return self.TranscribeFileInProcess(AudioPath)

        # Make sure the Whisper model is loaded before transcribing.
        if not self.LoadSttModel():
            return ""

        # Use `try ... except` so transcription failure becomes typed-input fallback.
        try:

            # Ask Faster-Whisper to transcribe the file.
            Segments, Info = self.SttModel.transcribe(
                AudioPath,
                beam_size=5,
                vad_filter=True,
            )

            # Start an empty list to collect text segments.
            Parts = []

            # Loop through each segment produced by Faster-Whisper.
            for Segment in Segments:

                # Add the segment text to the list.
                Parts.append(Segment.text)

            # Join all segment text into one final answer string.
            Text = " ".join(Parts).strip()

            # Return the transcript.
            return Text

        # Catch transcription errors.
        except Exception as Error:

            # Print the exact error for debugging.
            print(f"Local transcription failed: {Error}")

            # Return empty text so the main app can fall back to typing.
            return ""

    # Define a method that transcribes one file in a separate Python process.
    def TranscribeFileInProcess(self, AudioPath):
        """
        Transcribe audio in a helper process so OpenCV and PyAV do not share one runtime.
        """

        # Build the path to the helper script.
        ScriptPath = os.path.join(os.path.dirname(os.path.abspath(__file__)), "VoiceTranscribe.py")

        # Use `try ... except` so helper-process failures remain recoverable.
        try:
            Result = subprocess.run(
                [
                    sys.executable,
                    ScriptPath,
                    AudioPath,
                    "--model",
                    self.SttModelName,
                    "--device",
                    self.SttDevice,
                    "--compute-type",
                    self.SttCompute,
                ],
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )

            # If the helper failed, print a compact diagnostic and fall back to typing.
            if Result.returncode != 0:
                ErrorText = Result.stderr.strip() or Result.stdout.strip()
                print(f"Local transcription failed: {ErrorText}")
                return ""

            # Parse the final JSON line emitted by the helper.
            Lines = [Line for Line in Result.stdout.splitlines() if Line.strip()]
            if not Lines:
                return ""

            Payload = json.loads(Lines[-1])
            return Payload.get("text", "").strip()

        except Exception as Error:
            print(f"Local transcription failed: {Error}")
            return ""

    # Define the public method used by the main app to listen once.
    def Listen(self):
        """
        Record one answer and return transcribed text.

        Return value:
        - User speech converted to text.
        - Empty string if voice input is disabled or failed.
        """

        # If the app is not in voice or hybrid mode, do nothing.
        if not self.InputEnabled:
            return ""

        # Record the microphone into a temporary wave file.
        AudioPath = self.RecordFile()

        # If recording failed, return empty text.
        if not AudioPath:
            return ""

        # Use `try ... finally` so the temporary recording file is deleted after transcription.
        try:

            # Transcribe the recorded file with Faster-Whisper.
            Text = self.TranscribeFile(AudioPath)

            # If text was recognized, show it in the terminal for transparency.
            if Text:
                print(f"You (voice): {Text}")

            # Return the recognized text to `JournalAssistBot.py`.
            return Text

        # Always delete the temporary file, even when Whisper fails.
        finally:

            # Use a nested `try` so cleanup failure does not hide the real app flow.
            try:

                # Delete the temporary recording file.
                os.remove(AudioPath)

            # Ignore cleanup errors because the recording has already been processed or failed.
            except Exception:
                pass

    # Define the public method used by the main app to speak assistant text.
    def Speak(self, Text):
        """
        Speak one assistant message using local Kokoro.

        Parameters:
        - `Text`: assistant message to convert into speech.
        """

        # If spoken output is disabled, do nothing.
        if not self.OutputEnabled:
            return

        # If the text is empty, do nothing.
        if not Text:
            return

        # Stop early with a clear message if no speaker/output device is available.
        if not self.HasAudioDevice("output"):
            return

        # Make sure the Kokoro model is loaded.
        if not self.LoadTtsModel():
            return

        # Use `try ... except` so TTS errors do not crash the app.
        try:

            # Ask Kokoro to generate audio chunks from the text.
            Generator = self.TtsPipeline(Text, voice=self.TtsVoice)

            # Loop through each generated audio chunk.
            for Item in Generator:

                # Kokoro returns multiple values; the final value is the audio waveform.
                Audio = Item[-1]

                # Play this generated waveform through the speakers.
                self.PlayAudio(Audio, self.TtsNativeRate)

        # Catch Kokoro generation errors.
        except Exception as Error:

            # Print the error and continue the journal session.
            print(f"Local speech output failed: {Error}")
