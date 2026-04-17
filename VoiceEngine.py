# Import os for environment variables and file cleanup.
import os
# Import json because OpenRouter audio streaming sends JSON chunks.
import json
# Import base64 because audio is exchanged as base64 data in API calls.
import base64
# Import tempfile so we can safely create temporary wav files.
import tempfile
# Import requests for OpenRouter HTTP calls.
import requests
# Import sounddevice for microphone recording and speaker playback.
import sounddevice as sd
# Import soundfile for reading and writing wav files.
import soundfile as sf
from config import Config
import numpy as np


# This is local option build on Koroko and faster-wishper
# This class handles local open-source voice:
# - faster-whisper for speech-to-text
# - Kokoro for text-to-speech
class LocalVoice:
    # Python requires __init__ for construction.
    def __init__(self, inputenabled=True, outputenabled=False):
        config = Config()

        # Store whether microphone input is enabled.
        self.inputenabled = inputenabled

        # Store whether spoken output is enabled.
        self.outputenabled = outputenabled

        # Read recording length from env or use default.
        self.seconds = float(config.Get("voice.recordseconds", 8))

        # Read sample rate from env or use default.
        self.samplerate = int(config.Get("voice.samplerate", 16000))

        # Read Whisper model name from env or use default.
        self.sttmodelname = config.Get("voice.local.sttmodel", "base.en")

        # Read Whisper device from env or use cpu.
        self.sttdevice = config.Get("voice.local.sttdevice", "cpu")

        # Read Whisper compute type from env or use int8.
        self.sttcompute = config.Get("voice.local.sttcompute", "int8")

        # Read Kokoro language code from env or use English.
        self.kokorolang = config.Get("voice.local.kokorolang", "a")

        # Read Kokoro voice name from env or use a stable default.
        self.kokorovoice = config.Get("voice.local.kokorovoice", "af_heart")

        # Delay-load the Whisper model until first use.
        self.sttmodel = None

        # Delay-load the Kokoro pipeline until first use.
        self.ttspipeline = None

        self.outputsamplerate = int(config.Get("voice.outputsamplerate", 48000))


    # Load the faster-whisper model once and reuse it.
    def Loadstt(self):
        # If already loaded, do nothing.
        if self.sttmodel is not None:
            return True

        # Use try so the app does not crash if the model fails to load.
        try:
            # Import WhisperModel only when needed.
            from faster_whisper import WhisperModel

            # Print a one-time message so the user knows why first use is slower.
            print("Loading local speech-to-text model...")

            # Create the Whisper model.
            self.sttmodel = WhisperModel(
                self.sttmodelname,
                device=self.sttdevice,
                compute_type=self.sttcompute,
            )

            # Return success.
            return True

        # If anything fails, print and report failure.
        except Exception as exc:
            print(f"Local STT unavailable: {exc}")
            return False

    # Load the Kokoro TTS pipeline once and reuse it.
    def Loadtts(self):
        # If already loaded, do nothing.
        if self.ttspipeline is not None:
            return True

        # Use try so the app keeps running even if TTS is unavailable.
        try:
            # Import KPipeline only when needed.
            from kokoro import KPipeline

            # Print a one-time load message.
            print("Loading local text-to-speech model...")

            # Create the Kokoro pipeline.
            self.ttspipeline = KPipeline(lang_code=self.kokorolang)

            # Return success.
            return True

        # If anything fails, print and report failure.
        except Exception as exc:
            print(f"Local TTS unavailable: {exc}")
            return False

    # Record a short wav file from the default microphone.
    def Recordfile(self):
        # Use try so recording errors become a clean fallback.
        try:
            # Tell the user recording has started.
            print(f"Recording for {self.seconds:.0f} seconds. Speak now...")

            # Record mono float32 audio from the microphone.
            audio = sd.rec(
                int(self.seconds * self.samplerate),
                samplerate=self.samplerate,
                channels=1,
                dtype="float32",
            )

            # Wait until recording finishes.
            sd.wait()

            # Create a temporary wav file path.
            temp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)

            # Close the file handle so soundfile can write to it.
            temp.close()

            # Save the recording to disk.
            sf.write(temp.name, audio, self.samplerate)

            # Return the saved file path.
            return temp.name

        # If recording fails, print and return an empty path.
        except Exception as exc:
            print(f"Microphone recording failed: {exc}")
            return ""

    # Transcribe a wav file into text using faster-whisper.
    def Transcribefile(self, audiopath):
        # Make sure the STT model is loaded.
        if not self.Loadstt():
            return ""

        # Use try so transcription failure becomes a clean fallback.
        try:
            # Run transcription with simple VAD filtering.
            segments, info = self.sttmodel.transcribe(
                audiopath,
                beam_size=5,
                vad_filter=True,
            )

            # Collect text from all segments.
            textparts = []

            # Loop through the segments in order.
            for segment in segments:
                textparts.append(segment.text)

            # Return a single merged string.
            return " ".join(textparts).strip()

        # If transcription fails, print and return empty text.
        except Exception as exc:
            print(f"Local transcription failed: {exc}")
            return ""

    # Listen from the microphone and return transcript text.
    def Listen(self):
        # If voice input is disabled, return empty text.
        if not self.inputenabled:
            return ""

        # Record microphone input into a temporary wav file.
        audiopath = self.Recordfile()

        # If recording failed, stop here.
        if not audiopath:
            return ""

        # Use try/finally so the temp file is removed afterward.
        try:
            # Transcribe the saved wav file.
            text = self.Transcribefile(audiopath)

            # If transcription succeeded, show it to the user.
            if text:
                print(f"You (voice): {text}")

            # Return the transcript.
            return text

        # Always remove the temp file after use.
        finally:
            try:
                os.remove(audiopath)
            except Exception:
                pass
    
    def Resampleaudio(self, audio, sourcerate, targetrate):
        audio = np.asarray(audio, dtype="float32")

        if sourcerate == targetrate:
            return audio

        oldlength = audio.shape[0]
        newlength = int(round(oldlength * targetrate / sourcerate))

        oldpoints = np.linspace(0, oldlength - 1, oldlength)
        newpoints = np.linspace(0, oldlength - 1, newlength)

        if audio.ndim == 1:
            return np.interp(newpoints, oldpoints, audio).astype("float32")

        channels = []
        for channel in range(audio.shape[1]):
            channels.append(np.interp(newpoints, oldpoints, audio[:, channel]))

        return np.stack(channels, axis=1).astype("float32")

    # Speak assistant text using Kokoro.
    def Speak(self, text):
        # If spoken output is disabled, do nothing.
        if not self.outputenabled:
            return

        # If text is empty, do nothing.
        if not text:
            return

        # Make sure the TTS model is loaded.
        if not self.Loadtts():
            return

        # Use try so speech failure does not crash the app.
        try:
            # Create a Kokoro generator for the given text.
            generator = self.ttspipeline(text, voice=self.kokorovoice)

            # Loop through all returned chunks.
            for item in generator:
                # Kokoro returns a tuple; the last item is the audio array.
                audio = item[-1]

                # If the audio is a tensor, convert it to a NumPy array.
                if hasattr(audio, "detach"):
                    audio = audio.detach().cpu().numpy()

                # Play the audio at Kokoro's sample rate.
                playaudio = self.Resampleaudio(audio, 24000, self.outputsamplerate)
                sd.play(playaudio, self.outputsamplerate)

                # Wait until playback finishes.
                sd.wait()

        # If speaking fails, print and keep going.
        except Exception as exc:
            print(f"Local speech output failed: {exc}")


# This is Alternative Option for a better voice command like Openni-Whisper via Openrouter
# This class handles OpenRouter voice:
# - local microphone recording
# - OpenRouter transcription
# - OpenRouter generated speech
class OpenRouterVoice:
    # Python requires __init__ for construction.
    def __init__(self, inputenabled=True, outputenabled=False):
        # Store whether microphone input is enabled.
        self.inputenabled = inputenabled

        # Store whether spoken output is enabled.
        self.outputenabled = outputenabled

        config = Config()

        # Read the OpenRouter API key.
        self.apikey = config.Secret("OPENROUTERAPIKEY") or config.Secret("OPENROUTER_API_KEY")

        # Read the OpenRouter STT model.
        self.sttmodel = config.Get("voice.openrouter.sttmodel", "openai/gpt-4o-mini-transcribe")

        # Read the OpenRouter TTS model.
        self.ttsmodel = config.Get("voice.openrouter.ttsmodel", "openai/gpt-4o-mini-tts")

        # Read the voice name for speech output.      
        self.ttsvoice = config.Get("voice.openrouter.ttsvoice", "alloy")

        # Read the output audio format.
        self.ttsformat = config.Get("voice.openrouter.ttsformat", "wav")

        # Read microphone recording length.
        self.seconds = float(config.Get("voice.recordseconds", 8))     

        # Read microphone sample rate.
        self.samplerate = int(config.Get("voice.samplerate", 16000))

        self.outputsamplerate = int(config.Get("voice.outputsamplerate", 48000))

        # Store the OpenRouter chat completions endpoint.
        self.baseurl = "https://openrouter.ai/api/v1/chat/completions"

    # Record a short wav file from the microphone.
    def Recordfile(self):
        # Use try so recording errors do not crash the app.
        try:
            # Tell the user recording has started.
            print(f"Recording for {self.seconds:.0f} seconds. Speak now...")

            # Record mono float32 audio from the microphone.
            audio = sd.rec(
                int(self.seconds * self.samplerate),
                samplerate=self.samplerate,
                channels=1,
                dtype="float32",
            )

            # Wait until recording finishes.
            sd.wait()

            # Create a temporary wav file path.
            temp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)

            # Close the handle so soundfile can write to it.
            temp.close()

            # Save the recording.
            sf.write(temp.name, audio, self.samplerate)

            # Return the temp path.
            return temp.name

        # If recording fails, print and return empty path.
        except Exception as exc:
            print(f"Microphone recording failed: {exc}")
            return ""

    # Send a wav file to OpenRouter for transcription.
    def Transcribefile(self, audiopath):
        # If no API key exists, fail gracefully.
        if not self.apikey:
            print("OpenRouter API key not found for voice transcription.")
            return ""

        # Use try so API failure becomes a clean fallback.
        try:
            # Read and base64-encode the wav file.
            with open(audiopath, "rb") as audiofile:
                audiob64 = base64.b64encode(audiofile.read()).decode("utf-8")

            # Build request headers.
            headers = {
                "Authorization": f"Bearer {self.apikey}",
                "Content-Type": "application/json",
            }

            # Build the OpenRouter audio-input payload.
            payload = {
                "model": self.sttmodel,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "Transcribe this audio exactly. Return only the transcript text.",
                            },
                            {
                                "type": "input_audio",
                                "input_audio": {
                                    "data": audiob64,
                                    "format": "wav",
                                },
                            },
                        ],
                    }
                ],
                "temperature": 0.0,
            }

            # Send the request.
            response = requests.post(
                self.baseurl,
                headers=headers,
                json=payload,
                timeout=90,
            )

            # Raise an error for HTTP failures.
            response.raise_for_status()

            # Parse the JSON response.
            data = response.json()

            # Return the text result.
            return data["choices"][0]["message"]["content"].strip()

        # If anything fails, print and return empty text.
        except Exception as exc:
            print(f"OpenRouter transcription failed: {exc}")
            return ""

    # Listen from the microphone and return transcript text.
    def Listen(self):
        # If voice input is disabled, return empty text.
        if not self.inputenabled:
            return ""

        # Record audio to a temp wav file.
        audiopath = self.Recordfile()

        # If recording failed, stop here.
        if not audiopath:
            return ""

        # Use try/finally so the temp file is always removed.
        try:
            # Send the temp file for transcription.
            text = self.Transcribefile(audiopath)

            # If transcription succeeded, show it to the user.
            if text:
                print(f"You (voice): {text}")

            # Return the transcript.
            return text

        # Always remove the temp file.
        finally:
            try:
                os.remove(audiopath)
            except Exception:
                pass

    # Ask OpenRouter to generate speech audio and save it to a file.
    def Generatefile(self, text, outputpath):
        # If no API key exists, fail gracefully.
        if not self.apikey:
            print("OpenRouter API key not found for voice output.")
            return False

        # Use try so TTS failure does not crash the app.
        try:
            # Build request headers.
            headers = {
                "Authorization": f"Bearer {self.apikey}",
                "Content-Type": "application/json",
            }

            # Build the audio output payload.
            payload = {
                "model": self.ttsmodel,
                "messages": [{"role": "user", "content": text}],
                "modalities": ["text", "audio"],
                "audio": {
                    "voice": self.ttsvoice,
                    "format": self.ttsformat,
                },
                "stream": True,
            }

            # Send the streaming request.
            response = requests.post(
                self.baseurl,
                headers=headers,
                json=payload,
                stream=True,
                timeout=120,
            )

            # Raise on HTTP failure.
            response.raise_for_status()

            # Collect base64 audio chunks here.
            audiochunks = []

            # Loop over streamed lines from the server.
            for line in response.iter_lines():
                # Skip empty lines.
                if not line:
                    continue

                # Decode the line into text.
                decoded = line.decode("utf-8")

                # Only process SSE data lines.
                if not decoded.startswith("data: "):
                    continue

                # Remove the SSE prefix.
                chunktext = decoded[len("data: "):]

                # Stop when the stream finishes.
                if chunktext.strip() == "[DONE]":
                    break

                # Parse the JSON chunk.
                chunk = json.loads(chunktext)

                # Read the delta object.
                delta = chunk["choices"][0].get("delta", {})

                # Read any audio data present.
                audio = delta.get("audio", {})

                # If this chunk contains audio, keep it.
                if audio.get("data"):
                    audiochunks.append(audio["data"])

            # If no audio was returned, fail gracefully.
            if not audiochunks:
                return False

            # Join the base64 chunks and decode them.
            audiobytes = base64.b64decode("".join(audiochunks))

            # Write the audio bytes to disk.
            with open(outputpath, "wb") as f:
                f.write(audiobytes)

            # Report success.
            return True

        # If anything fails, print and return failure.
        except Exception as exc:
            print(f"OpenRouter audio generation failed: {exc}")
            return False

    # Speak assistant text using OpenRouter audio generation.
    def Speak(self, text):
        # If spoken output is disabled, do nothing.
        if not self.outputenabled:
            return

        # If text is empty, do nothing.
        if not text:
            return

        # Use a temp wav file for the generated audio.
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp:
            temppath = temp.name

        # Use try/finally so the temp file is cleaned up.
        try:
            # Ask OpenRouter to generate audio into the temp file.
            ok = self.Generatefile(text, temppath)

            # If generation failed, stop quietly.
            if not ok:
                return

            # Read the generated wav file.
            data, samplerate = sf.read(temppath, dtype="float32")

            # Play the audio through the speakers.
            sd.play(data, samplerate)

            # Wait until playback finishes.
            sd.wait()

        # Always remove the temp file.
        finally:
            try:
                os.remove(temppath)
            except Exception:
                pass


# This wrapper chooses which voice backend to use.
class VoiceEngine:
    # Python requires __init__ for construction.
    def __init__(self, inputenabled=True, outputenabled=False):
        
        config = Config()
        # Read the requested backend from env.
        self.backendname = str(config.Get("voice.backend", "local")).lower()

        # If env asks for OpenRouter voice, use that backend.
        if self.backendname == "openrouter":
            self.backend = OpenRouterVoice(
                inputenabled=inputenabled,
                outputenabled=outputenabled,
            )

        # Otherwise default to local open-source voice.
        else:
            self.backendname = "local"
            self.backend = LocalVoice(
                inputenabled=inputenabled,
                outputenabled=outputenabled,
            )

    # Return the backend name so the main app can log it.
    def Backendname(self):
        return self.backendname

    # Delegate Listen to the selected backend.
    def Listen(self):
        return self.backend.Listen()

    # Delegate Speak to the selected backend.
    def Speak(self, text):
        self.backend.Speak(text)
