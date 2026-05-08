"""
Standalone voice-mode diagnostic for the journaling assistant.

Run this file when voice mode needs to be tested without starting the webcam
or the full journal flow.
"""

import argparse

import sounddevice as sd

from VoiceEngine import VoiceEngine


def PrintAudioDevices():
    """
    Print the audio devices visible to sounddevice.
    """

    print("\nAudio devices")

    try:
        Devices = sd.query_devices()
        print(f"Default devices: {sd.default.device}")
        print(Devices if len(Devices) else "No audio devices found.")
    except Exception as Error:
        print(f"Could not list audio devices: {Error}")


def Main():
    """
    Run a short voice input/output test.
    """

    Parser = argparse.ArgumentParser(description="Test local voice input and output.")
    Parser.add_argument(
        "--record-seconds",
        type=float,
        default=4.0,
        help="How long to record for the speech-to-text test.",
    )
    Parser.add_argument(
        "--skip-record",
        action="store_true",
        help="Skip microphone recording and transcription.",
    )
    Parser.add_argument(
        "--skip-speak",
        action="store_true",
        help="Skip text-to-speech playback.",
    )
    Parser.add_argument(
        "--text",
        default="Voice mode is ready.",
        help="Text to speak during the text-to-speech test.",
    )
    Args = Parser.parse_args()

    PrintAudioDevices()

    Voice = VoiceEngine(
        InputEnabled=not Args.skip_record,
        OutputEnabled=not Args.skip_speak,
    )
    Voice.RecordSeconds = Args.record_seconds

    print("\nModel checks")
    if not Args.skip_record:
        print(f"Speech-to-text model: {Voice.LoadSttModel()}")
    else:
        print("Speech-to-text model: skipped")

    if not Args.skip_speak:
        print(f"Text-to-speech model: {Voice.LoadTtsModel()}")
    else:
        print("Text-to-speech model: skipped")

    if not Args.skip_record:
        print("\nSpeech-to-text test")
        Transcript = Voice.Listen()
        if Transcript:
            print(f"Transcription result: {Transcript}")
        else:
            print("No transcription result.")

    if not Args.skip_speak:
        print("\nText-to-speech test")
        Voice.Speak(Args.text)
        print("Speech playback test finished.")


if __name__ == "__main__":
    Main()
