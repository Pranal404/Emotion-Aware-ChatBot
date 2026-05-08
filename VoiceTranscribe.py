"""
Helper process for local Faster-Whisper transcription.

This file intentionally does not import OpenCV. Keeping PyAV/Faster-Whisper in
this helper avoids macOS duplicate AVFoundation warnings in the webcam process.
"""

import argparse
import json
import warnings


warnings.filterwarnings(
    "ignore",
    message="dropout option adds dropout after all but last recurrent layer.*",
)
warnings.filterwarnings(
    "ignore",
    message="`torch.nn.utils.weight_norm` is deprecated.*",
)


def Main():
    """
    Transcribe one audio file and print a JSON result.
    """

    Parser = argparse.ArgumentParser(description="Transcribe one audio file with Faster-Whisper.")
    Parser.add_argument("audio_path")
    Parser.add_argument("--model", default="base.en")
    Parser.add_argument("--device", default="cpu")
    Parser.add_argument("--compute-type", default="int8")
    Args = Parser.parse_args()

    from faster_whisper import WhisperModel

    Model = WhisperModel(
        Args.model,
        device=Args.device,
        compute_type=Args.compute_type,
    )
    Segments, Info = Model.transcribe(
        Args.audio_path,
        beam_size=5,
        vad_filter=True,
    )
    Text = " ".join(Segment.text for Segment in Segments).strip()

    print(json.dumps({"text": Text}))


if __name__ == "__main__":
    Main()
