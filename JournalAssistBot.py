"""
Main application runner for the emotion-aware structured journaling assistant.

Step-by-step role of this file:
1. Ask the user whether they want text, voice, or hybrid input.
2. Ask whether assistant replies should be spoken aloud.
3. Start the webcam emotion tracker in a background thread.
4. Ask six structured journaling questions.
5. Capture facial emotion while the user answers each question.
6. Convert answer + emotion into scores using `ScoreEngine.py`.
7. Ask the LLM for a supportive reply using `LLMClient.py`.
8. Optionally ask one adaptive follow-up question.
9. Generate a final reflective summary.
10. Export the session as JSON and DOCX using `JournalExporter.py`.

Why this file exists:
- This is the orchestrator: it connects camera, voice, scoring, LLM, and export.
- The other files each own one subsystem; this file controls the order of the session.

How the full runtime pipeline works:
- Webcam runs continuously through `EmotionTracker.Start()`.
- When a question starts, `Capturebegin(...)` starts collecting emotion samples.
- The answer is collected by keyboard, microphone, or hybrid mode.
- `Captureend()` summarizes the emotion samples for that answer window.
- `JournalScorer.Addturn(...)` computes valence, arousal, stress, happiness, and productivity signals.
- `LLMClient.Buildturnreply(...)` builds the assistant response.
- `Shouldaskfollowup(...)` decides whether a follow-up is useful.
- At the end, `Buildfinalsummary(...)` and `Saveall(...)` create the final journal artifacts.
"""

# Import os so we can read env and build metadata.
import os
# Import time so we can pause briefly after starting the webcam.
import time
# Import dotenv so .env values are available everywhere.
from dotenv import load_dotenv
# Import the emotion tracker.
from EmotionTracker import EmotionTracker
# Import the voice engine wrapper.
from VoiceEngine import VoiceEngine
# Import the scorer wrapper.
from ScoreEngine import JournalScorer
# Import the OpenRouter text client.
from LLMClient import LLMClient
# Import the exporter for JSON and DOCX.
from JournalExporter import JournalExporter


# Load .env values before creating any objects that depend on them.
load_dotenv()


# Define the six core journal questions used by the structured interview.
# Each dictionary has a stable internal key and user-facing text.
QUESTIONS = [
    {"key": "workstudy", "text": "How was your work or study today?"},
    {"key": "social", "text": "How did your social interactions feel today?"},
    {"key": "stress", "text": "Did anything stress you today?"},
    {"key": "happy", "text": "What made you feel happy today?"},
    {"key": "productivity", "text": "How productive do you think you were today?"},
    {"key": "overall", "text": "How are you feeling overall right now?"},
]


def Printscores(scores):
    """
    Print the current aggregate score snapshot to the terminal.

    Why:
    - During testing, we need to see whether stress, happiness, productivity, and balance change.
    - The printed values help debug scoring behavior after each answer.

    How:
    - Read numeric values from the `scores` dictionary.
    - Format each score as a value out of 10.
    """

    # Print a blank line and section title so score output is easy to see.
    print("\nCurrent scores")
    # Print current stress score.
    print(f"- stress: {scores['stress']:.1f}/10")
    # Print current happiness score.
    print(f"- happiness: {scores['happiness']:.1f}/10")
    # Print current productivity score.
    print(f"- productivity: {scores['productivity']:.1f}/10")
    # Print current emotional balance score.
    print(f"- emotional balance: {scores['emotionalbalance']:.1f}/10")
    # Print current overall day score.
    print(f"- overall day: {scores['overallday']:.1f}/10")
    # Print the most frequent dominant emotion so far.
    print(f"- dominant emotion: {scores['dominantemotion']}")
    # Print how many text/emotion mismatch notes were detected.
    print(f"- mismatch count: {scores['mismatchcount']}\n")


def Inputmode():
    """
    Ask the user which input mode to use.

    Modes:
    - text: always type answers.
    - voice: always try microphone first, then fall back to typed input.
    - hybrid: user can type or press Enter to use voice.

    Why:
    - The same app should support keyboard-only testing and voice-based demos.
    """

    # Ask for input mode, remove surrounding spaces, and normalize to lowercase.
    mode = input("Input mode [text/voice/hybrid] (default text): ").strip().lower()

    # If the user typed an unsupported value or pressed Enter, safely default to text.
    if mode not in {"text", "voice", "hybrid"}:
        return "text"

    # Return the valid selected mode.
    return mode


def Choosevoiceoutput():
    """
    Ask whether assistant responses should be converted to speech.

    Why:
    - Voice output is useful for a conversational demo.
    - Text-only output is safer during debugging if audio devices fail.
    """

    # Ask the user for yes/no, trim spaces, and normalize to lowercase.
    answer = input("Speak assistant replies aloud? [y/N]: ").strip().lower()

    # Return True only for clear yes answers.
    return answer in {"y", "yes"}


def Getuseranswer(inputmode, voice):
    """
    Collect one answer from the user.

    Parameters:
    - inputmode: selected mode from `Inputmode()`.
    - voice: `VoiceEngine` object used for speech recognition.

    Why:
    - The rest of the app should not care whether the answer came from typing or voice.

    How:
    - Text mode uses `input(...)`.
    - Voice mode uses `voice.Listen()` first, then typed fallback.
    - Hybrid mode lets the user type immediately or press Enter for voice.
    """

    # If the session is text-only, ask for typed input and label modality as text.
    if inputmode == "text":
        return input("You: ").strip(), "text"

    # If the session is voice-only, attempt microphone transcription first.
    if inputmode == "voice":
        # Listen through the selected voice backend.
        answer = voice.Listen()
        # If transcription succeeded, return the transcript and mark modality as voice.
        if answer:
            return answer, "voice"
        # If voice failed, fall back to typed input so the session can continue.
        return input("Voice failed. Type instead: ").strip(), "text"

    # Hybrid mode first gives the user a chance to type.
    typed = input("You (type, or press Enter to use voice): ").strip()

    # If the user typed anything, return it as text.
    if typed:
        return typed, "text"

    # If the user pressed Enter, try voice input.
    answer = voice.Listen()
    # If voice transcription succeeds, return it.
    if answer:
        return answer, "voice"

    # If voice transcription fails, use typed fallback.
    return input("Voice failed. Type instead: ").strip(), "text"


def Questiontextadapt(basequestion, emotionsnapshot, scoresnapshot):
    """
    Adapt the wording of a core question before asking it.

    Parameters:
    - basequestion: original question text.
    - emotionsnapshot: latest global emotion state from `EmotionTracker`.
    - scoresnapshot: current aggregate scores from `ScoreEngine`.

    Why:
    - The assistant should feel emotion-aware even before the next answer starts.
    - We keep adaptation gentle so the system does not overclaim emotion certainty.
    """

    # Read the stable smoothed emotion; default to neutral if missing.
    stable = emotionsnapshot.get("stableemotion", "neutral")
    # Read current stress; default to zero before any answers are recorded.
    stress = scoresnapshot.get("stress", 0.0)

    # If the user appears sad/fearful or stress is high, soften the question.
    if stable in {"sad", "fear"} or stress >= 7.0:
        return f"Take your time with this one. {basequestion}"

    # If anger is detected, make the wording calm and low-pressure.
    if stable == "anger":
        return f"Let's go gently and keep it simple. {basequestion}"

    # If happiness is detected, reinforce the positive state.
    if stable == "happy":
        return f"Let's keep building on that. {basequestion}"

    # If no adaptation rule applies, ask the original question.
    return basequestion


def Shouldaskfollowup(turnrecord, scoresnapshot):
    """
    Decide whether to ask one extra follow-up question after a turn.

    Why:
    - Follow-ups make the system adaptive.
    - Too many follow-ups would make the session long, so this function limits them.

    How:
    - Ask follow-up on mismatch, negative/high-arousal emotions, high stress, or low productivity.
    """

    # If text and facial emotion disagree, ask a follow-up.
    if turnrecord["mismatchnote"] != "none":
        return True

    # If the dominant emotion is sad, fear, or anger, ask a gentle follow-up.
    if turnrecord["dominantemotion"] in {"sad", "fear", "anger"}:
        return True

    # If aggregate stress is high, ask a follow-up.
    if scoresnapshot["stress"] >= 7.0:
        return True

    # If productivity is low during the productivity domain, ask a blocker question.
    if turnrecord["questionkey"] == "productivity" and scoresnapshot["productivity"] <= 4.0:
        return True

    # Otherwise do not ask a follow-up.
    return False


def Buildmetadata(inputmode, voiceoutput, voice, scorer, llm):
    """
    Build a small record of runtime settings for export files.

    Why:
    - Later, when reading a saved journal, we need to know which model/backend produced it.
    - This helps debugging and project reporting.
    """

    # Return one dictionary containing the session configuration.
    return {
        # Store text/voice/hybrid input mode.
        "inputmode": inputmode,
        # Store whether assistant replies were spoken aloud.
        "voiceoutput": voiceoutput,
        # Store selected voice backend name.
        "voicebackend": voice.Backendname(),
        # Store selected scoring mode name.
        "scoremode": scorer.Scoremode(),
        # Store selected OpenRouter text model name.
        "textmodel": llm.modelname,
    }


def Main():
    """
    Run the complete journaling session.

    Why:
    - This is the top-level program flow that connects every subsystem.

    Full sequence:
    1. Ask interaction settings.
    2. Create voice, emotion, scorer, LLM, and exporter objects.
    3. Start webcam tracking.
    4. Ask core questions and optional follow-ups.
    5. Build final summary and save outputs.
    6. Stop the webcam cleanly.
    """

    # Ask the user how they want to interact.
    inputmode = Inputmode()

    # Ask whether assistant replies should be spoken.
    voiceoutput = Choosevoiceoutput()

    # Create the selected voice engine.
    voice = VoiceEngine(
        inputenabled=inputmode in {"voice", "hybrid"},
        outputenabled=voiceoutput,
    )

    # Create the emotion tracker.
    tracker = EmotionTracker(display=True)

    # Create the score engine wrapper.
    scorer = JournalScorer()

    # Create the OpenRouter text client.
    llm = LLMClient()

    # Create the exporter for JSON and DOCX output.
    exporter = JournalExporter()

    # Store all session turn records here.
    sessionrecords = []

    # Build export metadata once.
    metadata = Buildmetadata(inputmode, voiceoutput, voice, scorer, llm)

    # Start the webcam tracker in the background.
    tracker.Start()

    # Wait one second so the camera has time to warm up.
    time.sleep(1.0)

    # Print startup instructions.
    print("\nEmotion-Aware Structured Journaling Assistant")
    print("Webcam window should open.")
    print("Answer each question in the terminal or by voice.")
    print("Type 'quit' or say 'quit' at any time to stop.\n")

    # Use try so Ctrl+C stops cleanly.
    try:
        # Loop through the six core questions in order.
        for idx, question in enumerate(QUESTIONS, start=1):
            # If the tracker died or was stopped, stop the session too.
            if not tracker.running:
                break

            # Get the current score snapshot.
            scoresnapshot = scorer.Currentscores()

            # Get the current global emotion snapshot.
            emotionsnapshot = tracker.Snapshot()

            # Adapt the question wording slightly based on current state.
            askedtext = Questiontextadapt(
                question["text"], emotionsnapshot, scoresnapshot
            )

            # Print the question header.
            print(f"Question {idx}/{len(QUESTIONS)}")

            # Print the actual question shown to the user.
            print(askedtext)

            # Speak the question if spoken output is enabled.
            voice.Speak(askedtext)

            # Start per-question emotion capture.
            tracker.Capturebegin(question["key"])

            # Get the user's answer.
            answertext, inputmodality = Getuseranswer(inputmode, voice)

            # Stop capture and summarize the captured emotion.
            emotionsummary = tracker.Captureend()

            # If the user wants to quit, stop the interview loop.
            if answertext.lower() in {"quit", "exit"}:
                break

            # Add the main question turn into the score engine.
            turnrecord = scorer.Addturn(
                questionkey=question["key"],
                questiontext=question["text"],
                askedtext=askedtext,
                answertext=answertext,
                inputmodality=inputmodality,
                emotionsummary=emotionsummary,
            )

            # Get updated running scores after the turn.
            currentscores = scorer.Currentscores()

            # Ask the LLM to generate the assistant reply.
            assistantreply = llm.Buildturnreply(turnrecord, currentscores)

            # Save the reply in the record.
            turnrecord["assistantreply"] = assistantreply

            # Mark this as a core turn, not a follow-up.
            turnrecord["isfollowup"] = False

            # Save the record to session history.
            sessionrecords.append(turnrecord)

            # Print captured emotion details.
            print(
                f"\nCaptured emotion: {turnrecord['dominantemotion']} "
                f"({turnrecord['confidence']:.2f})"
            )
            print(
                f"Signal samples: {turnrecord['samplecount']}, "
                f"duration: {turnrecord['durationsec']:.2f}s, "
                f"no signal: {turnrecord['nosignal']}"
            )
            print(
                f"Valence: {turnrecord['valence']:.2f}, "
                f"Arousal: {turnrecord['arousal']:.2f}, "
                f"Intensity: {turnrecord['emotionintensity']:.2f}"
            )

            # If a mismatch exists, print it.
            if turnrecord["mismatchnote"] != "none":
                print(f"Mismatch: {turnrecord['mismatchnote']}")

            # Print the assistant reply.
            print(f"\nAssistant: {assistantreply}\n")

            # Speak the assistant reply if enabled.
            voice.Speak(assistantreply)

            # Print current scores.
            Printscores(currentscores)

            # Decide whether to ask one adaptive follow-up.
            if Shouldaskfollowup(turnrecord, currentscores):
                # Build the follow-up question with the LLM or fallback logic.
                followupquestion = llm.Buildfollowupquestion(turnrecord, currentscores)

                # If a non-empty follow-up exists, ask it.
                if followupquestion:
                    # Print the follow-up.
                    print(f"Follow-up: {followupquestion}")

                    # Speak the follow-up if enabled.
                    voice.Speak(followupquestion)

                    # Start a new capture window for the follow-up answer.
                    tracker.Capturebegin(question["key"])

                    # Get the follow-up answer.
                    followupanswer, followupmodality = Getuseranswer(inputmode, voice)

                    # Stop capture and summarize follow-up emotion.
                    followupsummary = tracker.Captureend()

                    # If the user quits during the follow-up, stop the interview loop.
                    if followupanswer.lower() in {"quit", "exit"}:
                        break

                    # Add the follow-up turn into the score engine.
                    followuprecord = scorer.Addturn(
                        questionkey=question["key"],
                        questiontext=followupquestion,
                        askedtext=followupquestion,
                        answertext=followupanswer,
                        inputmodality=followupmodality,
                        emotionsummary=followupsummary,
                    )

                    # Mark this as a follow-up turn.
                    followuprecord["isfollowup"] = True

                    # Link it to the core question key.
                    followuprecord["parentquestionkey"] = question["key"]

                    # Recompute scores after the follow-up.
                    currentscores = scorer.Currentscores()

                    # Generate the assistant reply for the follow-up.
                    followupreply = llm.Buildturnreply(followuprecord, currentscores)

                    # Save that reply.
                    followuprecord["assistantreply"] = followupreply

                    # Save the follow-up record into session history.
                    sessionrecords.append(followuprecord)

                    # Print the follow-up reply.
                    print(f"\nAssistant: {followupreply}\n")

                    # Speak the follow-up reply if enabled.
                    voice.Speak(followupreply)

                    # Print updated scores.
                    Printscores(currentscores)

        # After all turns, compute final scores.
        finalscores = scorer.Currentscores()

        # If we collected at least one turn, build final outputs.
        if sessionrecords:
            # Tell the user the final summary is being built.
            print("\nGenerating final journal summary...\n")

            # Ask the LLM to build the final reflection.
            finalsummary = llm.Buildfinalsummary(sessionrecords, finalscores)

            # Print the final summary.
            print(finalsummary)

            # Print the final score snapshot.
            Printscores(finalscores)

            # Speak a short completion line if output is enabled.
            voice.Speak("Your final journal summary is ready.")

            # Save both JSON and DOCX outputs.
            paths = exporter.Saveall(
                sessionrecords=sessionrecords,
                finalscores=finalscores,
                finalsummary=finalsummary,
                metadata=metadata,
            )

            # Print output file locations.
            print(f"\nJSON saved to: {paths['jsonpath']}")
            print(f"DOCX saved to: {paths['docxpath']}\n")

    # Handle Ctrl+C cleanly.
    except KeyboardInterrupt:
        print("\nStopped by user.")

    # Always stop the tracker on exit.
    finally:
        tracker.Stop()


# Python requires this exact entrypoint check.
if __name__ == "__main__":
    Main()
