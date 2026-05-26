"""
Main application runner for the simplified emotion-aware journaling assistant.

This file is the full pipeline coordinator.

High-level purpose:
- Ask the user structured journal questions.
- Collect the answer by text or voice.
- Capture the user's facial emotion while they answer.
- Score that turn with the simplified Ekman-only scoring logic.
- Send the turn to the LLM for an assistant reply.
- Optionally ask one follow-up question.
- Generate a final summary and export the session.

Complete step-by-step runtime pipeline:
1. `Main()` starts.
2. The user chooses input mode:
   - text
   - voice
   - hybrid
3. The user chooses whether assistant replies should be spoken aloud.
4. The program creates all core objects:
   - `VoiceEngine`
   - `EmotionTracker`
   - `JournalScorer`
   - `LLMClient`
   - `JournalExporter`
5. `EmotionTracker.Start()` launches the webcam in a background thread.
6. The main thread enters the question loop.
7. Before asking a question, the current emotion snapshot is read from `EmotionTracker.Snapshot()`.
8. The wording of the next question is gently adapted by `BuildQuestionText(...)`.
9. The question is printed and optionally spoken aloud.
10. `EmotionTracker.CaptureBegin(...)` starts storing emotion samples for this one answer window.
11. The user answer is collected by `GetUserAnswer(...)`.
12. `EmotionTracker.CaptureEnd()` stops capture and returns one summary for that answer window.
13. `JournalScorer.AddTurn(...)` converts answer text + facial emotion into simple Ekman-based scores.
14. `LLMClient.BuildTurnReply(...)` generates the assistant reply.
15. The reply is printed and optionally spoken.
16. `ShouldAskFollowUp(...)` decides whether one follow-up question is useful.
17. If yes, the same capture-answer-score-reply cycle runs once more for the follow-up.
18. After the loop ends, `JournalScorer.CurrentScores()` builds final session scores.
19. `LLMClient.BuildFinalSummary(...)` generates the final reflective journal summary.
20. `JournalExporter.SaveAll(...)` writes JSON and DOCX files.
21. `EmotionTracker.Stop()` closes the webcam cleanly.

Why this file exists:
- The project has several separate subsystems.
- This file is the one place where their order and interaction are controlled.

Python syntax notes used here:
- `if __name__ == "__main__":` means "run `Main()` only if this file is executed directly".
- `for Index, Question in enumerate(Questions, start=1):` loops through questions while also numbering them.
- `try ... finally ...` makes sure the webcam is stopped even if an error or keyboard interrupt happens.
"""

# Import `time` so the app can pause briefly after starting the webcam.
import time

# Import `load_dotenv` so `.env` values are available before objects try to read secrets.
from dotenv import load_dotenv

# Import the webcam emotion tracker.
from EmotionTracker import EmotionTracker

# Import the voice input/output engine.
from VoiceEngine import VoiceEngine

# Import the simplified Ekman-only scorer.
from ScoreEngine import JournalScorer

# Import the OpenRouter text client.
from LLMClient import LLMClient

# Import the JSON and DOCX exporter.
from JournalExporter import JournalExporter


# Load `.env` immediately so secrets are available before any runtime objects are created.
load_dotenv()


# Store the six core journal questions in order.
Questions = [
    {"key": "workstudy", "text": "How was your work or study today?"},
    {"key": "social", "text": "How did your social interactions feel today?"},
    {"key": "stress", "text": "Did anything stress you today?"},
    {"key": "happy", "text": "What made you feel happy today?"},
    {"key": "productivity", "text": "How productive do you think you were today?"},
    {"key": "overall", "text": "How are you feeling overall right now?"},
]


# Define a helper that prints the current session scores.
def PrintScores(Scores):
    """
    Print the current score snapshot in a readable way.
    """

    # Print a section heading with a blank line before it.
    print("\nCurrent scores")

    # Print the current stress score.
    print(f"- stress: {Scores['stress']:.1f}/10")

    # Print the current happiness score.
    print(f"- happiness: {Scores['happiness']:.1f}/10")

    # Print the current productivity score.
    print(f"- productivity: {Scores['productivity']:.1f}/10")

    # Print the current overall day score.
    print(f"- overall day: {Scores['overallday']:.1f}/10")

    # Print the current dominant session emotion.
    print(f"- dominant emotion: {Scores['dominantemotion']}")

    # Print how many mismatch notes have been seen so far.
    print(f"- mismatch count: {Scores['mismatchcount']}\n")


# Define a helper that asks the user how answers should be entered.
def ChooseInputMode():
    """
    Ask the user whether the session should use text, voice, or hybrid input.
    """

    # Ask for input mode, trim surrounding spaces, and convert the text to lowercase.
    Mode = input("Input mode [text/voice/hybrid] (default text): ").strip().lower()

    # If the answer is not one of the supported modes, fall back safely to `text`.
    if Mode not in {"text", "voice", "hybrid"}:
        return "text"

    # Return the validated input mode.
    return Mode


# Define a helper that asks whether assistant replies should be spoken aloud.
def ChooseVoiceOutput():
    """
    Ask whether the assistant should speak its replies aloud.
    """

    # Ask the user for a yes/no decision, strip spaces, and convert to lowercase.
    Answer = input("Speak assistant replies aloud? [y/N]: ").strip().lower()

    # Return `True` only for clear yes-like answers.
    return Answer in {"y", "yes"}


# Define a helper that collects one user answer.
def GetUserAnswer(InputMode, Voice):
    """
    Collect one answer from the user using text, voice, or hybrid mode.

    Returns:
    - answer text
    - input modality label
    """

    # If the session is text-only, read the answer from the keyboard.
    if InputMode == "text":
        return input("You: ").strip(), "text"

    # If the session is voice-only, try the microphone first.
    if InputMode == "voice":
        Answer = Voice.Listen()
        if Answer:
            return Answer, "voice"
        return input("Voice failed. Type instead: ").strip(), "text"

    # In hybrid mode, first let the user type directly if they want.
    Typed = input("You (type, or press Enter to use voice): ").strip()

    # If the user typed something, return that text immediately.
    if Typed:
        return Typed, "text"

    # Otherwise try voice input.
    Answer = Voice.Listen()
    if Answer:
        return Answer, "voice"

    # If voice input failed too, use a final typed fallback.
    return input("Voice failed. Type instead: ").strip(), "text"


# Define a helper that slightly adapts the next question based on the current state.
def BuildQuestionText(BaseQuestion, EmotionSnapshot, ScoreSnapshot):
    """
    Build the actual question text shown to the user.

    Why this exists:
    - The system should feel emotion-aware without sounding intrusive.
    - The adaptation here is intentionally gentle and conservative.
    """

    # Read the current stable emotion from the live snapshot.
    StableEmotion = EmotionSnapshot.get("stableemotion", "neutral")

    # Read the current session stress score.
    Stress = ScoreSnapshot.get("stress", 0.0)

    # If the live emotion looks sad or fearful, soften the wording.
    if StableEmotion in {"sad", "fear"}:
        return f"Take your time with this one. {BaseQuestion}"

    # If the live emotion looks angry, make the wording calm and low-pressure.
    if StableEmotion in {"anger", "disgust", "contempt"}:
        return f"Let's go gently and keep it simple. {BaseQuestion}"

    # If session stress is already high, soften the wording as well.
    if Stress >= 7.0:
        return f"Take your time with this one. {BaseQuestion}"

    # If the live emotion looks happy, keep the tone encouraging.
    if StableEmotion in {"happy", "surprise"}:
        return f"Let's keep building on that. {BaseQuestion}"

    # Otherwise keep the original question text.
    return BaseQuestion


# Define a helper that decides whether one follow-up question should be asked.
def ShouldAskFollowUp(TurnRecord, ScoreSnapshot):
    """
    Decide whether one extra follow-up question would be useful.
    """

    # If the answer text and face signal appeared to disagree, ask one follow-up.
    if TurnRecord["mismatchnote"] != "none":
        return True

    # If the emotion looked negative, ask one follow-up.
    if TurnRecord["dominantemotion"] in {"sad", "fear", "anger", "disgust", "contempt"}:
        return True

    # If the stress score is high, ask one follow-up.
    if ScoreSnapshot["stress"] >= 7.0:
        return True

    # If the productivity score is low in the productivity domain, ask one follow-up.
    if TurnRecord["questionkey"] == "productivity" and ScoreSnapshot["productivity"] <= 4.0:
        return True

    # If the answer text is extremely short, a follow-up can add useful detail.
    if len(TurnRecord["answertext"].split()) <= 3:
        return True

    # Otherwise skip the follow-up.
    return False


# Define a helper that builds metadata for JSON and DOCX export.
def BuildMetadata(InputMode, VoiceOutput, Voice, Scorer, Llm):
    """
    Build one metadata dictionary describing how the current session was run.
    """

    # Return the session metadata dictionary.
    return {
        "inputmode": InputMode,
        "voiceoutput": VoiceOutput,
        "voicebackend": Voice.BackendName(),
        "emotionmode": Scorer.ModeName(),
        "textmodel": Llm.ModelName,
        "chatmodel": getattr(Llm, "ChatModelName", Llm.ModelName),
        "summarymodel": getattr(Llm, "SummaryModelName", Llm.ModelName),
    }


# Define the main application entry point.
def Main():
    """
    Run the full journaling session from start to finish.

    Detailed execution order inside this function:
    1. Ask for user interaction settings.
    2. Build all subsystem objects.
    3. Start the webcam tracker.
    4. Loop through the six core questions.
    5. For each question:
       - adapt wording
       - speak question if needed
       - start emotion capture
       - collect user answer
       - stop emotion capture
       - score the turn
       - get assistant reply
       - optionally ask one follow-up
    6. After the loop:
       - compute final scores
       - generate final summary
       - save JSON and DOCX
    7. Always stop the webcam in `finally`.
    """

    # Ask how the user wants to provide answers.
    InputMode = ChooseInputMode()

    # Ask whether assistant replies should be spoken aloud.
    VoiceOutput = ChooseVoiceOutput()

    # Create the voice engine.
    Voice = VoiceEngine(
        InputEnabled=InputMode in {"voice", "hybrid"},
        OutputEnabled=VoiceOutput,
    )

    # Create the webcam emotion tracker.
    Tracker = EmotionTracker(Display=True)

    # Create the simplified Ekman-only scorer.
    Scorer = JournalScorer()

    # Create the text LLM client.
    Llm = LLMClient()

    # Create the exporter used at the end of the session.
    Exporter = JournalExporter()

    # Start an empty list that will store every turn record from the session.
    SessionRecords = []

    # Build one metadata dictionary now so it can be exported later.
    Metadata = BuildMetadata(InputMode, VoiceOutput, Voice, Scorer, Llm)

    # Start the webcam tracker in the background.
    Tracker.Start()

    # Wait briefly so the webcam has time to warm up.
    time.sleep(1.0)

    # Print startup instructions for the user.
    print("\nEmotion-Aware Structured Journaling Assistant")
    print("Webcam window should open.")
    print("Answer each question in the terminal or by voice.")
    print("Type 'quit' or say 'quit' at any time to stop.\n")

    # Use `try ... except ... finally` so the tracker is always stopped cleanly.
    try:

        # Loop through the core questions in order while also numbering them for display.
        for Index, Question in enumerate(Questions, start=1):

            # If the webcam tracker stopped unexpectedly, stop the session too.
            if not Tracker.Running:
                break

            # Read the current score snapshot before asking the next question.
            ScoreSnapshot = Scorer.CurrentScores()

            # Read the current live emotion snapshot before asking the next question.
            EmotionSnapshot = Tracker.Snapshot()

            # Build the actual question text shown to the user.
            AskedText = BuildQuestionText(
                Question["text"],
                EmotionSnapshot,
                ScoreSnapshot,
            )

            # Print the question number.
            print(f"Question {Index}/{len(Questions)}")

            # Print the actual question text.
            print(AskedText)

            # Speak the question if voice output is enabled.
            Voice.Speak(AskedText)

            # Start collecting emotion samples for this answer window.
            Tracker.CaptureBegin(Question["key"])

            # Collect the user's answer.
            AnswerText, InputModality = GetUserAnswer(InputMode, Voice)

            # Stop the answer-window capture and summarize it.
            EmotionSummary = Tracker.CaptureEnd()

            # If the user typed or said a quit command, stop the loop.
            if AnswerText.lower() in {"quit", "exit"}:
                break

            # AddTurn = score one new answer
            # CurrentScores = summarize all answers so far
            # Score the turn using answer text plus captured facial emotion.
            TurnRecord = Scorer.AddTurn(
                QuestionKey=Question["key"],
                QuestionText=Question["text"],
                AnswerText=AnswerText,
                EmotionSummary=EmotionSummary,
                AskedText=AskedText,
                InputModality=InputModality,
            )

            # Get the updated score snapshot after adding the turn.
            # Example:
            # CurrentScores = average of question 1
            # CurrentScores = average of question 1 + question 2
            # CurrentScores = average of question 1 + question 2 + question 3
            CurrentScores = Scorer.CurrentScores()

            # Ask the LLM for the assistant reply.
            AssistantReply = Llm.BuildTurnReply(TurnRecord, CurrentScores)

            # Store the reply in the turn record.
            TurnRecord["assistantreply"] = AssistantReply

            # Mark the turn as a core question.
            TurnRecord["isfollowup"] = False

            # Append the turn record to the full session history.
            SessionRecords.append(TurnRecord)

            # Print the detected emotion summary for transparency and debugging.
            print(
                f"\nCaptured emotion: {TurnRecord['dominantemotion']} "
                f"({TurnRecord['confidence']:.2f})"
            )
            print(
                f"Signal samples: {TurnRecord['samplecount']}, "
                f"duration: {TurnRecord['durationsec']:.2f}s, "
                f"no signal: {TurnRecord['nosignal']}"
            )
            print(
                f"Emotion tone: {TurnRecord['emotiontone']}, "
                f"text tone: {TurnRecord['texttone']}"
            )

            # If a mismatch was detected, print it.
            if TurnRecord["mismatchnote"] != "none":
                print(f"Mismatch: {TurnRecord['mismatchnote']}")

            # Print the assistant reply.
            print(f"\nAssistant: {AssistantReply}\n")

            # Speak the assistant reply if voice output is enabled.
            Voice.Speak(AssistantReply)

            # Print the updated session scores.
            PrintScores(CurrentScores)

            # Decide whether one follow-up question should be asked.
            if ShouldAskFollowUp(TurnRecord, CurrentScores):

                # Build the follow-up question using the LLM or the fallback logic.
                FollowUpQuestion = Llm.BuildFollowUpQuestion(TurnRecord, CurrentScores)

                # If the follow-up question is not empty, ask it.
                if FollowUpQuestion:

                    # Print the follow-up question.
                    print(f"Follow-up: {FollowUpQuestion}")

                    # Speak the follow-up question if voice output is enabled.
                    Voice.Speak(FollowUpQuestion)

                    # Start a new answer-window capture for the follow-up.
                    Tracker.CaptureBegin(Question["key"])

                    # Collect the follow-up answer.
                    FollowUpAnswer, FollowUpModality = GetUserAnswer(InputMode, Voice)

                    # Stop the follow-up capture window and summarize it.
                    # Also provides most dominant emotion.
                    FollowUpSummary = Tracker.CaptureEnd()

                    # If the user quits during the follow-up, stop the loop.
                    if FollowUpAnswer.lower() in {"quit", "exit"}:
                        break

                    # Score the follow-up turn.
                    FollowUpRecord = Scorer.AddTurn(
                        QuestionKey=Question["key"],
                        QuestionText=FollowUpQuestion,
                        AnswerText=FollowUpAnswer,
                        EmotionSummary=FollowUpSummary,
                        AskedText=FollowUpQuestion,
                        InputModality=FollowUpModality,
                    )

                    # Mark the turn as a follow-up.
                    FollowUpRecord["isfollowup"] = True

                    # Store the parent question key for clarity.
                    FollowUpRecord["parentquestionkey"] = Question["key"]

                    # Recompute the running session scores.
                    CurrentScores = Scorer.CurrentScores()

                    # Ask the LLM for the assistant reply to the follow-up.
                    FollowUpReply = Llm.BuildTurnReply(FollowUpRecord, CurrentScores)

                    # Save the reply into the follow-up record.
                    FollowUpRecord["assistantreply"] = FollowUpReply

                    # Append the follow-up record to the full session history.
                    SessionRecords.append(FollowUpRecord)

                    # Print the assistant reply to the follow-up.
                    print(f"\nAssistant: {FollowUpReply}\n")

                    # Speak the assistant reply if voice output is enabled.
                    Voice.Speak(FollowUpReply)

                    # Print the updated scores after the follow-up.
                    PrintScores(CurrentScores)

        # After the question loop ends, compute final session scores.
        FinalScores = Scorer.CurrentScores()

        # Only build exports if at least one answer was actually recorded.
        if SessionRecords:

            # Tell the user that the final summary is being generated.
            print("\nGenerating final journal summary...\n")

            # Ask the LLM to generate the final reflective summary.
            FinalSummary = Llm.BuildFinalSummary(SessionRecords, FinalScores)

            # Print the final summary to the terminal.
            print(FinalSummary)

            # Print the final score snapshot.
            PrintScores(FinalScores)

            # Speak a short completion message if voice output is enabled.
            Voice.Speak("Your final journal summary is ready.")

            # Save JSON and DOCX outputs.
            Paths = Exporter.SaveAll(
                SessionRecords=SessionRecords,
                FinalScores=FinalScores,
                FinalSummary=FinalSummary,
                Metadata=Metadata,
            )

            # Print where the output files were saved.
            print(f"\nJSON saved to: {Paths['jsonpath']}")
            print(f"DOCX saved to: {Paths['docxpath']}\n")

    # If the user presses Ctrl+C, show a short stop message.
    except KeyboardInterrupt:
        print("\nStopped by user.")

    # Always stop the tracker whether the session finished normally or not.
    finally:
        Tracker.Stop()


# This entry-point check means `Main()` runs only when this file is executed directly.
if __name__ == "__main__":
    Main()
