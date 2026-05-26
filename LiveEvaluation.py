"""
Live session evaluation helper.

What this file does:
1. It records simple quality metrics during one real GUI journal session.
2. It does not run extra CNN models.
3. It does not run extra LLM models.
4. It only observes the current live session and stores useful evaluation evidence.
5. At the end, it saves one JSON file under `Results/evaluation/`.
6. It also saves one simple live-session line chart for presentation evidence.

Why this file exists:
- `EvaluateEmotionModels.py` compares emotion checkpoints on validation images.
- `EvaluateLLMModels.py` compares LLMs on fixed scripted prompts.
- This file evaluates the real integrated user experience while the GUI is being used.

What this live evaluation measures for final LLM comparison:
- Whether the full core question flow completed.
- How long LLM replies took.
- What the user rated the session after it ended.

What it also stores as raw evidence:
- Emotion confidence.
- No-signal turns.
- Mismatch count.
- Voice events.
- Final journal scores.

Important Python syntax used here:
- `class LiveEvaluation:` groups all live-evaluation data and functions together.
- `self.Value` stores data on the current object so future methods can reuse it.
- `time.time()` returns the current timestamp in seconds.
- `json.dump(...)` writes a Python dictionary into a JSON file.
- `os.makedirs(..., exist_ok=True)` creates a folder only if it is missing.
"""

# Import `json` so live evaluation data can be saved as a JSON file.
import json

# Import `os` so folders and file paths can be created safely.
import os

# Store Matplotlib cache files in `/tmp` so chart generation works from GUI background threads.
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

# Import `time` so session duration and file timestamps can be measured.
import time

# Import matplotlib so live evaluation can create a graph without opening a GUI window.
import matplotlib

# Use non-GUI rendering because this code runs inside the desktop app.
matplotlib.use("Agg")

# Import pyplot for the live line chart.
import matplotlib.pyplot as plt

# Import `Config` so the evaluation output folder uses the project configuration style.
from config import Config


class LiveEvaluation:
    """
    Store live evaluation metrics for one real journal session.
    """

    def __init__(self, Metadata=None, EmotionModelPath="", LlmModelName=""):
        """
        Create a new live evaluation record.

        Parameters:
        - `Metadata`: session metadata already built by `JournalFlow.BuildMetadata(...)`.
        - `EmotionModelPath`: emotion checkpoint path used by the running tracker.
        - `LlmModelName`: OpenRouter model name used by the running LLM client.
        """

        # Create the config reader.
        ConfigObject = Config()

        # Resolve the evaluation output folder relative to the project root.
        self.OutputFolder = ConfigObject.ResolvePath(
            ConfigObject.Get("evaluation.outputdir", "Results/evaluation"),
            "Results/evaluation",
        )

        # Store the metadata dictionary, or an empty dictionary if none was provided.
        self.Metadata = dict(Metadata or {})

        # Store the emotion model path used by this session.
        self.EmotionModelPath = EmotionModelPath

        # Store the LLM model name used by this session.
        self.LlmModelName = LlmModelName

        # Store the session start time in seconds.
        self.StartedAt = time.time()

        # Store question events shown to the user.
        self.QuestionRecords = []

        # Store answer-turn metrics.
        self.TurnRecords = []

        # Store voice transcription metrics.
        self.VoiceRecords = []

        # Store final scores when the session ends.
        self.FinalScores = {}

        # Store the path to the normal journal JSON export if available.
        self.JournalJsonPath = ""

        # Store whether the final journal export completed.
        self.SessionCompleted = False

    def RecordQuestion(self, Question):
        """
        Record one question shown during the session.
        """

        # Add a compact question record to the question list.
        self.QuestionRecords.append({
            "questionkey": Question.get("key", ""),
            "askedtext": Question.get("askedtext", Question.get("text", "")),
            "isfollowup": bool(Question.get("isfollowup", False)),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        })

    def RecordVoice(self, Transcript, DurationSec):
        """
        Record one voice transcription event.
        """

        # Add one voice metric record.
        self.VoiceRecords.append({
            "transcriptwordcount": len((Transcript or "").split()),
            "transcriptionseconds": round(float(DurationSec), 4),
            "success": bool((Transcript or "").strip()),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        })

    def RecordTurn(self, TurnRecord, CurrentScores, AssistantReply, LlmSeconds):
        """
        Record metrics for one answered journal turn.
        """

        # Store only evaluation-relevant fields instead of copying everything.
        self.TurnRecords.append({
            "questionkey": TurnRecord.get("questionkey", ""),
            "inputmodality": TurnRecord.get("inputmodality", "text"),
            "isfollowup": bool(TurnRecord.get("isfollowup", False)),
            "answerwordcount": len(TurnRecord.get("answertext", "").split()),
            "assistantwordcount": len((AssistantReply or "").split()),
            "dominantemotion": TurnRecord.get("dominantemotion", "neutral"),
            "confidence": float(TurnRecord.get("confidence", 0.0)),
            "samplecount": int(TurnRecord.get("samplecount", 0)),
            "durationsec": float(TurnRecord.get("durationsec", 0.0)),
            "nosignal": bool(TurnRecord.get("nosignal", False)),
            "mismatchnote": TurnRecord.get("mismatchnote", "none"),
            "llmseconds": round(float(LlmSeconds), 4),
            "scoresnapshot": dict(CurrentScores or {}),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        })

    def SetFinalData(self, FinalScores, ExportPaths):
        """
        Store final session scores and normal journal export path.
        """

        # Save final scores for the live evaluation report.
        self.FinalScores = dict(FinalScores or {})

        # Save the normal journal JSON path if the exporter created one.
        self.JournalJsonPath = str((ExportPaths or {}).get("jsonpath", ""))

        # Mark live evaluation complete when a session produced at least one exported journal file.
        self.SessionCompleted = bool(self.JournalJsonPath)

    def Average(self, Values):
        """
        Return the average of a list, or zero for an empty list.
        """

        # Return zero if there are no values.
        if not Values:
            return 0.0

        # Return arithmetic average.
        return sum(Values) / len(Values)

    def BuildSummary(self, UserRating=None, UserNotes=""):
        """
        Build the final live-evaluation dictionary.
        """

        # Compute total session duration in seconds.
        TotalSessionSeconds = max(0.0, time.time() - self.StartedAt)

        # Count answered turns.
        QuestionsAnswered = len(self.TurnRecords)

        # Mark the session complete when it ended with an exported journal file.
        SessionCompleted = bool(self.SessionCompleted)

        # Count follow-up questions actually answered.
        FollowUpsAnswered = sum(1 for Row in self.TurnRecords if Row["isfollowup"])

        # Count follow-up questions shown.
        FollowUpsAsked = sum(1 for Row in self.QuestionRecords if Row["isfollowup"])

        # Count turns where no useful face signal was captured.
        NoSignalTurns = sum(1 for Row in self.TurnRecords if Row["nosignal"])

        # Count mismatch turns.
        MismatchCount = sum(1 for Row in self.TurnRecords if Row["mismatchnote"] != "none")

        # Compute average confidence across turns.
        AverageEmotionConfidence = self.Average([Row["confidence"] for Row in self.TurnRecords])

        # Compute average captured emotion sample count.
        AverageEmotionSamples = self.Average([Row["samplecount"] for Row in self.TurnRecords])

        # Compute average LLM latency.
        AverageLlmSeconds = self.Average([Row["llmseconds"] for Row in self.TurnRecords])

        # Compute average assistant response length.
        AverageAssistantWords = self.Average([Row["assistantwordcount"] for Row in self.TurnRecords])

        # Compute average voice transcription time.
        AverageVoiceSeconds = self.Average([Row["transcriptionseconds"] for Row in self.VoiceRecords])

        # Build the final JSON-safe summary dictionary.
        return {
            "sessioncompleted": SessionCompleted,
            "inputmode": self.Metadata.get("inputmode", ""),
            "voiceoutput": bool(self.Metadata.get("voiceoutput", False)),
            "voicebackend": self.Metadata.get("voicebackend", ""),
            "emotionmode": self.Metadata.get("emotionmode", ""),
            "emotionmodel": self.EmotionModelPath,
            "llmmodel": self.LlmModelName,
            "totalsessionseconds": round(TotalSessionSeconds, 2),
            "questionsasked": len(self.QuestionRecords),
            "questionsanswered": QuestionsAnswered,
            "followupsasked": FollowUpsAsked,
            "followupsanswered": FollowUpsAnswered,
            "averageemotionconfidence": round(AverageEmotionConfidence, 4),
            "averageemotionsamples": round(AverageEmotionSamples, 2),
            "nosignalturns": NoSignalTurns,
            "mismatchcount": MismatchCount,
            "averagellmseconds": round(AverageLlmSeconds, 4),
            "averagevoicesec": round(AverageVoiceSeconds, 4),
            "voiceattempts": len(self.VoiceRecords),
            "averageassistantwordcount": round(AverageAssistantWords, 2),
            "finalscores": dict(self.FinalScores),
            "userrating": UserRating,
            "usernotes": UserNotes,
            "journaljsonpath": self.JournalJsonPath,
            "questions": list(self.QuestionRecords),
            "turns": list(self.TurnRecords),
            "voiceevents": list(self.VoiceRecords),
        }

    def BuildChartValues(self, Summary):
        """
        Convert live summary fields into normalized chart values.
        """

        # Read the number of answered turns.
        QuestionsAnswered = int(Summary.get("questionsanswered", 0))

        # Read the number of no-signal turns.
        NoSignalTurns = int(Summary.get("nosignalturns", 0))

        # Score usable facial signal from zero to one.
        SignalScore = 1.0 - (NoSignalTurns / QuestionsAnswered) if QuestionsAnswered else 0.0

        # Read voice events.
        VoiceEvents = Summary.get("voiceevents", [])

        # Calculate voice success rate when voice was used.
        if VoiceEvents:
            VoiceScore = sum(1 for Row in VoiceEvents if Row.get("success")) / len(VoiceEvents)

        # If voice was not used, mark it as fully available instead of failing the session.
        else:
            VoiceScore = 1.0

        # Read LLM response time.
        AverageLlmSeconds = float(Summary.get("averagellmseconds", 0.0))

        # Convert response time to a zero-to-one speed score.
        SpeedScore = 1.0 - min(AverageLlmSeconds / 10.0, 1.0)

        # Read user rating if it exists.
        UserRating = Summary.get("userrating")

        # Convert rating to zero-to-one.
        RatingScore = float(UserRating) / 5.0 if UserRating else 0.0

        # Return labels and values for the line chart.
        return [
            ("emotion\nconfidence", float(Summary.get("averageemotionconfidence", 0.0))),
            ("usable\nface signal", SignalScore),
            ("voice\nsuccess", VoiceScore),
            ("response\nspeed", SpeedScore),
            ("user\nrating", RatingScore),
        ]

    def SaveChart(self, OutputPath, Summary):
        """
        Save one live-session line chart.
        """

        # Build normalized chart values.
        Values = self.BuildChartValues(Summary)

        # Build numeric x positions.
        Positions = list(range(len(Values)))

        # Read labels.
        Labels = [Row[0] for Row in Values]

        # Read scores.
        Scores = [Row[1] for Row in Values]

        # Create chart figure.
        plt.figure(figsize=(9, 5))

        # Draw the line.
        plt.plot(Positions, Scores, marker="o", linewidth=2, color="#2F5D50")

        # Add chart title.
        plt.title("Live LLM Session Evaluation")

        # Add y-axis label.
        plt.ylabel("Normalized score")

        # Set y-axis range.
        plt.ylim(0, 1.05)

        # Apply straight two-line labels.
        plt.xticks(Positions, Labels, rotation=0, ha="center")

        # Add grid.
        plt.grid(alpha=0.25)

        # Tighten layout.
        plt.tight_layout()

        # Save chart.
        plt.savefig(OutputPath)

        # Close chart.
        plt.close()

    def Save(self, UserRating=None, UserNotes=""):
        """
        Save the live-evaluation JSON file and return the saved path.
        """

        # Create the output folder if needed.
        os.makedirs(self.OutputFolder, exist_ok=True)

        # Build a timestamp for the filename.
        Timestamp = time.strftime("%Y%m%d_%H%M%S")

        # Build the output file path.
        OutputPath = os.path.join(self.OutputFolder, f"live_session_{Timestamp}.json")

        # Build the chart file path.
        ChartPath = os.path.join(self.OutputFolder, f"live_session_{Timestamp}_line.png")

        # Build the summary dictionary.
        Summary = self.BuildSummary(UserRating=UserRating, UserNotes=UserNotes)

        # Save a chart for the same live session.
        self.SaveChart(ChartPath, Summary)

        # Store chart path in the JSON summary.
        Summary["livechartpath"] = ChartPath

        # Open the output file for writing.
        with open(OutputPath, "w", encoding="utf-8") as File:

            # Save readable JSON.
            json.dump(Summary, File, indent=2)

        # Return the saved file path.
        return OutputPath
