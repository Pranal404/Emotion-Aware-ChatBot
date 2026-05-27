"""
GUI-friendly session controller for the journaling assistant.

This module keeps the journaling flow out of the terminal `input()` loop so a
desktop interface can drive the same webcam, voice, scoring, LLM, and export
components one step at a time.
"""

import time
import threading

from ConversationFlow import (
    BuildIntervention,
    BuildOpeningPrompt,
    IsQuitIntent,
    ModeLabel,
    NormalizeReflectionMode,
)
from EmotionTracker import EmotionTracker
from JournalFlow import BuildMetadata
from JournalExporter import JournalExporter
from LiveEvaluation import LiveEvaluation
from LLMClient import LLMClient
from ScoreEngine import JournalScorer
from VoiceEngine import VoiceEngine


class JournalSession:
    """
    Manage one active journal session for GUI or other non-terminal callers.
    """

    def __init__(
        self,
        InputMode="text",
        VoiceOutput=False,
        WebcamDisplay=False,
        ReflectionMode="general",
        LiveEvaluationEnabled=False,
    ):
        self.InputMode = InputMode
        self.VoiceOutput = VoiceOutput
        self.WebcamDisplay = WebcamDisplay
        self.ReflectionMode = NormalizeReflectionMode(ReflectionMode)
        self.LiveEvaluationEnabled = LiveEvaluationEnabled

        self.Voice = None
        self.Tracker = None
        self.Scorer = None
        self.Llm = None
        self.Exporter = None
        self.LiveEvaluator = None

        self.SessionRecords = []
        self.Metadata = {}
        self.ActiveQuestion = None
        self.Started = False
        self.Finished = False
        self.FinalScores = None
        self.FinalSummary = ""
        self.ExportPaths = {}
        self.CoachQuestionCount = 0
        self.TurnsSinceQuestion = 3
        self.SpeechLock = threading.Lock()

    def Start(self):
        """
        Start runtime components and return the first open journal prompt.
        """

        if self.Started:
            return self.BuildStatusEvent("Session is already running.")

        self.Voice = VoiceEngine(
            InputEnabled=self.InputMode in {"voice", "hybrid"},
            OutputEnabled=self.VoiceOutput,
        )
        self.Tracker = EmotionTracker(Display=self.WebcamDisplay)
        self.Scorer = JournalScorer()
        self.Llm = LLMClient()
        self.Exporter = JournalExporter()
        self.Metadata = BuildMetadata(
            self.InputMode,
            self.VoiceOutput,
            self.Voice,
            self.Scorer,
            self.Llm,
        )
        self.Metadata["reflectionmode"] = self.ReflectionMode
        self.Metadata["reflectionlabel"] = ModeLabel(self.ReflectionMode)
        if self.LiveEvaluationEnabled:
            self.LiveEvaluator = LiveEvaluation(
                Metadata=self.Metadata,
                EmotionModelPath=self.Tracker.CheckpointPath,
                LlmModelName=getattr(self.Llm, "ChatModelName", getattr(self.Llm, "ModelName", "")),
            )

        self.Tracker.Start()
        time.sleep(1.0)

        self.Started = True
        self.Finished = False
        return self.PrepareNextPrompt(BuildOpeningPrompt(self.ReflectionMode))

    def BuildStatusEvent(self, Message):
        """
        Return a small status event for callers that expect dictionaries.
        """

        return {
            "type": "status",
            "message": Message,
        }

    def PrepareNextPrompt(self, PromptText, Intervention=None):
        """
        Prepare the next open-ended prompt and start emotion capture.
        """

        if self.Finished:
            return self.BuildFinishedEvent()

        Intervention = Intervention or {
            "action": "reflect",
            "reason": "opening_prompt",
        }
        IsDirectQuestion = Intervention.get("action") == "ask"
        PromptText = (PromptText or "").strip()
        if not PromptText:
            PromptText = "Keep going if there is more from today you want to add, or type finish when the entry feels complete."

        Question = {
            "key": "open_journal",
            "text": "Open-ended journal entry",
            "askedtext": PromptText,
            "isfollowup": IsDirectQuestion,
            "parentquestionkey": None,
            "interventionreason": Intervention.get("reason", "open_journal_space"),
            "interventiontopic": Intervention.get("topic"),
        }

        self.ActiveQuestion = Question

        self.SpeakAsync(Question["askedtext"])
        self.Tracker.CaptureBegin(Question["key"])
        if self.LiveEvaluator is not None:
            self.LiveEvaluator.RecordQuestion(Question)

        return {
            "type": "question",
            "question": Question["askedtext"],
            "questionkey": Question["key"],
            "isfollowup": Question["isfollowup"],
            "questionindex": len(self.SessionRecords) + 1,
            "totalquestions": "open",
            "promptlabel": "Follow-up" if IsDirectQuestion else "Journal",
            "interventionreason": Question["interventionreason"],
            "scores": self.Scorer.CurrentScores(),
            "emotion": self.Tracker.Snapshot(),
        }

    def SubmitAnswer(self, AnswerText, InputModality="text"):
        """
        Submit one typed or transcribed answer and return the resulting event.
        """

        if not self.Started:
            return self.BuildStatusEvent("Start a session before submitting an answer.")

        if self.Finished:
            return self.BuildFinishedEvent()

        if not self.ActiveQuestion:
            return self.BuildStatusEvent("No active question is waiting for an answer.")

        AnswerText = (AnswerText or "").strip()
        if not AnswerText:
            return self.BuildStatusEvent("Answer text is empty.")

        EmotionSummary = self.Tracker.CaptureEnd()

        if IsQuitIntent(AnswerText):
            return self.FinishSession()

        Question = self.ActiveQuestion
        TurnRecord = self.Scorer.AddTurn(
            QuestionKey=Question["key"],
            QuestionText=Question["text"],
            AnswerText=AnswerText,
            EmotionSummary=EmotionSummary,
            AskedText=Question["askedtext"],
            InputModality=InputModality,
            ReflectionMode=self.ReflectionMode,
        )

        TurnRecord["isfollowup"] = Question["isfollowup"]
        TurnRecord["interventionreason"] = Question.get("interventionreason", "open_journal_space")
        TurnRecord["promptedtopic"] = Question.get("interventiontopic")

        CurrentScores = self.Scorer.CurrentScores()
        Intervention = BuildIntervention(
            TurnRecord,
            CurrentScores,
            self.SessionRecords,
            self.CoachQuestionCount,
            self.TurnsSinceQuestion,
            self.ReflectionMode,
        )

        if Intervention.get("action") == "ask":
            self.CoachQuestionCount += 1
            self.TurnsSinceQuestion = 0
        else:
            self.TurnsSinceQuestion += 1

        LlmStartedAt = time.perf_counter()
        AssistantReply = self.Llm.BuildJournalCoachPrompt(
            TurnRecord,
            CurrentScores,
            self.SessionRecords + [TurnRecord],
            self.ReflectionMode,
            Intervention,
        )
        LlmSeconds = time.perf_counter() - LlmStartedAt
        TurnRecord["assistantreply"] = AssistantReply
        TurnRecord["nextaction"] = Intervention.get("action", "reflect")
        TurnRecord["nextreason"] = Intervention.get("reason", "open_journal_space")
        TurnRecord["nexttopic"] = Intervention.get("topic")
        self.SessionRecords.append(TurnRecord)
        if self.LiveEvaluator is not None:
            self.LiveEvaluator.RecordTurn(
                TurnRecord=TurnRecord,
                CurrentScores=CurrentScores,
                AssistantReply=AssistantReply,
                LlmSeconds=LlmSeconds,
            )

        self.ActiveQuestion = None
        NextEvent = self.PrepareNextPrompt(AssistantReply, Intervention)

        return {
            "type": "turn",
            "turn": TurnRecord,
            "assistantreply": "",
            "scores": CurrentScores,
            "next": NextEvent,
        }

    def RecordVoiceAnswer(self):
        """
        Record and transcribe one answer using the configured voice engine.
        """

        if self.Voice is None:
            return ""
        StartedAt = time.perf_counter()
        Transcript = self.Voice.Listen()
        DurationSec = time.perf_counter() - StartedAt
        if self.LiveEvaluator is not None:
            self.LiveEvaluator.RecordVoice(Transcript, DurationSec)
        return Transcript

    def SpeakAsync(self, Text):
        """
        Speak assistant text without blocking the GUI session flow.
        """

        if self.Voice is None or not Text:
            return

        def Worker():
            with self.SpeechLock:
                if self.Finished:
                    return
                self.Voice.Speak(Text)

        threading.Thread(target=Worker, daemon=True).start()

    def FinishSession(self):
        """
        Finalize the current session, export files, and stop the webcam.
        """

        if self.Finished:
            return self.BuildFinishedEvent()

        self.Finished = True
        self.ActiveQuestion = None

        if self.Scorer is not None:
            self.FinalScores = self.Scorer.CurrentScores()
        else:
            self.FinalScores = {}

        if self.SessionRecords:
            self.FinalSummary = self.Llm.BuildFinalSummary(
                self.SessionRecords,
                self.FinalScores,
            )
            self.Voice.Speak("Your final journal summary is ready.")
            self.ExportPaths = self.Exporter.SaveAll(
                SessionRecords=self.SessionRecords,
                FinalScores=self.FinalScores,
                FinalSummary=self.FinalSummary,
                Metadata=self.Metadata,
            )
            if self.LiveEvaluator is not None:
                self.LiveEvaluator.SetFinalData(self.FinalScores, self.ExportPaths)
        else:
            self.FinalSummary = "No journal entries were recorded for this session."
            self.ExportPaths = {}
            if self.LiveEvaluator is not None:
                self.LiveEvaluator.SetFinalData(self.FinalScores, self.ExportPaths)

        self.Stop()
        return self.BuildFinishedEvent()

    def BuildFinishedEvent(self):
        """
        Return the final session payload.
        """

        return {
            "type": "finished",
            "records": list(self.SessionRecords),
            "finalscores": self.FinalScores or {},
            "finalsummary": self.FinalSummary,
            "paths": dict(self.ExportPaths),
            "metadata": dict(self.Metadata),
            "liveevaluationenabled": self.LiveEvaluator is not None,
        }

    def SaveLiveEvaluationFeedback(self, UserRating=None, UserNotes=""):
        """
        Save live-evaluation feedback after the GUI asks the user.
        """

        if self.LiveEvaluator is None:
            return ""
        SavedPath = self.LiveEvaluator.Save(
            UserRating=UserRating,
            UserNotes=UserNotes,
        )
        return SavedPath

    def Stop(self):
        """
        Stop runtime components without exporting unfinished data.
        """

        if self.Tracker is not None:
            self.Tracker.Stop()
        self.Started = False

    def GetScores(self):
        """
        Return the latest score snapshot.
        """

        if self.Scorer is None:
            return {}
        return self.Scorer.CurrentScores()

    def GetEmotionSnapshot(self):
        """
        Return the latest live emotion snapshot.
        """

        if self.Tracker is None:
            return {}
        return self.Tracker.Snapshot()

    def GetPreviewFrame(self):
        """
        Return the latest annotated webcam frame, if available.
        """

        if self.Tracker is None:
            return None
        return self.Tracker.GetPreviewFrame()
