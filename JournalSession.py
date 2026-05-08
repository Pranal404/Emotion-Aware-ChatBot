"""
GUI-friendly session controller for the journaling assistant.

This module keeps the journaling flow out of the terminal `input()` loop so a
desktop interface can drive the same webcam, voice, scoring, LLM, and export
components one step at a time.
"""

import time

from EmotionTracker import EmotionTracker
from JournalFlow import (
    BuildMetadata,
    BuildQuestionText,
    Questions,
    ShouldAskFollowUp,
)
from JournalExporter import JournalExporter
from LLMClient import LLMClient
from ScoreEngine import JournalScorer
from VoiceEngine import VoiceEngine


class JournalSession:
    """
    Manage one active journal session for GUI or other non-terminal callers.
    """

    def __init__(self, InputMode="text", VoiceOutput=False, WebcamDisplay=False):
        self.InputMode = InputMode
        self.VoiceOutput = VoiceOutput
        self.WebcamDisplay = WebcamDisplay

        self.Voice = None
        self.Tracker = None
        self.Scorer = None
        self.Llm = None
        self.Exporter = None

        self.SessionRecords = []
        self.Metadata = {}
        self.CurrentQuestionIndex = 0
        self.ActiveQuestion = None
        self.PendingFollowUpQuestion = None
        self.LastCoreQuestion = None
        self.Started = False
        self.Finished = False
        self.FinalScores = None
        self.FinalSummary = ""
        self.ExportPaths = {}
        self.FollowUpCount = 0
        self.MaxFollowUps = 2

    def Start(self):
        """
        Start runtime components and return the first question event.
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

        self.Tracker.Start()
        time.sleep(1.0)

        self.Started = True
        self.Finished = False
        return self.PrepareNextQuestion()

    def BuildStatusEvent(self, Message):
        """
        Return a small status event for callers that expect dictionaries.
        """

        return {
            "type": "status",
            "message": Message,
        }

    def PrepareNextQuestion(self):
        """
        Prepare the next core or follow-up question and start emotion capture.
        """

        if self.Finished:
            return self.BuildFinishedEvent()

        if self.PendingFollowUpQuestion:
            Question = {
                "key": self.LastCoreQuestion["key"],
                "text": self.PendingFollowUpQuestion,
                "askedtext": self.PendingFollowUpQuestion,
                "isfollowup": True,
                "parentquestionkey": self.LastCoreQuestion["key"],
            }
            self.PendingFollowUpQuestion = None
        else:
            if self.CurrentQuestionIndex >= len(Questions):
                return self.FinishSession()

            BaseQuestion = Questions[self.CurrentQuestionIndex]
            self.CurrentQuestionIndex += 1
            self.LastCoreQuestion = BaseQuestion

            ScoreSnapshot = self.Scorer.CurrentScores()
            EmotionSnapshot = self.Tracker.Snapshot()
            AskedText = BuildQuestionText(
                BaseQuestion["text"],
                EmotionSnapshot,
                ScoreSnapshot,
            )
            Question = {
                "key": BaseQuestion["key"],
                "text": BaseQuestion["text"],
                "askedtext": AskedText,
                "isfollowup": False,
                "parentquestionkey": None,
            }

        self.ActiveQuestion = Question

        self.Voice.Speak(Question["askedtext"])
        self.Tracker.CaptureBegin(Question["key"])

        return {
            "type": "question",
            "question": Question["askedtext"],
            "questionkey": Question["key"],
            "isfollowup": Question["isfollowup"],
            "questionindex": self.CurrentQuestionIndex,
            "totalquestions": len(Questions),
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

        if AnswerText.lower() in {"quit", "exit"}:
            return self.FinishSession()

        Question = self.ActiveQuestion
        TurnRecord = self.Scorer.AddTurn(
            QuestionKey=Question["key"],
            QuestionText=Question["text"],
            AnswerText=AnswerText,
            EmotionSummary=EmotionSummary,
            AskedText=Question["askedtext"],
            InputModality=InputModality,
        )

        TurnRecord["isfollowup"] = Question["isfollowup"]
        if Question["isfollowup"]:
            TurnRecord["parentquestionkey"] = Question["parentquestionkey"]

        CurrentScores = self.Scorer.CurrentScores()
        AssistantReply = self.Llm.BuildTurnReply(TurnRecord, CurrentScores)
        TurnRecord["assistantreply"] = AssistantReply
        self.SessionRecords.append(TurnRecord)

        self.Voice.Speak(AssistantReply)

        if (
            not Question["isfollowup"]
            and self.FollowUpCount < self.MaxFollowUps
            and ShouldAskFollowUp(TurnRecord, CurrentScores)
        ):
            FollowUpQuestion = self.Llm.BuildFollowUpQuestion(TurnRecord, CurrentScores)
            if FollowUpQuestion:
                self.PendingFollowUpQuestion = FollowUpQuestion
                self.FollowUpCount += 1

        self.ActiveQuestion = None
        NextEvent = self.PrepareNextQuestion()

        return {
            "type": "turn",
            "turn": TurnRecord,
            "assistantreply": AssistantReply,
            "scores": CurrentScores,
            "next": NextEvent,
        }

    def RecordVoiceAnswer(self):
        """
        Record and transcribe one answer using the configured voice engine.
        """

        if self.Voice is None:
            return ""
        return self.Voice.Listen()

    def FinishSession(self):
        """
        Finalize the current session, export files, and stop the webcam.
        """

        if self.Finished:
            return self.BuildFinishedEvent()

        self.Finished = True
        self.ActiveQuestion = None
        self.PendingFollowUpQuestion = None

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
        else:
            self.FinalSummary = "No journal entries were recorded for this session."
            self.ExportPaths = {}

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
        }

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
