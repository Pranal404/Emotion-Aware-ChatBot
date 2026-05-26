"""
Shared journal-flow helpers used by GUI session code.

This keeps the GUI from depending on the terminal runner in
`JournalAssistBot.py`. The terminal app can stay as its own entry point, while
the GUI imports these neutral flow helpers.
"""


Questions = [
    {"key": "workstudy", "text": "How was your work or study today?"},
    {"key": "social", "text": "How did your social interactions feel today?"},
    {"key": "stress", "text": "Did anything stress you today?"},
    {"key": "happy", "text": "What made you feel happy today?"},
    {"key": "productivity", "text": "How productive do you think you were today?"},
    {"key": "overall", "text": "How are you feeling overall right now?"},
]


def BuildQuestionText(BaseQuestion, EmotionSnapshot, ScoreSnapshot):
    """
    Build the actual question text shown to the user.
    """

    StableEmotion = EmotionSnapshot.get("stableemotion", "neutral")
    Stress = ScoreSnapshot.get("stress", 0.0)

    if StableEmotion in {"sad", "fear"}:
        return f"Take your time with this one. {BaseQuestion}"

    if StableEmotion in {"anger", "disgust", "contempt"}:
        return f"Let's go gently and keep it simple. {BaseQuestion}"

    if Stress >= 7.0:
        return f"Take your time with this one. {BaseQuestion}"

    if StableEmotion in {"happy", "surprise"}:
        return f"Let's keep building on that. {BaseQuestion}"

    return BaseQuestion


def ShouldAskFollowUp(TurnRecord, ScoreSnapshot):
    """
    Decide whether one extra follow-up question would be useful.

    The GUI uses stricter triggers so the assistant feels curious without
    interrupting the journal too often.
    """

    WordCount = len(TurnRecord["answertext"].split())
    Confidence = float(TurnRecord.get("confidence", 0.0))
    NegativeEmotion = TurnRecord["dominantemotion"] in {
        "sad",
        "fear",
        "anger",
        "disgust",
        "contempt",
    }

    if TurnRecord["mismatchnote"] != "none" and Confidence >= 0.65:
        return True

    if ScoreSnapshot["stress"] >= 7.5:
        return True

    if TurnRecord["questionkey"] == "productivity" and ScoreSnapshot["productivity"] <= 3.5:
        return True

    if WordCount <= 3:
        return True

    if NegativeEmotion and Confidence >= 0.70 and WordCount <= 20:
        return True

    return False


def BuildMetadata(InputMode, VoiceOutput, Voice, Scorer, Llm):
    """
    Build one metadata dictionary describing how the current session was run.
    """

    return {
        "inputmode": InputMode,
        "voiceoutput": VoiceOutput,
        "voicebackend": Voice.BackendName(),
        "emotionmode": Scorer.ModeName(),
        "textmodel": Llm.ModelName,
        "chatmodel": getattr(Llm, "ChatModelName", Llm.ModelName),
        "summarymodel": getattr(Llm, "SummaryModelName", Llm.ModelName),
    }
