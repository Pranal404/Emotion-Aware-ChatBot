"""
Open-ended journal conversation helpers.

This module replaces the old fixed-question rhythm with a calmer journal-book
flow. The assistant mostly lets the user keep writing, and only asks a direct
follow-up when the latest text plus facial-emotion signal strongly suggests it.
"""


ReflectionModes = {
    "study": {
        "label": "Study",
        "focus": "classes, assignments, exams, focus, friendships, and campus life",
    },
    "work": {
        "label": "Work",
        "focus": "meetings, workload, deadlines, colleagues, focus, and work-life balance",
    },
    "general": {
        "label": "General life",
        "focus": "home, relationships, routines, health, hobbies, memories, and plans",
    },
}


OpeningPrompts = {
    "study": (
        "Tell me about your day. You can start anywhere: classes, assignments, "
        "friends, stress, something good, or something still on your mind. "
        "Type finish when the entry feels complete."
    ),
    "work": (
        "Tell me about your day. You can start anywhere: work, meetings, people, "
        "pressure, progress, something good, or something still on your mind. "
        "Type finish when the entry feels complete."
    ),
    "general": (
        "Tell me about your day. You can start anywhere: life, people, routines, "
        "stress, something good, or something still on your mind. "
        "Type finish when the entry feels complete."
    ),
}


QuitCommands = {
    "quit",
    "exit",
    "finish",
    "finished",
    "done",
    "end",
    "stop",
    "save",
    "complete",
}


NegativeEmotions = {"sad", "fear", "anger", "disgust", "contempt"}
PositiveEmotions = {"happy", "surprise"}


TopicPlans = {
    "study": [
        {
            "key": "tomorrow_reminders",
            "label": "to-do brief",
            "guidance": "Ask whether there are assignments, deadlines, exams, events, or follow-ups to include in the To-Do Brief.",
        },
        {
            "key": "positive_moment",
            "label": "positive moment",
            "guidance": "Ask about one good, satisfying, or encouraging part of the day so the journal does not stay only with stress.",
        },
        {
            "key": "people",
            "label": "people",
            "guidance": "Ask briefly about friends, classmates, teachers, group work, or anyone the user needs to respond to.",
        },
        {
            "key": "energy",
            "label": "energy",
            "guidance": "Ask about energy, focus, sleep, or what would make studying easier tomorrow.",
        },
    ],
    "work": [
        {
            "key": "tomorrow_reminders",
            "label": "to-do brief",
            "guidance": "Ask whether there are meetings, deadlines, tasks, events, or people to include in the To-Do Brief.",
        },
        {
            "key": "blockers_or_wins",
            "label": "wins or blockers",
            "guidance": "Ask about one win, blocker, or piece of progress from work today.",
        },
        {
            "key": "people",
            "label": "people",
            "guidance": "Ask briefly about colleagues, managers, clients, or anyone the user needs to respond to.",
        },
        {
            "key": "work_life_boundary",
            "label": "work-life boundary",
            "guidance": "Ask what would help the user leave work in a better place tomorrow.",
        },
    ],
    "general": [
        {
            "key": "tomorrow_reminders",
            "label": "to-do brief",
            "guidance": "Ask whether there are tasks, errands, events, appointments, or people to include in the To-Do Brief.",
        },
        {
            "key": "positive_moment",
            "label": "positive moment",
            "guidance": "Ask about one good, meaningful, or peaceful part of the day.",
        },
        {
            "key": "people",
            "label": "people",
            "guidance": "Ask briefly about family, friends, conversations, or someone the user wants to follow up with.",
        },
        {
            "key": "routine_or_energy",
            "label": "routine or energy",
            "guidance": "Ask about energy, routine, health, or what would make tomorrow smoother.",
        },
    ],
}


def NormalizeReflectionMode(Mode):
    """
    Return a safe reflection mode key.
    """

    Mode = (Mode or "general").strip().lower()
    if Mode in {"student", "school", "study"}:
        return "study"
    if Mode in {"office", "office worker", "worker", "work"}:
        return "work"
    return "general"


def ModeLabel(Mode):
    """
    Return the user-facing label for a reflection mode.
    """

    Mode = NormalizeReflectionMode(Mode)
    return ReflectionModes[Mode]["label"]


def ModeFocus(Mode):
    """
    Return the journaling focus text for a reflection mode.
    """

    Mode = NormalizeReflectionMode(Mode)
    return ReflectionModes[Mode]["focus"]


def BuildOpeningPrompt(Mode):
    """
    Build the first open-ended prompt for a session.
    """

    Mode = NormalizeReflectionMode(Mode)
    return OpeningPrompts[Mode]


def IsQuitIntent(Text):
    """
    Return whether the user is clearly asking to end the journal session.
    """

    CleanText = (Text or "").strip().lower()
    return CleanText in QuitCommands


def RecentNegativeEmotionStreak(Records, Limit=3):
    """
    Count recent turns whose dominant emotion was negative.
    """

    Count = 0
    for Row in reversed(Records[-Limit:]):
        if Row.get("dominantemotion") in NegativeEmotions:
            Count += 1
        else:
            break
    return Count


def UsedTopicKeys(SessionRecords):
    """
    Return topic keys already used for coach pivots.
    """

    Keys = []
    for Row in SessionRecords:
        for FieldName in ("promptedtopic", "nexttopic"):
            Value = Row.get(FieldName)
            if Value and Value not in Keys:
                Keys.append(Value)
    return Keys


def PickBroadeningTopic(Mode, SessionRecords):
    """
    Pick the next profile-aware topic that has not been used yet.
    """

    Mode = NormalizeReflectionMode(Mode)
    Used = set(UsedTopicKeys(SessionRecords))

    for Topic in TopicPlans[Mode]:
        if Topic["key"] not in Used:
            return Topic

    return None


def BuildIntervention(
    TurnRecord,
    ScoreSnapshot,
    SessionRecords,
    QuestionsAsked,
    TurnsSinceQuestion,
    ReflectionMode="general",
):
    """
    Decide how strongly the assistant should intervene after a user entry.

    Most turns return ``reflect`` so the bot gives a brief acknowledgement and
    invites the user to continue. Direct questions are deliberately scarce.
    """

    WordCount = len(TurnRecord.get("answertext", "").split())
    Confidence = float(TurnRecord.get("confidence", 0.0))
    Mismatch = TurnRecord.get("mismatchnote", "none") != "none"
    DominantEmotion = TurnRecord.get("dominantemotion", "neutral")
    NegativeStreak = RecentNegativeEmotionStreak(SessionRecords + [TurnRecord])

    if QuestionsAsked >= 3:
        return {
            "action": "reflect",
            "reason": "question_limit_reached",
            "guidance": "Acknowledge briefly and invite the user to keep writing without asking a direct question.",
        }

    if TurnsSinceQuestion < 2:
        return {
            "action": "reflect",
            "reason": "recent_question",
            "guidance": "Do not ask another question yet. Give the user room to continue.",
        }

    if WordCount <= 3:
        return {
            "action": "ask",
            "reason": "very_short_entry",
            "guidance": "Ask for one concrete detail, in one sentence.",
        }

    if Mismatch and Confidence >= 0.70:
        return {
            "action": "ask",
            "reason": "strong_text_face_mismatch",
            "guidance": "Ask gently whether there is more underneath the way they described it.",
        }

    if NegativeStreak >= 3 and ScoreSnapshot.get("stress", 0.0) >= 7.0:
        return {
            "action": "ask",
            "reason": "sustained_stress_signal",
            "topic": "tomorrow_reminders",
            "guidance": "Ask one grounding question about what needs attention tomorrow.",
        }

    BroadeningTopic = PickBroadeningTopic(ReflectionMode, SessionRecords)
    if BroadeningTopic and len(SessionRecords) >= 1:
        return {
            "action": "ask",
            "reason": "topic_broadening",
            "topic": BroadeningTopic["key"],
            "topiclabel": BroadeningTopic["label"],
            "guidance": (
                BroadeningTopic["guidance"]
                + " Shift topics gently instead of asking the user to reflect deeper on the same thing."
            ),
        }

    if DominantEmotion in PositiveEmotions and Confidence >= 0.75:
        return {
            "action": "reflect",
            "reason": "positive_emotion_signal",
            "guidance": "Briefly reinforce the positive moment and invite more writing.",
        }

    if DominantEmotion in NegativeEmotions and Confidence >= 0.70:
        return {
            "action": "reflect",
            "reason": "negative_emotion_signal",
            "guidance": "Slow the pace and reassure the user that the entry can stay unpolished.",
        }

    return {
        "action": "reflect",
        "reason": "open_journal_space",
        "guidance": "Acknowledge briefly and invite the user to continue if there is more.",
    }


def BuildEmotionPattern(SessionRecords):
    """
    Build a compact emotion arc for final-summary prompting and fallback text.
    """

    if not SessionRecords:
        return "No facial-emotion pattern was recorded."

    Emotions = [Row.get("dominantemotion", "neutral") for Row in SessionRecords]
    First = Emotions[0]
    Last = Emotions[-1]

    NegativeTurns = [
        Row for Row in SessionRecords
        if Row.get("dominantemotion") in NegativeEmotions and not Row.get("nosignal")
    ]
    PositiveTurns = [
        Row for Row in SessionRecords
        if Row.get("dominantemotion") in PositiveEmotions and not Row.get("nosignal")
    ]
    MismatchTurns = [
        Row for Row in SessionRecords
        if Row.get("mismatchnote", "none") != "none"
    ]

    Parts = [f"The session moved from {First} toward {Last}."]

    if NegativeTurns:
        Parts.append("The strongest heavier signals appeared during more pressured parts of the entry.")

    if PositiveTurns:
        Parts.append("Positive signals appeared around moments that may be worth carrying forward.")

    if MismatchTurns:
        Parts.append("Some text and facial signals did not fully line up, so those moments may deserve gentle reflection.")

    return " ".join(Parts)
