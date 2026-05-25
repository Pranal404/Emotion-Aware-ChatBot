"""
Simple Ekman-based score engine for the emotion-aware journaling assistant.

What this file does:
1. It receives the user's answer text from `JournalAssistBot.py`.
2. It receives the captured facial emotion summary from `EmotionTracker.py`.
3. It maps the detected emotion to simple Ekman-style score values.
4. It reads a few basic word hints from the user's text.
5. It combines face emotion and answer text into stress, happiness, and productivity scores.
6. It detects simple mismatch cases between what the user says and what the face model sees.
7. It stores every scored turn in `self.Records`.
8. It calculates running session-level scores for the full journal.

Why this file exists:
- The raw emotion label alone is not enough for the final journal.
- The app needs numeric scores that are easy to print, export, and explain.
- Keeping scoring in one file makes the whole system easier to debug.

Why this version is simpler:
- It uses only one scoring model: Ekman-style emotion categories.
- It keeps only one text-analysis helper.
- It keeps mismatch logic inside `AddTurn(...)` instead of spreading it across extra methods.
- It still returns the same dictionary keys expected by `JournalAssistBot.py`, `LLMClient.py`, and `JournalExporter.py`.

How this file connects to the whole pipeline:
1. `JournalAssistBot.py` creates `Scorer = JournalScorer()`.
2. After each answer, `JournalAssistBot.py` calls `Scorer.AddTurn(...)`.
3. `AddTurn(...)` returns one `TurnRecord` dictionary.
4. The turn record goes to the LLM, terminal output, and final DOCX export.
5. Whenever the app needs current totals, it calls `Scorer.CurrentScores()`.

Important Python syntax used here:
- A set like `{"good", "happy"}` stores unique lookup values.
- A dictionary like `{"stress": 7.0}` stores named values.
- `for Item in Items:` loops over values one by one.
- `if ... elif ... else ...` chooses one branch from multiple options.
- `return Value` sends a result back to the caller.
"""

# Import `re` because regular expressions help split free text into simple word tokens.
import re

# Import `Counter` because it quickly counts the most common emotion across the session.
from collections import Counter


# Store positive words that usually indicate a better emotional tone.
PositiveWords = {
    "good",
    "great",
    "nice",
    "happy",
    "calm",
    "fun",
    "better",
    "proud",
    "relaxed",
    "love",
    "pleasant",
    "grateful",
    "thankful",
    "awesome",
    "relieved",
    "excited",
    "confident",
    "satisfied",
    "peaceful",
    "enjoyed",
    "laughed",
    "hopeful",
    "passed",
    "supported",
    "helped",
}

# Store negative words that usually indicate difficulty, pressure, or lower mood.
NegativeWords = {
    "bad",
    "stress",
    "stressed",
    "tired",
    "upset",
    "angry",
    "sad",
    "frustrated",
    "worried",
    "fear",
    "scared",
    "anxious",
    "overwhelmed",
    "pressure",
    "lonely",
    "hurt",
    "difficult",
    "hard",
    "deadline",
    "deadlines",
    "exam",
    "exams",
    "quiz",
    "quizzes",
    "presentation",
    "presentations",
    "rushed",
    "panic",
    "panicked",
    "nervous",
    "exhausted",
    "drained",
    "overloaded",
    "burnout",
    "burned",
    "confused",
}

# Store words that usually suggest progress or productive activity.
ProductiveWords = {
    "productive",
    "finished",
    "done",
    "completed",
    "focused",
    "study",
    "studied",
    "worked",
    "progress",
    "improved",
    "organized",
    "achieved",
    "submitted",
    "prepared",
    "revised",
    "planned",
    "scheduled",
    "practiced",
    "cleaned",
    "emailed",
    "called",
    "attended",
    "resolved",
    "sent",
}

# Store words that usually suggest blocked or reduced productivity.
UnproductiveWords = {
    "lazy",
    "wasted",
    "procrastinated",
    "behind",
    "stuck",
    "distracted",
    "unfocused",
    "late",
    "avoid",
    "delayed",
    "missed",
    "forgot",
    "postponed",
    "failed",
    "blocked",
    "unmotivated",
}

# Store negation words so simple phrases like "not good" and "not bad" are handled better.
NegationWords = {
    "not",
    "no",
    "never",
    "dont",
    "don't",
    "didnt",
    "didn't",
    "isnt",
    "isn't",
    "cant",
    "can't",
}

IntensityWords = {
    "very",
    "really",
    "extremely",
    "so",
    "too",
    "super",
}

StressPhrases = {
    "due tomorrow": 2,
    "too much": 2,
    "barely slept": 2,
    "could not sleep": 2,
    "couldn't sleep": 2,
    "could not focus": 1,
    "couldn't focus": 1,
    "got distracted": 1,
    "fell behind": 2,
    "running late": 1,
}

PositivePhrases = {
    "went well": 2,
    "felt better": 1,
    "had fun": 1,
    "good news": 1,
    "felt proud": 2,
    "felt calm": 1,
}

ProductivePhrases = {
    "finished my work": 2,
    "submitted my assignment": 2,
    "turned in": 2,
    "made progress": 2,
    "got it done": 2,
    "planned ahead": 1,
}

UnproductivePhrases = {
    "putting things off": 2,
    "kept putting": 2,
    "could not focus": 1,
    "couldn't focus": 1,
    "got distracted": 1,
    "wasted time": 2,
}

ModeWordHints = {
    "study": {
        "negative": {"assignment", "assignments", "deadline", "exam", "exams", "quiz", "quizzes"},
        "productive": {"submitted", "studied", "revised", "prepared", "practiced", "attended"},
    },
    "work": {
        "negative": {"deadline", "meeting", "meetings", "client", "manager", "workload"},
        "productive": {"resolved", "emailed", "scheduled", "sent", "finished", "completed"},
    },
    "general": {
        "positive": {"family", "friend", "friends", "rested", "walked"},
        "productive": {"errand", "errands", "appointment", "cleaned", "cooked", "walked"},
    },
}

# Store simple Ekman-style profiles for every emotion label produced by the model.
EmotionProfiles = {
    "sad": {"stress": 7.0, "happiness": 2.0, "productivity": 4.0, "tone": "negative"},
    "disgust": {"stress": 7.5, "happiness": 1.5, "productivity": 3.5, "tone": "negative"},
    "anger": {"stress": 9.0, "happiness": 1.0, "productivity": 4.0, "tone": "negative"},
    "contempt": {"stress": 7.0, "happiness": 1.5, "productivity": 4.0, "tone": "negative"},
    "fear": {"stress": 9.0, "happiness": 1.0, "productivity": 3.0, "tone": "negative"},
    "happy": {"stress": 1.0, "happiness": 9.0, "productivity": 8.0, "tone": "positive"},
    "surprise": {"stress": 4.5, "happiness": 5.5, "productivity": 5.0, "tone": "positive"},
    "neutral": {"stress": 3.0, "happiness": 5.0, "productivity": 5.0, "tone": "neutral"},
}


# Define a helper function that keeps scores inside the 0 to 10 range.
def Clamp(Value):
    """
    Keep one numeric score between 0 and 10.

    Why this function exists:
    - Scores shown to the user should never go below 0.
    - Scores shown to the user should never go above 10.
    """

    # `min(10.0, Value)` prevents the value from going above 10.
    UpperLimited = min(10.0, Value)

    # `max(0.0, UpperLimited)` prevents the value from going below 0.
    LowerLimited = max(0.0, UpperLimited)

    # Return the safe score.
    return LowerLimited


# Define a helper function that safely averages a list of numbers.
def Average(Values):
    """
    Return the arithmetic average of a list.

    Why this function exists:
    - `sum(Values) / len(Values)` crashes if the list is empty.
    - This helper gives a safe `0.0` when there are no values.
    """

    # If the list is empty, return zero instead of dividing by zero.
    if not Values:
        return 0.0

    # Add all values and divide by how many values exist.
    return sum(Values) / len(Values)


# Define a helper function that converts answer text into lowercase words.
def Tokenize(Text):
    """
    Split free-form answer text into lowercase word tokens.

    Example:
    - Input:  "It was not bad."
    - Output: ["it", "was", "not", "bad"]
    """

    # Convert text to lowercase so "Good" and "good" are treated the same.
    LowerText = Text.lower()

    # Find all alphabetic word-like chunks, including contractions such as "don't".
    Tokens = re.findall(r"[a-zA-Z']+", LowerText)

    # Return the token list to the caller.
    return Tokens


def CountPhrases(Text, PhraseWeights):
    """
    Count weighted phrase matches in lowercase text.
    """

    Total = 0
    for Phrase, Weight in PhraseWeights.items():
        if Phrase in Text:
            Total += Weight
    return Total


def NormalizeMode(ReflectionMode):
    """
    Return a safe scoring mode key.
    """

    Mode = (ReflectionMode or "general").strip().lower()
    if Mode in {"student", "school", "study"}:
        return "study"
    if Mode in {"office", "office worker", "worker", "work"}:
        return "work"
    return "general"


# Define the scoring class used by the main application.
class JournalScorer:
    """
    Score one journaling session using simple Ekman-style rules.

    What this class stores:
    - `self.Records`: every scored answer turn in order.

    Why this class is useful:
    - The main app can call one object repeatedly.
    - The object remembers previous answers.
    - Current session scores can be calculated whenever needed.
    """

    # `__init__` is the constructor; Python calls it automatically when `JournalScorer()` is created.
    def __init__(self):
        """
        Create an empty scorer for a new journal session.
        """

        # Start with no recorded turns.
        self.Records = []

    # Define a method that returns the active scoring mode name.
    def ModeName(self):
        """
        Return the scoring mode name used in exports and metadata.
        """

        # Return a fixed label because this simplified version uses Ekman only.
        return "ekman"

    # Define a method that returns the profile for one emotion label.
    def GetProfile(self, Emotion):
        """
        Return the score profile for one detected emotion.

        Parameters:
        - `Emotion`: label such as `sad`, `happy`, or `neutral`.

        Return value:
        - A dictionary containing stress, happiness, productivity, and tone.
        """

        # If the emotion is known, return its profile.
        if Emotion in EmotionProfiles:
            return EmotionProfiles[Emotion]

        # If the emotion is unknown, return the safe neutral profile.
        return EmotionProfiles["neutral"]

    # Define the one text-analysis method used by `AddTurn(...)`.
    def GetTextSignal(self, AnswerText, ReflectionMode="general"):
        """
        Convert the user's answer text into simple text scores.

        What this function returns:
        - positive word count
        - negative word count
        - productive word count
        - unproductive word count
        - text tone
        - text-only stress score
        - text-only happiness score
        - text-only productivity score

        Why this function stays simple:
        - It is not trying to be a full natural-language model.
        - It only provides lightweight hints to balance the facial emotion signal.
        """

        # Convert the raw answer into lowercase word tokens.
        Tokens = Tokenize(AnswerText)
        LowerText = AnswerText.lower()
        Mode = NormalizeMode(ReflectionMode)

        # Start the positive word counter at zero.
        PositiveHits = 0

        # Start the negative word counter at zero.
        NegativeHits = 0

        # Start the productive word counter at zero.
        ProductiveHits = 0

        # Start the unproductive word counter at zero.
        UnproductiveHits = 0

        # Loop through every token and its numeric position.
        for Index, Word in enumerate(Tokens):

            # Read the two words before the current word.
            PreviousWords = Tokens[max(0, Index - 2):Index]

            # Decide whether a negation appears close before the current word.
            IsNegated = any(Item in NegationWords for Item in PreviousWords)
            IsIntense = any(Item in IntensityWords for Item in PreviousWords)
            HitWeight = 2 if IsIntense else 1

            # Check whether the word is positive.
            if Word in PositiveWords:

                # If a positive word is negated, count it as negative.
                if IsNegated:
                    NegativeHits += HitWeight

                # Otherwise count it as positive.
                else:
                    PositiveHits += HitWeight

            # Check whether the word is negative.
            if Word in NegativeWords:

                # If a negative word is negated, count it as positive.
                if IsNegated:
                    PositiveHits += HitWeight

                # Otherwise count it as negative.
                else:
                    NegativeHits += HitWeight

            # Check whether the word suggests productivity.
            if Word in ProductiveWords:

                # If a productivity word is negated, count it as unproductive.
                if IsNegated:
                    UnproductiveHits += HitWeight

                # Otherwise count it as productive.
                else:
                    ProductiveHits += HitWeight

            # Check whether the word suggests reduced productivity.
            if Word in UnproductiveWords:

                # If an unproductive word is negated, count it as productive.
                if IsNegated:
                    ProductiveHits += HitWeight

                # Otherwise count it as unproductive.
                else:
                    UnproductiveHits += HitWeight

        PositiveHits += CountPhrases(LowerText, PositivePhrases)
        NegativeHits += CountPhrases(LowerText, StressPhrases)
        ProductiveHits += CountPhrases(LowerText, ProductivePhrases)
        UnproductiveHits += CountPhrases(LowerText, UnproductivePhrases)

        ModeHints = ModeWordHints.get(Mode, {})
        PositiveHits += sum(1 for Word in Tokens if Word in ModeHints.get("positive", set()))
        NegativeHits += sum(1 for Word in Tokens if Word in ModeHints.get("negative", set()))
        ProductiveHits += sum(1 for Word in Tokens if Word in ModeHints.get("productive", set()))
        UnproductiveHits += sum(1 for Word in Tokens if Word in ModeHints.get("unproductive", set()))

        PositiveHits = min(PositiveHits, 5)
        NegativeHits = min(NegativeHits, 5)
        ProductiveHits = min(ProductiveHits, 5)
        UnproductiveHits = min(UnproductiveHits, 5)

        # Start text-only stress at a neutral midpoint.
        TextStress = 5.0

        # Increase stress for negative language.
        TextStress += NegativeHits * 1.4

        # Decrease stress slightly for positive language.
        TextStress -= PositiveHits * 0.8

        # Start text-only happiness at a neutral midpoint.
        TextHappiness = 5.0

        # Increase happiness for positive language.
        TextHappiness += PositiveHits * 1.5

        # Decrease happiness for negative language.
        TextHappiness -= NegativeHits * 1.4

        # Start text-only productivity at a neutral midpoint.
        TextProductivity = 5.0

        # Increase productivity for productive language.
        TextProductivity += ProductiveHits * 1.5

        # Decrease productivity for unproductive language.
        TextProductivity -= UnproductiveHits * 1.5

        # If positive hits are greater than negative hits, text tone is positive.
        if PositiveHits > NegativeHits:
            TextTone = "positive"

        # If negative hits are greater than positive hits, text tone is negative.
        elif NegativeHits > PositiveHits:
            TextTone = "negative"

        # Otherwise the text tone is neutral.
        else:
            TextTone = "neutral"

        # Return all text signals in one dictionary.
        return {
            "positivehits": PositiveHits,
            "negativehits": NegativeHits,
            "productivehits": ProductiveHits,
            "unproductivehits": UnproductiveHits,
            "texttone": TextTone,
            "textstress": Clamp(TextStress),
            "texthappiness": Clamp(TextHappiness),
            "textproductivity": Clamp(TextProductivity),
        }

    # Define the main method that scores one answer turn.
    def AddTurn(
        self,
        QuestionKey,
        QuestionText,
        AnswerText,
        EmotionSummary,
        AskedText=None,
        InputModality="text",
        ReflectionMode="general",
    ):
        """
        Score one answer turn and store it.

        Parameters:
        - `QuestionKey`: short domain name such as `workstudy`.
        - `QuestionText`: original base question.
        - `AnswerText`: typed or spoken answer converted to text.
        - `EmotionSummary`: facial emotion summary from `EmotionTracker.CaptureEnd()`.
        - `AskedText`: exact question text shown to the user.
        - `InputModality`: `text` or `voice`.

        Step-by-step logic:
        1. Read the dominant emotion and confidence from `EmotionSummary`.
        2. Get the Ekman profile for that emotion.
        3. Get simple text signals from the answer.
        4. Blend face emotion scores with text scores.
        5. Detect a simple mismatch if text tone and facial tone disagree.
        6. Store and return one record dictionary.
        """

        # Read the dominant emotion label from the tracker summary.
        DominantEmotion = EmotionSummary.get("dominantemotion", "neutral")

        # Read the average model confidence and convert it to a float.
        Confidence = float(EmotionSummary.get("avgconfidence", 0.0))

        # Read how many emotion samples were captured during the answer.
        SampleCount = int(EmotionSummary.get("samplecount", 0))

        # Read how many seconds the capture window lasted.
        DurationSec = float(EmotionSummary.get("durationsec", 0.0))

        # Read whether the tracker failed to collect a usable face signal.
        NoSignal = bool(EmotionSummary.get("nosignal", False))

        # Copy the label distribution for debugging and export.
        LabelDistribution = dict(EmotionSummary.get("labeldistribution", {}))

        # Get the built-in Ekman profile for the detected emotion.
        Profile = self.GetProfile(DominantEmotion)

        # Read the emotion tone from the profile.
        EmotionTone = Profile["tone"]

        # Build simple text-based signals from the user's answer.
        TextSignal = self.GetTextSignal(AnswerText, ReflectionMode)

        # If there is no face signal, mostly trust the answer text.
        if NoSignal:
            EmotionWeight = 0.20

        # Otherwise trust the face signal according to confidence, but keep it bounded.
        else:
            EmotionWeight = max(0.25, min(0.60, Confidence))

        # The remaining weight belongs to the text signal.
        TextWeight = 1.0 - EmotionWeight

        # Blend facial-emotion stress with text-based stress.
        StressScore = Clamp(
            EmotionWeight * Profile["stress"] + TextWeight * TextSignal["textstress"]
        )

        # Blend facial-emotion happiness with text-based happiness.
        HappinessScore = Clamp(
            EmotionWeight * Profile["happiness"] + TextWeight * TextSignal["texthappiness"]
        )

        # Blend facial-emotion productivity with text-based productivity.
        ProductivityScore = Clamp(
            EmotionWeight * Profile["productivity"] + TextWeight * TextSignal["textproductivity"]
        )

        # Convert the three dimensions into one overall score for this answer.
        OverallTurnScore = Clamp(
            (HappinessScore + ProductivityScore + (10.0 - StressScore)) / 3.0
        )

        # Start with no mismatch.
        MismatchNote = "none"

        # Only consider mismatch when the face signal exists and confidence is reasonably strong.
        WordCount = len(Tokenize(AnswerText))
        StrongTextTone = abs(TextSignal["positivehits"] - TextSignal["negativehits"]) >= 2

        if not NoSignal and Confidence >= 0.70 and WordCount >= 4 and StrongTextTone:

            # Positive text but negative face emotion is a possible mismatch.
            if TextSignal["texttone"] == "positive" and EmotionTone == "negative":
                MismatchNote = "answer sounds positive, but facial emotion looked negative"

            # Negative text but positive face emotion is also a possible mismatch.
            elif TextSignal["texttone"] == "negative" and EmotionTone == "positive":
                MismatchNote = "answer sounds negative, but facial emotion looked more positive"

        # Build the final record dictionary expected by the rest of the app.
        Record = {
            "scoremode": "ekman",
            "questionkey": QuestionKey,
            "questiontext": QuestionText,
            "askedtext": AskedText or QuestionText,
            "inputmodality": InputModality,
            "reflectionmode": NormalizeMode(ReflectionMode),
            "answertext": AnswerText,
            "dominantemotion": DominantEmotion,
            "emotiontone": EmotionTone,
            "texttone": TextSignal["texttone"],
            "confidence": round(Confidence, 4),
            "samplecount": SampleCount,
            "durationsec": round(DurationSec, 2),
            "labeldistribution": LabelDistribution,
            "nosignal": NoSignal,
            "positivehits": TextSignal["positivehits"],
            "negativehits": TextSignal["negativehits"],
            "productivehits": TextSignal["productivehits"],
            "unproductivehits": TextSignal["unproductivehits"],
            "stressscore": round(StressScore, 2),
            "happinessscore": round(HappinessScore, 2),
            "productivityscore": round(ProductivityScore, 2),
            "overallturnscore": round(OverallTurnScore, 2),
            "mismatchnote": MismatchNote,
        }

        # Add the record to the session memory.
        self.Records.append(Record)

        # Return the record so the main app can print it, send it to the LLM, and export it.
        return Record

    # Define the method that calculates running session-level scores.
    def CurrentScores(self):
        """
        Return current session scores using all stored turns.

        What this function returns:
        - average stress
        - average happiness
        - average productivity
        - overall day score
        - dominant emotion
        - mismatch count
        - turn count
        """

        # If there are no answers yet, return safe empty values.
        if not self.Records:
            return {
                "stress": 0.0,
                "happiness": 0.0,
                "productivity": 0.0,
                "overallday": 0.0,
                "dominantemotion": "neutral",
                "mismatchcount": 0,
                "turncount": 0,
            }

        # Collect all turn stress scores.
        StressValues = [Row["stressscore"] for Row in self.Records]

        # Collect all turn happiness scores.
        HappinessValues = [Row["happinessscore"] for Row in self.Records]

        # Collect all turn productivity scores.
        ProductivityValues = [Row["productivityscore"] for Row in self.Records]

        # Collect all dominant emotion labels.
        EmotionValues = [Row["dominantemotion"] for Row in self.Records]

        # Count how many turns produced a mismatch note.
        MismatchCount = sum(1 for Row in self.Records if Row["mismatchnote"] != "none")

        # Average the stress values.
        Stress = Average(StressValues)

        # Average the happiness values.
        Happiness = Average(HappinessValues)

        # Average the productivity values.
        Productivity = Average(ProductivityValues)

        # Calculate one overall day score where lower stress improves the result.
        OverallDay = Clamp((Happiness + Productivity + (10.0 - Stress)) / 3.0)

        # Find the most common emotion label in the session.
        DominantEmotion = Counter(EmotionValues).most_common(1)[0][0]

        # Return the final session score dictionary.
        return {
            "stress": round(Stress, 2),
            "happiness": round(Happiness, 2),
            "productivity": round(Productivity, 2),
            "overallday": round(OverallDay, 2),
            "dominantemotion": DominantEmotion,
            "mismatchcount": MismatchCount,
            "turncount": len(self.Records),
        }
