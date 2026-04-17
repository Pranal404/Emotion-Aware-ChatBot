"""
Scoring layer for the emotion-aware journaling assistant.

Step-by-step role of this file:
1. Receive one user answer and its emotion summary from `JournalAssistBot.py`.
2. Convert the answer text into simple sentiment/productivity hints.
3. Convert facial emotion labels into emotion theory values.
4. Compute turn-level signals: stress, happiness, productivity, valence, arousal, and intensity.
5. Detect simple mismatch cases between text sentiment and facial emotion.
6. Store every turn record.
7. Aggregate all turns into final session scores.

Why this file exists:
- Raw emotion labels like `sad` or `anger` are not enough for the final journal.
- The project needs interpretable scores such as stress, happiness, productivity, and emotional balance.
- Separating scoring lets us switch between emotion theories without changing the main app.

Two scoring modes:
- RussellScorer: uses valence/arousal dimensional emotion space.
- EkmanScorer: uses discrete basic emotion profiles.

How it connects to the pipeline:
- `EmotionTracker.py` returns the emotion summary.
- `JournalAssistBot.py` passes answer text + emotion summary into `JournalScorer.Addturn(...)`.
- `JournalScorer` delegates to either Russell or Ekman scoring.
- `LLMClient.py` receives the resulting turn record and score snapshot.
"""

# Import os so we can read SCOREMODE from env.
import os
# Import re for simple tokenization.
import re
# Import Counter for dominant emotion voting.
from collections import Counter
from config import Config


def Clamp01(value):
    """
    Clamp a number into the 0..1 range.

    Why:
    - Internal score signals should not go below 0 or above 1.
    - Later we multiply these values by 10 for user-facing scores.
    """

    # Return the value after forcing it between 0.0 and 1.0.
    return max(0.0, min(1.0, value))


def Clamp11(value):
    """
    Clamp a number into the -1..1 range.

    Why:
    - Valence uses negative to positive emotion direction.
    - Keeping it bounded avoids extreme values from small word-count heuristics.
    """

    # Return the value after forcing it between -1.0 and 1.0.
    return max(-1.0, min(1.0, value))


def Tokenize(text):
    """
    Convert user answer text into lowercase word tokens.

    Why:
    - The simple word-based scoring needs comparable lowercase words.
    - Punctuation should not block matching words like `happy` or `stressed`.
    """

    # Use a regular expression to keep alphabetic words and apostrophes.
    return re.findall(r"[a-zA-Z']+", text.lower())


# Shared positive words for simple sentiment hints.
POSITIVEWORDS = {
    "good", "great", "nice", "happy", "calm", "fun", "enjoyed", "positive",
    "better", "proud", "relaxed", "fine", "okay", "ok", "love", "pleasant",
    "grateful", "thankful", "awesome",
}

# Shared negative words for simple sentiment hints.
NEGATIVEWORDS = {
    "bad", "stress", "stressed", "tired", "upset", "angry", "sad", "frustrated",
    "annoyed", "worried", "fear", "scared", "anxious", "overwhelmed", "pressure",
    "exhausted", "drained", "hurt", "lonely",
}

# Shared productive words for productivity hints.
PRODUCTIVEWORDS = {
    "productive", "finished", "done", "completed", "focused", "study", "worked",
    "progress", "improved", "organized", "efficient", "prepared", "achieved",
}

# Shared unproductive words for productivity hints.
UNPRODUCTIVEWORDS = {
    "lazy", "wasted", "procrastinated", "behind", "stuck", "distracted",
    "unfocused", "late", "nothing", "avoid", "delayed", "missed",
}

# Words that can flip meaning in the small token window before a word.
NEGATIONS = {
    "not", "no", "never", "hardly", "barely", "dont", "don't", "didnt", "didn't",
    "isnt", "isn't", "wasnt", "wasn't", "cant", "can't", "couldnt", "couldn't",
}


def Signedwordscore(tokens, positivewords, negativewords):
    """
    Score answer text from negative to positive.

    Parameters:
    - tokens: lowercase word list from `Tokenize`.
    - positivewords: set of words treated as positive.
    - negativewords: set of words treated as negative.

    Why:
    - The model uses facial emotion, but the user's words also matter.
    - Negation handling lets phrases like `not good` become negative.

    How:
    - Positive words add score.
    - Negative words subtract score.
    - A negation within the previous two tokens flips the sign.
    """

    # Start with neutral text sentiment.
    score = 0.0

    # Loop through each token with its index so we can inspect nearby previous words.
    for i, word in enumerate(tokens):
        # Check whether a negation word appears within the two words before this token.
        negated = any(tokens[j] in NEGATIONS for j in range(max(0, i - 2), i))

        # If this is a positive word, add positive score unless it was negated.
        if word in positivewords:
            score += -1.0 if negated else 1.0
        # If this is a negative word, add negative score unless it was negated.
        elif word in negativewords:
            score += 1.0 if negated else -1.0

    # Divide by 4 to keep typical short answers inside a stable range, then clamp.
    return Clamp11(score / 4.0)


def Productivitytextscore(tokens):
    """
    Score answer text for productivity hints.

    Why:
    - Productivity is one of the final project scores.
    - Facial emotion alone cannot tell whether the user completed tasks.

    How:
    - Productive words increase the score.
    - Unproductive words decrease the score.
    - Nearby negation flips meaning.
    """

    # Start from neutral productivity language.
    score = 0.0

    # Loop through each token so productivity and negation can be checked.
    for i, word in enumerate(tokens):
        # Check for a negation in the previous two tokens.
        negated = any(tokens[j] in NEGATIONS for j in range(max(0, i - 2), i))

        # Productive words normally add score, unless negated.
        if word in PRODUCTIVEWORDS:
            score += -1.0 if negated else 1.0
        # Unproductive words normally subtract score, unless negated.
        elif word in UNPRODUCTIVEWORDS:
            score += 1.0 if negated else -1.0

    # Normalize and clamp to -1..1.
    return Clamp11(score / 4.0)


# Base class shared by Russell and Ekman scorers.
# It keeps the records list and some common helpers.
class BaseScorer:
    """
    Shared base class for scoring modes.

    What this class provides:
    - A list of all turn records.
    - Common mismatch detection.
    - Common turn-record dictionary construction.
    - Common final score aggregation.

    Why:
    - Russell and Ekman differ in how they compute turn signals.
    - They still need the same output shape so the rest of the app stays stable.
    """

    def __init__(self):
        """
        Initialize the shared list of records.

        Why:
        - Every scoring backend needs to remember all turns for final aggregation.
        """

        # This list stores every turn record collected during the session.
        self.records = []

    def Buildmismatch(self, textvalence, emotionvalence, confidence, nosignal):
        """
        Detect a simple mismatch between what the user says and what the face suggests.

        Why:
        - The project idea includes highlighting cases like saying "I'm fine" while looking frustrated.
        - This is intentionally conservative and only triggers when confidence is reasonable.
        """

        # Only detect mismatches when there is a facial signal and confidence is high enough.
        if not nosignal and confidence >= 0.55:
            # Positive text but negative facial valence is a possible mismatch.
            if textvalence >= 0.35 and emotionvalence <= -0.35:
                return "answer sounds positive, but facial emotion looked negative"

            # Negative text but positive facial valence is also a possible mismatch.
            if textvalence <= -0.35 and emotionvalence >= 0.35:
                return "answer sounds negative, but facial emotion looked more positive"

        # Return `none` when no mismatch rule is triggered.
        return "none"

    def Buildrecord(
        self,
        scoremode,
        questionkey,
        questiontext,
        askedtext,
        inputmodality,
        answertext,
        dominantemotion,
        confidence,
        samplecount,
        durationsec,
        labeldistribution,
        nosignal,
        textvalence,
        emotionvalence,
        valence,
        arousal,
        emotionintensity,
        stresssignal,
        happinesssignal,
        productivitysignal,
        mismatchnote,
    ):
        """
        Build the standard dictionary for one journal turn.

        Why:
        - `LLMClient`, `JournalExporter`, and the main app expect the same keys.
        - Keeping this in one method prevents Russell/Ekman output drift.
        """

        # Return one complete turn record with rounded numeric values for readability.
        return {
            "scoremode": scoremode,
            "questionkey": questionkey,
            "questiontext": questiontext,
            "askedtext": askedtext or questiontext,
            "inputmodality": inputmodality,
            "answertext": answertext,
            "dominantemotion": dominantemotion,
            "confidence": round(confidence, 4),
            "samplecount": samplecount,
            "durationsec": round(durationsec, 2),
            "labeldistribution": labeldistribution,
            "nosignal": nosignal,
            "textvalence": round(textvalence, 4),
            "emotionvalence": round(emotionvalence, 4),
            "valence": round(valence, 4),
            "arousal": round(arousal, 4),
            "emotionintensity": round(emotionintensity, 4),
            "stresssignal": round(stresssignal, 4),
            "happinesssignal": round(happinesssignal, 4),
            "productivitysignal": round(productivitysignal, 4),
            "mismatchnote": mismatchnote,
        }

    def Buildfinalscores(self):
        """
        Aggregate all recorded turns into final session-level scores.

        Why:
        - The final journal needs overall stress, happiness, productivity, balance, and day score.

        How:
        - Average turn-level stress/happiness/productivity signals.
        - Compute emotional balance from arousal, absolute valence, and mismatch penalty.
        - Compute overall day from happiness, productivity, and inverse stress.
        """

        # If no records exist, return a safe neutral/zero summary.
        if not self.records:
            return {
                "stress": 0.0,
                "happiness": 0.0,
                "productivity": 0.0,
                "emotionalbalance": 0.0,
                "overallday": 0.0,
                "dominantemotion": "neutral",
                "mismatchcount": 0,
            }

        # Start accumulators for average stress.
        stresssum = 0.0
        # Start accumulators for average happiness.
        happinesssum = 0.0
        # Start accumulators for average productivity.
        productivitysum = 0.0

        # Count how many mismatch notes occurred.
        mismatchcount = 0
        # Store arousal values for balance scoring.
        arousalvalues = []
        # Store absolute valence magnitudes for balance scoring.
        absvalencevalues = []
        # Store emotions so we can pick the dominant session emotion.
        emotions = []

        # Loop through every turn record collected so far.
        for row in self.records:
            stresssum += row["stresssignal"]
            happinesssum += row["happinesssignal"]
            productivitysum += row["productivitysignal"]

            if row["mismatchnote"] != "none":
                mismatchcount += 1

            arousalvalues.append(row["arousal"])
            absvalencevalues.append(abs(row["valence"]))
            emotions.append(row["dominantemotion"])

        # Convert average 0..1 stress signal into a 0..10 score.
        stress = (stresssum / len(self.records)) * 10.0
        # Convert average 0..1 happiness signal into a 0..10 score.
        happiness = (happinesssum / len(self.records)) * 10.0
        # Convert average 0..1 productivity signal into a 0..10 score.
        productivity = (productivitysum / len(self.records)) * 10.0

        # Average arousal over all turns.
        avgarousal = sum(arousalvalues) / len(arousalvalues)
        # Average emotional valence magnitude over all turns.
        avgabsvalence = sum(absvalencevalues) / len(absvalencevalues)

        # Limit mismatch penalty so it cannot dominate the emotional balance score.
        mismatchpenalty = min(0.35, 0.10 * mismatchcount)

        emotionalbalance = Clamp01(
            1.0 - (0.45 * avgabsvalence + 0.35 * avgarousal + mismatchpenalty)
        ) * 10.0

        overallday = Clamp01(
            0.40 * (happiness / 10.0)
            + 0.35 * (productivity / 10.0)
            + 0.25 * ((10.0 - stress) / 10.0)
        ) * 10.0

        # Pick the most frequent dominant emotion across all turns.
        dominantemotion = Counter(emotions).most_common(1)[0][0]

        return {
            "stress": round(stress, 2),
            "happiness": round(happiness, 2),
            "productivity": round(productivity, 2),
            "emotionalbalance": round(emotionalbalance, 2),
            "overallday": round(overallday, 2),
            "dominantemotion": dominantemotion,
            "mismatchcount": mismatchcount,
        }


# Russell scorer uses a dimensional emotion space:
# valence and arousal.
class RussellScorer(BaseScorer):
    """
    Scoring backend based on Russell's circumplex model.

    What Russell gives us:
    - Valence: negative to positive feeling direction.
    - Arousal: calm to activated feeling energy.

    Why useful:
    - Stress and emotional balance are easier to estimate from valence/arousal than labels alone.
    """

    def __init__(self):
        """
        Initialize Russell scoring and emotion-to-valence/arousal mapping.
        """

        # Initialize shared `records` list from BaseScorer.
        super().__init__()

        # Map each emotion label into valence and arousal.
        self.emotionmap = {
            "sad": (-0.80, 0.30),
            "disgust": (-0.70, 0.60),
            "anger": (-0.90, 0.85),
            "contempt": (-0.60, 0.50),
            "fear": (-0.90, 0.90),
            "happy": (0.90, 0.65),
            "surprise": (0.10, 0.85),
            "neutral": (0.00, 0.20),
        }

    def Addturn(
        self,
        questionkey,
        questiontext,
        answertext,
        emotionsummary,
        askedtext=None,
        inputmodality="text",
    ):
        """
        Add one answer turn and compute Russell-style scores.

        Why:
        - Each user answer needs one turn record containing text, emotion, and score signals.

        How:
        - Read the emotion summary.
        - Score the answer text.
        - Blend text valence and facial valence based on signal quality.
        - Compute stress, happiness, productivity, and mismatch.
        """

        # Read dominant emotion from the emotion summary.
        dominantemotion = emotionsummary["dominantemotion"]
        confidence = float(emotionsummary["avgconfidence"])
        samplecount = int(emotionsummary.get("samplecount", 0))
        durationsec = float(emotionsummary.get("durationsec", 0.0))
        nosignal = bool(emotionsummary.get("nosignal", False))
        labeldistribution = dict(emotionsummary.get("labeldistribution", {}))

        # Convert emotion label into Russell valence/arousal values.
        emotionvalence, emotionarousal = self.emotionmap.get(
            dominantemotion, (0.0, 0.2)
        )

        # Tokenize answer text for simple word-based scoring.
        tokens = Tokenize(answertext)
        textvalence = Signedwordscore(tokens, POSITIVEWORDS, NEGATIVEWORDS)
        textproductivity = Productivitytextscore(tokens)

        # Start signal quality at zero and raise it if the face signal is usable.
        signalquality = 0.0
        if not nosignal:
            signalquality = Clamp01(
                0.55 * confidence + 0.45 * min(samplecount / 12.0, 1.0)
            )

        # Decide how much facial emotion should influence blended valence.
        emotionweight = 0.15 if nosignal else (0.25 + 0.55 * signalquality)
        emotionweight = Clamp01(emotionweight)

        # Blend text valence and facial emotion valence.
        valence = (1.0 - emotionweight) * textvalence + emotionweight * emotionvalence
        arousal = emotionarousal if not nosignal else 0.20

        negativehint = max(0.0, -textvalence)
        positivehint = max(0.0, textvalence)
        productivityhint = max(0.0, textproductivity)

        stresssignal = Clamp01(
            0.45 * max(0.0, -valence)
            + 0.25 * arousal
            + 0.30 * negativehint
        )

        happinesssignal = Clamp01(
            0.55 * max(0.0, valence)
            + 0.25 * positivehint
            + 0.20 * (1.0 - negativehint)
        )

        productivitysignal = Clamp01(
            0.55 * (0.5 + 0.5 * textproductivity)
            + 0.20 * productivityhint
            + 0.15 * max(0.0, valence)
            + 0.10 * (1.0 - negativehint)
        )

        emotionintensity = Clamp01(
            0.5 * abs(emotionvalence) + 0.5 * arousal
        ) * (1.0 if nosignal else max(0.6, confidence))

        mismatchnote = self.Buildmismatch(
            textvalence, emotionvalence, confidence, nosignal
        )

        # Build a standard turn record for the rest of the app.
        record = self.Buildrecord(
            "russell",
            questionkey,
            questiontext,
            askedtext,
            inputmodality,
            answertext,
            dominantemotion,
            confidence,
            samplecount,
            durationsec,
            labeldistribution,
            nosignal,
            textvalence,
            emotionvalence,
            valence,
            arousal,
            emotionintensity,
            stresssignal,
            happinesssignal,
            productivitysignal,
            mismatchnote,
        )

        # Store this turn so final scores can aggregate it later.
        self.records.append(record)
        # Return this turn record to the main app.
        return record

    def Currentscores(self):
        """Return current aggregate scores for all records collected so far."""

        return self.Buildfinalscores()


# Ekman scorer uses discrete basic emotions more directly.
class EkmanScorer(BaseScorer):
    """
    Scoring backend based on Ekman's discrete basic emotions.

    What Ekman mode does:
    - Treats emotion labels as categories.
    - Uses a profile for each emotion label.
    - Still outputs valence/arousal-like fields so the rest of the app stays compatible.
    """

    def __init__(self):
        """
        Initialize Ekman scoring and emotion category profiles.
        """

        # Initialize shared `records` list from BaseScorer.
        super().__init__()

        # These mappings represent categorical emotion theory.
        # We still store valence/arousal-style fields so the rest of the app stays uniform.
        self.profilemap = {
            "sad": {"stress": 0.65, "happy": 0.10, "productivity": 0.30, "valence": -0.75, "arousal": 0.30},
            "disgust": {"stress": 0.70, "happy": 0.05, "productivity": 0.25, "valence": -0.70, "arousal": 0.60},
            "anger": {"stress": 0.90, "happy": 0.05, "productivity": 0.35, "valence": -0.90, "arousal": 0.85},
            "contempt": {"stress": 0.65, "happy": 0.05, "productivity": 0.30, "valence": -0.60, "arousal": 0.50},
            "fear": {"stress": 0.95, "happy": 0.05, "productivity": 0.20, "valence": -0.90, "arousal": 0.90},
            "happy": {"stress": 0.05, "happy": 0.95, "productivity": 0.75, "valence": 0.90, "arousal": 0.65},
            "surprise": {"stress": 0.35, "happy": 0.45, "productivity": 0.45, "valence": 0.10, "arousal": 0.85},
            "neutral": {"stress": 0.20, "happy": 0.35, "productivity": 0.50, "valence": 0.00, "arousal": 0.20},
        }

    def Addturn(
        self,
        questionkey,
        questiontext,
        answertext,
        emotionsummary,
        askedtext=None,
        inputmodality="text",
    ):
        """
        Add one answer turn and compute Ekman-style scores.

        Why:
        - This lets the project compare dimensional scoring against category scoring.

        How:
        - Use the detected emotion's fixed profile.
        - Mix profile values with simple text sentiment/productivity hints.
        - Build the same record shape used by Russell mode.
        """

        # Read dominant emotion from the emotion summary.
        dominantemotion = emotionsummary["dominantemotion"]
        confidence = float(emotionsummary["avgconfidence"])
        samplecount = int(emotionsummary.get("samplecount", 0))
        durationsec = float(emotionsummary.get("durationsec", 0.0))
        nosignal = bool(emotionsummary.get("nosignal", False))
        labeldistribution = dict(emotionsummary.get("labeldistribution", {}))

        # Look up the category profile for the detected emotion.
        profile = self.profilemap.get(
            dominantemotion,
            {"stress": 0.2, "happy": 0.3, "productivity": 0.5, "valence": 0.0, "arousal": 0.2},
        )

        # Tokenize answer text for word-level hints.
        tokens = Tokenize(answertext)
        textvalence = Signedwordscore(tokens, POSITIVEWORDS, NEGATIVEWORDS)
        textproductivity = Productivitytextscore(tokens)

        emotionvalence = profile["valence"]
        emotionarousal = profile["arousal"]

        valence = 0.55 * emotionvalence + 0.45 * textvalence
        arousal = emotionarousal if not nosignal else 0.20

        baseproductivity = profile["productivity"]
        textproductivityscaled = 0.5 + 0.5 * textproductivity

        stresssignal = Clamp01(
            0.65 * profile["stress"] + 0.20 * max(0.0, -textvalence) + 0.15 * arousal
        )

        happinesssignal = Clamp01(
            0.65 * profile["happy"] + 0.25 * max(0.0, textvalence) + 0.10 * (1.0 - max(0.0, -textvalence))
        )

        productivitysignal = Clamp01(
            0.55 * baseproductivity + 0.35 * textproductivityscaled + 0.10 * max(0.0, textvalence)
        )

        emotionintensity = Clamp01(
            0.5 * abs(emotionvalence) + 0.5 * arousal
        ) * (1.0 if nosignal else max(0.6, confidence))

        mismatchnote = self.Buildmismatch(
            textvalence, emotionvalence, confidence, nosignal
        )

        # Build a standard turn record.
        record = self.Buildrecord(
            "ekman",
            questionkey,
            questiontext,
            askedtext,
            inputmodality,
            answertext,
            dominantemotion,
            confidence,
            samplecount,
            durationsec,
            labeldistribution,
            nosignal,
            textvalence,
            emotionvalence,
            valence,
            arousal,
            emotionintensity,
            stresssignal,
            happinesssignal,
            productivitysignal,
            mismatchnote,
        )

        # Save the record for final aggregation.
        self.records.append(record)
        # Return the record to the main app.
        return record

    def Currentscores(self):
        """Return current aggregate scores for all records collected so far."""

        return self.Buildfinalscores()


# Wrapper class that picks Russell or Ekman based on env.
class JournalScorer:
    """
    Wrapper that selects the active scoring backend.

    Why:
    - The main app should not need to know whether Russell or Ekman scoring is active.
    - Switching scoring modes should only require changing `config.yml`.
    """

    def __init__(self):
        """
        Read scoring mode from config and create the selected backend.
        """

        # Create Config so we can read `scoring.mode`.
        config = Config()
        # Read scoring mode and normalize to lowercase.
        self.scoremode = str(config.Get("scoring.mode", "russell")).lower()

        # If config says `ekman`, use the Ekman scorer.
        if self.scoremode == "ekman":
            self.backend = EkmanScorer()
        # Otherwise default safely to Russell scoring.
        else:
            self.scoremode = "russell"
            self.backend = RussellScorer()

    def Scoremode(self):
        """Return the active scoring mode name."""

        return self.scoremode

    def Addturn(
        self,
        questionkey,
        questiontext,
        answertext,
        emotionsummary,
        askedtext=None,
        inputmodality="text",
    ):
        """
        Add a turn using whichever backend is currently selected.

        Why:
        - `JournalAssistBot.py` can call the same method regardless of scoring mode.
        """

        # Forward all values to the selected scoring backend.
        return self.backend.Addturn(
            questionkey=questionkey,
            questiontext=questiontext,
            answertext=answertext,
            emotionsummary=emotionsummary,
            askedtext=askedtext,
            inputmodality=inputmodality,
        )

    def Currentscores(self):
        """Return aggregate scores from the selected backend."""

        return self.backend.Currentscores()
