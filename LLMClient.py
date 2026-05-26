"""
Simple OpenRouter text client for the emotion-aware journaling assistant.

What this file does:
1. It reads the OpenRouter API key from `.env`.
2. It reads the selected OpenRouter text model from `config.yml`.
3. It sends normal chat-completion requests to OpenRouter.
4. It builds one assistant reply after each journal answer.
5. It builds one local rule-based follow-up question when the app needs more detail.
6. It builds the final reflective journal summary at the end of the session.
7. It uses local fallback text when the API key, internet, credits, or model name fail.

Why this file is now simpler:
- The old version had separate fallback functions for every LLM task.
- This version keeps fallback text directly inside the method that needs it.
- This makes the control flow easier to read: build prompt, call API, use fallback if needed.

How this file connects to the whole pipeline:
1. `JournalAssistBot.py` creates `Llm = LLMClient()`.
2. After each answer, `JournalAssistBot.py` calls `Llm.BuildTurnReply(...)`.
3. If one follow-up is needed, `JournalAssistBot.py` calls `Llm.BuildFollowUpQuestion(...)`.
4. At the end, `JournalAssistBot.py` calls `Llm.BuildFinalSummary(...)`.
5. This file returns plain text only; it does not control the webcam, voice, scoring, or exports.

Important Python syntax used here:
- `class LLMClient:` creates an object blueprint.
- `def Name(...):` creates a function or class method.
- `self` means the current object.
- A dictionary like `{"role": "user", "content": "hello"}` stores named values.
- A list like `[MessageOne, MessageTwo]` stores ordered values.
- `try ... except ...` lets the app continue when the API request fails.
- `return Value` sends a value back to the caller.
"""

# Import `requests` because OpenRouter is called through an HTTPS web request.
import requests

# Import `load_dotenv` because API keys are stored privately in `.env`.
from dotenv import load_dotenv

# Import `Config` because model names and secrets should not be hard-coded in this file.
from config import Config
from ConversationFlow import BuildEmotionPattern, ModeFocus


# Load `.env` as soon as this file is imported, so secrets are available before the class is used.
load_dotenv()


# Define the class that handles all text-LLM communication.
class LLMClient:
    """
    Small OpenRouter client used by the main app.

    What the object stores:
    - `self.ApiKey`: the private OpenRouter API key.
    - `self.ChatModelName`: the model used for live journal prompts.
    - `self.SummaryModelName`: the model used for final journal generation.
    - `self.BaseUrl`: the OpenRouter endpoint for chat completions.

    Why this class exists:
    - The main app should not contain HTTP request code.
    - Prompt building should stay in one place.
    - API failure handling should stay in one place.
    """

    # `__init__` is the constructor; Python runs it automatically when `LLMClient()` is created.
    def __init__(self, ModelName=None, ChatModelName=None, SummaryModelName=None):
        """
        Create the LLM client and read configuration.

        Parameters:
        - `ModelName`: optional direct model override for both chat and summary.
        - `ChatModelName`: optional direct model override for live prompts.
        - `SummaryModelName`: optional direct model override for final summaries.

        How this function works:
        1. Create a `Config` object.
        2. Read the API key from environment variables.
        3. Read the model name from config unless the caller passed one.
        4. Store the fixed OpenRouter chat endpoint.
        """

        # Create the config reader object.
        ConfigObject = Config()

        # Read the API key using the compact environment variable name first.
        FirstKey = ConfigObject.Secret("OPENROUTERAPIKEY")

        # Read the API key using the underscore environment variable name as a backup.
        SecondKey = ConfigObject.Secret("OPENROUTER_API_KEY")

        # Store whichever API key was found first.
        self.ApiKey = FirstKey or SecondKey

        # Keep the older single-model setting as a fallback so existing configs still work.
        LegacyModelName = ModelName or ConfigObject.Get(
            "openrouter.textmodel",
            "openai/gpt-4.1-mini",
        )

        # Live prompts should be fast and cheap; final summaries can use a stronger model.
        self.ChatModelName = ChatModelName or ConfigObject.Get(
            "openrouter.chatmodel",
            LegacyModelName,
        )
        self.SummaryModelName = SummaryModelName or ConfigObject.Get(
            "openrouter.summarymodel",
            LegacyModelName,
        )

        # Preserve the old attribute for metadata and legacy terminal code.
        self.ModelName = self.SummaryModelName

        # Store the OpenRouter chat-completions URL.
        self.BaseUrl = "https://openrouter.ai/api/v1/chat/completions"

    # Define the one low-level API method used by the rest of this file.
    def Chat(self, Messages, Temperature=0.5, ModelName=None):
        """
        Send messages to OpenRouter and return the assistant text.

        Parameters:
        - `Messages`: a list of chat messages.
        - `Temperature`: how creative the model should be.
        - `ModelName`: optional model override for this call.

        Return value:
        - A string if the API succeeds.
        - `None` if the API fails.

        Why this function is separate:
        - `BuildTurnReply(...)` and `BuildFinalSummary(...)` both need the same API logic.
        - Keeping the HTTP call here avoids repeating request code.
        """

        # If there is no key, the app cannot call OpenRouter.
        if not self.ApiKey:

            # Print a clear message for the user.
            print("OpenRouter API key not found.")

            # Return `None` so the caller can use local fallback text.
            return None

        # Use `try` so network, payment, or model errors do not crash the whole journal app.
        try:

            # Build the HTTP headers required by OpenRouter.
            Headers = {
                "Authorization": f"Bearer {self.ApiKey}",
                "Content-Type": "application/json",
            }

            # Build the JSON body expected by the chat-completions endpoint.
            Payload = {
                "model": ModelName or self.ChatModelName,
                "messages": Messages,
                "temperature": Temperature,
            }

            # Send the POST request to OpenRouter.
            Response = requests.post(
                self.BaseUrl,
                headers=Headers,
                json=Payload,
                timeout=90,
            )

            # Convert HTTP error responses like 402 or 404 into Python exceptions.
            Response.raise_for_status()

            # Parse the JSON response body into a Python dictionary.
            Data = Response.json()

            # Read the first assistant message from the OpenRouter response.
            Text = Data["choices"][0]["message"]["content"]

            # Remove leading and trailing whitespace before returning the text.
            return Text.strip()

        # Catch any exception produced by the request, JSON parsing, or response shape.
        except Exception as Error:

            # Print the failure reason so the user can diagnose API key, credit, or model issues.
            print(f"OpenRouter text call failed: {Error}")

            # Return `None` so the caller can continue with deterministic fallback text.
            return None

    # Define the method that creates one assistant reply after one user answer.
    def BuildTurnReply(self, TurnRecord, ScoreSnapshot):
        """
        Build one assistant reply for one journal turn.

        Parameters:
        - `TurnRecord`: one scored answer from `ScoreEngine.py`.
        - `ScoreSnapshot`: current session-level score summary.

        How this function works:
        1. Build a short system prompt that defines the assistant behavior.
        2. Build a compact user prompt with answer text, emotion, mismatch, and scores.
        3. Send both prompts to OpenRouter through `Chat(...)`.
        4. Return the API reply if it exists.
        5. Otherwise return a local safe reply.
        """

        # Store the system instructions in one string.
        SystemPrompt = (
            "You are an emotion-aware structured journaling assistant. "
            "Use facial emotion only as a soft cue, never as certain truth. "
            "Be calm, practical, and supportive. "
            "Reply in 2 to 4 sentences. "
            "Do not diagnose mental health conditions."
        )

        # Store the user-specific turn information in one compact prompt string.
        UserPrompt = (
            f"Question domain: {TurnRecord['questionkey']}\n"
            f"Question shown: {TurnRecord['askedtext']}\n"
            f"User answer: {TurnRecord['answertext']}\n"
            f"Detected facial emotion: {TurnRecord['dominantemotion']}\n"
            f"Emotion tone: {TurnRecord['emotiontone']}\n"
            f"Text tone: {TurnRecord['texttone']}\n"
            f"Confidence: {TurnRecord['confidence']:.2f}\n"
            f"Mismatch note: {TurnRecord['mismatchnote']}\n"
            f"Current stress: {ScoreSnapshot['stress']:.1f}/10\n"
            f"Current happiness: {ScoreSnapshot['happiness']:.1f}/10\n"
            f"Current productivity: {ScoreSnapshot['productivity']:.1f}/10\n"
            f"Current overall day: {ScoreSnapshot['overallday']:.1f}/10\n"
        )

        # Send the prompt pair to the API.
        Response = self.Chat(
            [
                {"role": "system", "content": SystemPrompt},
                {"role": "user", "content": UserPrompt},
            ],
            Temperature=0.5,
            ModelName=self.ChatModelName,
        )

        # If the API returned usable text, return it.
        if Response:
            return Response

        # If the face or scores suggest stress, return a calming local fallback.
        if TurnRecord["emotiontone"] == "negative" or ScoreSnapshot["stress"] >= 7.0:
            return "It sounds like this part of the day carried some pressure. A smaller and more manageable next step tomorrow may help."

        # If the face or scores suggest a positive turn, return a reinforcing local fallback.
        if TurnRecord["emotiontone"] == "positive" or ScoreSnapshot["happiness"] >= 7.0:
            return "There seems to be something worth carrying forward from this moment. It may help to notice what supported that feeling."

        # Otherwise return a neutral supportive fallback.
        return "Thanks for sharing that. Noticing the pattern clearly is already a useful step for tomorrow."

    def BuildJournalCoachPrompt(
        self,
        TurnRecord,
        ScoreSnapshot,
        SessionRecords,
        ReflectionMode,
        Intervention,
    ):
        """
        Build the next open-ended journal prompt after one user entry.

        The prompt is intentionally low-interruption. Most turns should only
        acknowledge the entry and invite the user to continue. Direct follow-up
        questions are reserved for strong signals from ConversationFlow.
        """

        RecentLines = []
        for Index, Row in enumerate(SessionRecords[-4:], start=1):
            RecentLines.append(
                f"Recent turn {Index}\n"
                f"User: {Row.get('answertext', '')}\n"
                f"Emotion: {Row.get('dominantemotion', 'neutral')} "
                f"({Row.get('confidence', 0):.2f})\n"
                f"Mismatch: {Row.get('mismatchnote', 'none')}\n"
            )

        Action = Intervention.get("action", "reflect")
        Guidance = Intervention.get("guidance", "")
        Topic = Intervention.get("topiclabel") or Intervention.get("topic") or "none"

        # Topic pivots are intentionally deterministic. If the LLM words these,
        # it often drifts back into asking the user to deepen the same topic.
        if Action == "ask" and Intervention.get("reason") == "topic_broadening":
            return self.BuildTopicPivotPrompt(Intervention)

        SystemPrompt = (
            "You are a calm open-ended journal companion, like a smart journal book with light coaching. "
            "The user is writing about their day. "
            "Do not interview them. Do not ask frequent questions. "
            "When a topic pivot is requested, gently broaden the conversation instead of staying on the same emotional topic. "
            "Use facial emotion only as a soft pacing cue, never as certain truth, and do not mention webcam or facial recognition. "
            "If action is reflect, reply in 1 to 2 short sentences and invite the user to keep writing without a question mark. "
            "If action is ask, ask exactly one gentle question in 1 sentence. "
            "Do not diagnose mental health conditions."
        )

        UserPrompt = (
            f"Reflection mode: {ReflectionMode}\n"
            f"Mode focus: {ModeFocus(ReflectionMode)}\n"
            f"Latest user entry: {TurnRecord['answertext']}\n"
            f"Detected facial emotion: {TurnRecord['dominantemotion']}\n"
            f"Emotion confidence: {TurnRecord['confidence']:.2f}\n"
            f"Emotion tone: {TurnRecord['emotiontone']}\n"
            f"Text tone: {TurnRecord['texttone']}\n"
            f"Mismatch note: {TurnRecord['mismatchnote']}\n"
            f"Current stress: {ScoreSnapshot['stress']:.1f}/10\n"
            f"Current happiness: {ScoreSnapshot['happiness']:.1f}/10\n"
            f"Current productivity: {ScoreSnapshot['productivity']:.1f}/10\n"
            f"Action: {Action}\n"
            f"Requested topic: {Topic}\n"
            f"Guidance: {Guidance}\n\n"
            "Recent context:\n"
            + ("\n".join(RecentLines) if RecentLines else "No earlier turns yet.")
        )

        Response = self.Chat(
            [
                {"role": "system", "content": SystemPrompt},
                {"role": "user", "content": UserPrompt},
            ],
            Temperature=0.45,
            ModelName=self.ChatModelName,
        )

        if Response:
            return Response

        if Action == "ask":
            if Intervention.get("reason") == "very_short_entry":
                return "Add one concrete detail from that moment so it has a place in the journal."
            if Intervention.get("reason") == "strong_text_face_mismatch":
                return "If there is more underneath that than the words captured, you can put that part here too."
            return "What is one part of this that needs attention tomorrow?"

        if TurnRecord["dominantemotion"] in {"sad", "fear", "anger", "disgust", "contempt"}:
            return "I have that. You do not need to organize it perfectly; keep writing the plain version of what happened."

        if TurnRecord["dominantemotion"] in {"happy", "surprise"}:
            return "That sounds like a moment worth keeping. Keep going if there is more from today you want to add."

        return "I have that. Keep going if there is more from today you want to add, or type finish when the entry feels complete."

    def BuildTopicPivotPrompt(self, Intervention):
        """
        Return a fixed broadening prompt for profile-aware topic rotation.
        """

        TopicKey = Intervention.get("topic")
        if TopicKey == "tomorrow_reminders":
            return "Before we wrap this part, is there anything you want included in your To-Do Brief?"
        if TopicKey == "positive_moment":
            return "Was there one good or encouraging part of today that you do not want to overlook?"
        if TopicKey == "people":
            return "Is there anyone from today you want to remember, respond to, or follow up with?"
        if TopicKey in {"energy", "routine_or_energy"}:
            return "What would make your energy or routine a little easier tomorrow?"
        if TopicKey == "blockers_or_wins":
            return "Was there one work win or blocker from today that should be captured?"
        if TopicKey == "work_life_boundary":
            return "What would help you leave work in a better place tomorrow?"
        return "Is there another part of your day worth capturing before we turn this into a journal?"

    # Define the method that builds one follow-up question.
    def BuildFollowUpQuestion(self, TurnRecord, ScoreSnapshot):
        """
        Build one short follow-up question using simple local rules.

        Why this does not call the LLM:
        - It reduces API cost.
        - It still makes the app adaptive.
        - It keeps the flow predictable for demos.
        """

        # If text and facial emotion appear mismatched, ask about the difference gently.
        if TurnRecord["mismatchnote"] != "none":
            return "What felt different inside compared with how the answer sounded?"

        # If the session stress score is high, ask about the pressure source.
        if ScoreSnapshot["stress"] >= 7.0:
            return "What felt most heavy or pressuring in that moment?"

        # If the productivity question had a low productivity score, ask about blockers.
        if TurnRecord["questionkey"] == "productivity" and ScoreSnapshot["productivity"] <= 4.0:
            return "What do you think got most in the way of progress today?"

        # If sadness or fear was detected, ask for the feeling underneath.
        if TurnRecord["dominantemotion"] in {"sad", "fear"}:
            return "What do you think was sitting underneath that feeling?"

        # If anger-like emotion was detected, ask about the trigger.
        if TurnRecord["dominantemotion"] in {"anger", "disgust", "contempt"}:
            return "What part of that felt frustrating or difficult to accept?"

        # If the answer was very short, ask for one concrete detail.
        if len(TurnRecord["answertext"].split()) <= 3:
            return "Can you add one specific detail about that?"

        # Return an empty string so the caller can skip the follow-up if nothing special is needed.
        return ""

    # Define the method that creates the final journal summary.
    def BuildFinalSummary(self, SessionRecords, FinalScores):
        """
        Build the final reflective journal summary.

        Parameters:
        - `SessionRecords`: list of all scored turns.
        - `FinalScores`: final session-level scores.

        How this function works:
        1. Convert the session into compact transcript lines.
        2. Ask OpenRouter for a structured final reflection.
        3. Use a local structured summary if OpenRouter fails.
        """

        # Start an empty list that will hold readable transcript chunks.
        TranscriptLines = []

        # Loop over each recorded turn and number it from 1.
        for Index, Row in enumerate(SessionRecords, start=1):

            # Decide whether the row was a core question or a follow-up question.
            TurnType = "Follow-up" if Row.get("isfollowup") else "Core"

            # Add one compact block of text for this turn.
            TranscriptLines.append(
                f"Turn {Index} ({TurnType})\n"
                f"Domain: {Row['questionkey']}\n"
                f"Question: {Row['askedtext']}\n"
                f"Answer: {Row['answertext']}\n"
                f"Emotion: {Row['dominantemotion']} ({Row['confidence']:.2f})\n"
                f"Text tone: {Row['texttone']}\n"
                f"Mismatch: {Row['mismatchnote']}\n"
            )

        EmotionPattern = BuildEmotionPattern(SessionRecords)

        # Build the system prompt that tells the model exactly what sections to output.
        SystemPrompt = (
            "You are an emotion-aware structured journaling assistant. "
            "Use the transcript only as source material. "
            "Do not copy the user's answers word-for-word. "
            "Write the journal entry in natural first person, as if the user wrote it privately. "
            "Use facial-emotion cues softly, never as certain truth. "
            "Extract concrete tasks, events, follow-ups, and useful reminders when they appear. "
            "Use the emotion pattern only to shape tone inside the journal entry; do not output a separate emotion section. "
            "Keep the total response concise and emotionally grounded. "
            "Do not use Markdown, bold text, or asterisks. "
            "The To-Do Brief section must be bullet points using '- '. "
            "If there are no concrete tasks, include one or two useful next-step bullets. "
            "Output exactly these sections:\n"
            "1. Journal entry\n"
            "2. To-Do Brief"
        )

        # Build the user prompt by joining transcript text and final scores.
        UserPrompt = (
            "Session transcript:\n\n"
            + "\n".join(TranscriptLines)
            + "\nFinal scores:\n"
            + f"- stress: {FinalScores['stress']:.1f}/10\n"
            + f"- happiness: {FinalScores['happiness']:.1f}/10\n"
            + f"- productivity: {FinalScores['productivity']:.1f}/10\n"
            + f"- overall day: {FinalScores['overallday']:.1f}/10\n"
            + f"- dominant emotion: {FinalScores['dominantemotion']}\n"
            + f"- mismatch count: {FinalScores['mismatchcount']}\n"
            + f"\nEmotion pattern helper:\n{EmotionPattern}\n"
        )

        # Ask OpenRouter for the final summary.
        Response = self.Chat(
            [
                {"role": "system", "content": SystemPrompt},
                {"role": "user", "content": UserPrompt},
            ],
            Temperature=0.5,
            ModelName=self.SummaryModelName,
        )

        # If the API returned a final summary, use it.
        if Response:
            return Response

        # Return a local summary with the same two-section structure as the LLM prompt.
        return (
            "1. Journal entry\n"
            "Today gave me a chance to pause and notice what was happening beneath the surface. "
            "Some parts of the day felt heavier than others, but writing it down helped me see the day with more clarity.\n\n"
            "2. To-Do Brief\n"
            "- Carry forward one small next step from the parts of the day that felt unfinished.\n"
            "- Notice what raised or lowered stress, happiness, and productivity.\n"
            "- Give the most important task a clear first action."
        )
