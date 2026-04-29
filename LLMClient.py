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


# Load `.env` as soon as this file is imported, so secrets are available before the class is used.
load_dotenv()


# Define the class that handles all text-LLM communication.
class LLMClient:
    """
    Small OpenRouter client used by the main app.

    What the object stores:
    - `self.ApiKey`: the private OpenRouter API key.
    - `self.ModelName`: the selected text model from `config.yml`.
    - `self.BaseUrl`: the OpenRouter endpoint for chat completions.

    Why this class exists:
    - The main app should not contain HTTP request code.
    - Prompt building should stay in one place.
    - API failure handling should stay in one place.
    """

    # `__init__` is the constructor; Python runs it automatically when `LLMClient()` is created.
    def __init__(self, ModelName=None):
        """
        Create the LLM client and read configuration.

        Parameters:
        - `ModelName`: optional direct model override.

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

        # Read the configured model name unless a model name was directly provided.
        self.ModelName = ModelName or ConfigObject.Get("openrouter.textmodel", "openai/gpt-4.1-mini")

        # Store the OpenRouter chat-completions URL.
        self.BaseUrl = "https://openrouter.ai/api/v1/chat/completions"

    # Define the one low-level API method used by the rest of this file.
    def Chat(self, Messages, Temperature=0.5):
        """
        Send messages to OpenRouter and return the assistant text.

        Parameters:
        - `Messages`: a list of chat messages.
        - `Temperature`: how creative the model should be.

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
                "model": self.ModelName,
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

        # Build the system prompt that tells the model exactly what sections to output.
        SystemPrompt = (
            "You are an emotion-aware structured journaling assistant. "
            "Write a concise final reflection using the user's answers and soft facial-emotion cues. "
            "Output exactly these sections:\n"
            "1. Overall reflection\n"
            "2. Key patterns by domain\n"
            "3. Emotion-text mismatches\n"
            "4. Tomorrow suggestions\n"
            "5. Short journal entry"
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
        )

        # Ask OpenRouter for the final summary.
        Response = self.Chat(
            [
                {"role": "system", "content": SystemPrompt},
                {"role": "user", "content": UserPrompt},
            ],
            Temperature=0.5,
        )

        # If the API returned a final summary, use it.
        if Response:
            return Response

        # Start an empty list for local domain-pattern lines.
        DomainLines = []

        # Loop over the session records to build simple fallback pattern lines.
        for Row in SessionRecords:

            # Add one simple summary line per turn.
            DomainLines.append(
                f"- {Row['questionkey']}: emotion={Row['dominantemotion']}, "
                f"stress={Row['stressscore']:.1f}, happiness={Row['happinessscore']:.1f}, "
                f"productivity={Row['productivityscore']:.1f}"
            )

        # Return a local summary with the same five-section structure as the LLM prompt.
        return (
            "1. Overall reflection\n"
            f"Your day looks mixed overall. Stress was {FinalScores['stress']:.1f}/10, "
            f"happiness was {FinalScores['happiness']:.1f}/10, and productivity was {FinalScores['productivity']:.1f}/10.\n\n"
            "2. Key patterns by domain\n"
            + "\n".join(DomainLines)
            + "\n\n3. Emotion-text mismatches\n"
            + f"- mismatch count: {FinalScores['mismatchcount']}\n\n"
            + "4. Tomorrow suggestions\n"
            + "- Keep one goal small and specific.\n"
            + "- Notice which part of the day raised the most stress.\n"
            + "- Repeat one action that supported a better emotion.\n\n"
            + "5. Short journal entry\n"
            + "Today carried a mix of thought, emotion, and reflection. There is enough here to understand the day more clearly and make tomorrow more intentional."
        )
