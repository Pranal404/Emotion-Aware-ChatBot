"""
OpenRouter text client for the emotion-aware journaling assistant.

Step-by-step role of this file:
1. Read the OpenRouter API key from `.env` through `Config.Secret(...)`.
2. Read the selected text model from `config.yml`.
3. Send structured messages to OpenRouter's chat completions endpoint.
4. Build turn-level assistant replies using the user answer, emotion summary, and scores.
5. Build adaptive follow-up questions when the session logic asks for them.
6. Build the final reflective journal summary at the end of the session.
7. Provide local fallback replies if OpenRouter fails, has no credits, or the model is unavailable.

Why this file exists:
- The main app should not contain HTTP request code.
- LLM prompts should be centralized so we can improve them later.
- Fallback text keeps the journaling flow usable even when API calls fail.

How it connects to the full pipeline:
- `JournalAssistBot.py` collects the user's answer and emotion summary.
- `ScoreEngine.py` converts that turn into scores.
- `LLMClient.py` receives the turn record plus score snapshot and asks OpenRouter for language.
- If OpenRouter fails, this file returns deterministic fallback text.
"""

# Import os so we can read API key and model config from env.
import os
# Import requests for HTTP calls to OpenRouter.
import requests
# Import load_dotenv so .env values load automatically.
from dotenv import load_dotenv
from config import Config

# Load .env once when this module is imported.
load_dotenv()


# This class handles OpenRouter text calls only.
# Voice is handled separately by VoiceEngine.
class LLMClient:
    """
    Handles all text-based LLM communication for the assistant.

    What this class stores:
    - `apikey`: the OpenRouter secret used for authentication.
    - `modelname`: the OpenRouter model name selected in config.
    - `baseurl`: the endpoint where chat completion requests are sent.

    Why:
    - Keeping these details inside one class makes LLM calls easy to replace later.
    """

    def __init__(self, modelname=None):
        """
        Initialize the LLM client.

        Parameters:
        - modelname: optional override for the text model.

        Why:
        - Most runs use `config.yml`.
        - Passing `modelname` directly is useful for experiments.
        """

        # Create a Config object so this client can read `.env` and `config.yml`.
        config = Config()

        # Read the API key from env.
        self.apikey = config.Secret("OPENROUTERAPIKEY") or config.Secret("OPENROUTER_API_KEY")

        # If no key exists, fail early with a clear error.
        if not self.apikey:
            raise RuntimeError("No OpenRouter API key found.")

        # Store the chosen text model.
        self.modelname = (
            modelname
            or config.Get("openrouter.textmodel", "openai/gpt-4.1-mini")
        )

        # Store the OpenRouter endpoint.
        self.baseurl = "https://openrouter.ai/api/v1/chat/completions"

    def Chat(self, messages, temperature=0.5):
        """
        Send messages to OpenRouter and return assistant text.

        Parameters:
        - messages: list of chat messages in OpenAI/OpenRouter format.
        - temperature: controls response randomness.

        Why:
        - All prompt-building methods call this one method.
        - Centralizing HTTP behavior makes error handling consistent.

        How:
        - Build headers with bearer-token authentication.
        - Build JSON payload with model, messages, and temperature.
        - POST the payload to OpenRouter.
        - Parse the first assistant message from the response.
        """

        # Use try so billing/model/provider issues fall back cleanly.
        try:
            # Build auth headers.
            headers = {
                "Authorization": f"Bearer {self.apikey}",
                "Content-Type": "application/json",
            }

            # Build the JSON payload.
            payload = {
                "model": self.modelname,
                "messages": messages,
                "temperature": temperature,
            }

            # Send the request.
            response = requests.post(
                self.baseurl,
                headers=headers,
                json=payload,
                timeout=90,
            )

            # Raise if HTTP returned failure.
            response.raise_for_status()

            # Parse the JSON response.
            data = response.json()

            # Return assistant text.
            return data["choices"][0]["message"]["content"].strip()

        # If anything fails, print the error and return None.
        except Exception as exc:
            print(f"OpenRouter text call failed: {exc}")
            return None

    def Buildturnreply(self, turnrecord, scoresnapshot):
        """
        Build the assistant's response after one user answer.

        Parameters:
        - turnrecord: one structured turn from `ScoreEngine.Addturn(...)`.
        - scoresnapshot: current aggregate scores after that turn.

        Why:
        - The response should consider both what the user said and what the camera detected.
        - The prompt reminds the LLM that facial emotion is a soft signal, not certain truth.

        How:
        - Create a system prompt that defines safe assistant behavior.
        - Create a user prompt containing answer, emotion, valence, arousal, mismatch, and scores.
        - Call OpenRouter through `Chat(...)`.
        - Fall back to rule-based local text if the API fails.
        """

        # Define the behavior instructions for the LLM.
        systemprompt = (
            "You are an emotion-aware structured journaling assistant. "
            "Use facial emotion as a soft cue only, not as certain truth. "
            "Be calm, concise, supportive, and practical. "
            "Reply in 2 to 4 sentences. "
            "Do not diagnose mental health conditions."
        )

        # Build the detailed context message for this turn.
        userprompt = (
            f"Question domain: {turnrecord['questionkey']}\n"
            f"Question shown: {turnrecord['askedtext']}\n"
            f"User answer: {turnrecord['answertext']}\n"
            f"Dominant facial emotion: {turnrecord['dominantemotion']}\n"
            f"Confidence: {turnrecord['confidence']:.2f}\n"
            f"Valence: {turnrecord['valence']:.2f}\n"
            f"Arousal: {turnrecord['arousal']:.2f}\n"
            f"Emotion intensity: {turnrecord['emotionintensity']:.2f}\n"
            f"Mismatch note: {turnrecord['mismatchnote']}\n\n"
            f"Scores so far:\n"
            f"- stress: {scoresnapshot['stress']:.1f}/10\n"
            f"- happiness: {scoresnapshot['happiness']:.1f}/10\n"
            f"- productivity: {scoresnapshot['productivity']:.1f}/10\n"
            f"- emotional balance: {scoresnapshot['emotionalbalance']:.1f}/10\n"
            f"- overall day: {scoresnapshot['overallday']:.1f}/10\n"
        )

        # Send the system prompt and turn context to the model.
        response = self.Chat(
            [
                {"role": "system", "content": systemprompt},
                {"role": "user", "content": userprompt},
            ],
            temperature=0.5,
        )

        # If OpenRouter returned text, use that real model response.
        if response:
            return response

        # If the API failed, use the local fallback so the app still continues.
        return self.Fallbackturnreply(turnrecord, scoresnapshot)

    def Buildfollowupquestion(self, turnrecord, scoresnapshot):
        """
        Build one adaptive follow-up question.

        Parameters:
        - turnrecord: the previous user turn.
        - scoresnapshot: current session scores.

        Why:
        - Follow-ups make the assistant feel adaptive instead of rigid.
        - The question can focus on sadness, fear, anger, stress, mismatch, or productivity.

        How:
        - Ask the LLM for exactly one short question.
        - If the LLM fails, choose a local fallback question from emotion/score rules.
        """

        # Define a short system prompt that asks for one question only.
        systemprompt = (
            "You are an emotion-aware structured journaling assistant. "
            "Generate one short follow-up question based on the user's answer, "
            "facial emotion summary, and current scores. "
            "Return only the question. No explanation."
        )

        # Build the user prompt with the previous answer and current state.
        userprompt = (
            f"Question domain: {turnrecord['questionkey']}\n"
            f"Question asked: {turnrecord['askedtext']}\n"
            f"User answer: {turnrecord['answertext']}\n"
            f"Detected emotion: {turnrecord['dominantemotion']}\n"
            f"Confidence: {turnrecord['confidence']:.2f}\n"
            f"Valence: {turnrecord['valence']:.2f}\n"
            f"Arousal: {turnrecord['arousal']:.2f}\n"
            f"Mismatch note: {turnrecord['mismatchnote']}\n"
            f"Stress score: {scoresnapshot['stress']:.1f}/10\n"
            f"Happiness score: {scoresnapshot['happiness']:.1f}/10\n"
            f"Productivity score: {scoresnapshot['productivity']:.1f}/10\n"
        )

        # Ask OpenRouter for the follow-up question.
        response = self.Chat(
            [
                {"role": "system", "content": systemprompt},
                {"role": "user", "content": userprompt},
            ],
            temperature=0.4,
        )

        # If a model response exists, return only the first line to keep it short.
        if response:
            return response.strip().split("\n")[0]

        # If the model call fails, use the local rule-based fallback question.
        return self.Fallbackfollowupquestion(turnrecord, scoresnapshot)

    def Buildfinalsummary(self, sessionrecords, finalscores):
        """
        Build the final reflective journal summary.

        Parameters:
        - sessionrecords: all core and follow-up turns from the session.
        - finalscores: aggregate scores computed by the scorer.

        Why:
        - The final product should not just be a chat transcript.
        - It should become a structured journal reflection with patterns and suggestions.

        How:
        - Convert all turn records into a compact transcript string.
        - Ask the LLM to output five required sections.
        - Fall back to a local structured summary if the API fails.
        """

        # Store readable transcript lines before joining them into one prompt.
        transcriptlines = []

        # Loop through every collected turn in order.
        for idx, row in enumerate(sessionrecords, start=1):
            # Mark each turn as a core question or a follow-up.
            prefix = "Follow-up" if row.get("isfollowup") else "Core"

            # Add a compact multi-line description of the turn.
            transcriptlines.append(
                f"Turn {idx} ({prefix})\n"
                f"Domain: {row['questionkey']}\n"
                f"Question: {row['questiontext']}\n"
                f"Answer: {row['answertext']}\n"
                f"Emotion: {row['dominantemotion']} ({row['confidence']:.2f})\n"
                f"Valence: {row['valence']:.2f}\n"
                f"Arousal: {row['arousal']:.2f}\n"
                f"Mismatch: {row['mismatchnote']}\n"
            )

        # Define the exact final-summary format expected from the model.
        systemprompt = (
            "You are an emotion-aware structured journaling assistant. "
            "Write a concise final reflection based on the user's answers, "
            "emotion summaries, scores, and follow-up responses. "
            "Treat facial emotion as a soft cue only. "
            "Output exactly in this structure:\n"
            "1. Overall reflection\n"
            "2. Key patterns by domain\n"
            "3. Emotion-text mismatches\n"
            "4. Tomorrow suggestions\n"
            "5. Short journal entry"
        )

        # Build the final prompt with transcript plus final scores.
        userprompt = (
            "Session transcript:\n\n"
            + "\n".join(transcriptlines)
            + "\nFinal scores:\n"
            + f"- stress: {finalscores['stress']:.1f}/10\n"
            + f"- happiness: {finalscores['happiness']:.1f}/10\n"
            + f"- productivity: {finalscores['productivity']:.1f}/10\n"
            + f"- emotional balance: {finalscores['emotionalbalance']:.1f}/10\n"
            + f"- overall day: {finalscores['overallday']:.1f}/10\n"
            + f"- dominant emotion: {finalscores['dominantemotion']}\n"
            + f"- mismatch count: {finalscores['mismatchcount']}\n"
        )

        # Ask OpenRouter to generate the final journal reflection.
        response = self.Chat(
            [
                {"role": "system", "content": systemprompt},
                {"role": "user", "content": userprompt},
            ],
            temperature=0.6,
        )

        # If the model succeeds, return its final summary.
        if response:
            return response

        # If the API fails, return a local fallback summary.
        return self.Fallbackfinalsummary(sessionrecords, finalscores)

    def Fallbackturnreply(self, turnrecord, scoresnapshot):
        """
        Generate a simple assistant reply without using the API.

        Why:
        - The journaling session should still work when OpenRouter returns 402/404/network errors.

        How:
        - Use mismatch, stress, happiness, and productivity thresholds.
        - Return a short supportive response.
        """

        # If text and facial emotion disagree, invite gentle reflection.
        if turnrecord["mismatchnote"] != "none":
            return (
                "I noticed a possible difference between what you said and what your expression suggested. "
                "That may be worth reflecting on a little more."
            )

        # If stress is high, focus on reducing pressure.
        if scoresnapshot["stress"] >= 7.0:
            return (
                "That sounds like a heavy part of your day. Try identifying one small part you can control tomorrow."
            )

        # If happiness is high, reinforce what worked.
        if scoresnapshot["happiness"] >= 7.0:
            return (
                "There seems to be a positive thread here. It may help to notice what created it and how to repeat it."
            )

        # If productivity is low, suggest a smaller next step.
        if scoresnapshot["productivity"] <= 4.0:
            return (
                "It sounds like productivity may have felt difficult today. A smaller next step tomorrow may help."
            )

        # Default response when no strong rule is triggered.
        return "Thank you for sharing that. It helps build a clearer reflection of your day."

    def Fallbackfollowupquestion(self, turnrecord, scoresnapshot):
        """
        Generate a simple follow-up question without using the API.

        Why:
        - Follow-up behavior should continue even when OpenRouter is unavailable.

        How:
        - Select a question based on mismatch, emotion, stress, or productivity.
        """

        # If there is a mismatch, ask whether the answer missed another layer.
        if turnrecord["mismatchnote"] != "none":
            return "Is there another layer to that experience that your words did not fully capture?"

        # Read the dominant emotion for simpler conditions below.
        emotion = turnrecord["dominantemotion"]

        # Sadness, fear, or high stress gets a gentle burden-focused question.
        if emotion in {"sad", "fear"} or scoresnapshot["stress"] >= 7.0:
            return "What part of that felt heaviest or hardest to carry?"

        # Anger gets a frustration/unfairness question.
        if emotion == "anger":
            return "What part of that situation felt frustrating or unfair?"

        # Happiness gets a positive-pattern question.
        if emotion == "happy":
            return "What helped create that positive moment?"

        # Low productivity on the productivity question gets a blocker-focused question.
        if turnrecord["questionkey"] == "productivity" and scoresnapshot["productivity"] <= 4.0:
            return "What was the biggest blocker that made productivity difficult?"

        # Empty string means no fallback follow-up is needed.
        return ""

    def Fallbackfinalsummary(self, sessionrecords, finalscores):
        """
        Build a final summary without using OpenRouter.

        Why:
        - The app should still produce a journal even if the LLM API fails.

        How:
        - Create fixed headings.
        - Insert final scores.
        - Add one pattern line for every turn.
        - Add simple next-day suggestions.
        """

        # Start the summary with overall scores and the second section heading.
        lines = [
            "1. Overall reflection",
            (
                f"Your day looks mixed overall. Stress was {finalscores['stress']:.1f}/10, "
                f"happiness was {finalscores['happiness']:.1f}/10, and productivity was "
                f"{finalscores['productivity']:.1f}/10."
            ),
            "",
            "2. Key patterns by domain",
        ]

        # Add one compact pattern line for every recorded turn.
        for row in sessionrecords:
            lines.append(
                f"- {row['questionkey']}: emotion={row['dominantemotion']}, "
                f"valence={row['valence']:.2f}, arousal={row['arousal']:.2f}"
            )

        # Add remaining fixed sections and suggestions.
        lines.extend(
            [
                "",
                "3. Emotion-text mismatches",
                f"- mismatch count: {finalscores['mismatchcount']}",
                "",
                "4. Tomorrow suggestions",
                "- Keep one goal small and specific.",
                "- Notice which domain raised the most stress.",
                "- Repeat one thing that improved your mood today.",
                "",
                "5. Short journal entry",
                "Today had a mix of effort, emotion, and reflection. Some parts felt heavier than others, "
                "but there is enough here to make tomorrow more intentional.",
            ]
        )

        # Join all lines into one final multi-line string.
        return "\n".join(lines)
