"""
Journal export layer for the emotion-aware journaling assistant.

Step-by-step role of this file:
1. Receive the completed session records from `JournalAssistBot.py`.
2. Receive final computed scores from `ScoreEngine.py`.
3. Receive the final natural-language summary from `LLMClient.py` or fallback logic.
4. Save a machine-readable JSON file for debugging, analysis, and future experiments.
5. Save a human-readable Word `.docx` journal for the user or project demo.

Why this file exists:
- The main app should focus on asking questions and collecting answers.
- Export logic is separate so it can be improved without touching webcam, LLM, or scoring code.
- JSON keeps all raw data; DOCX creates a cleaner presentation.

How it fits the pipeline:
- `JournalAssistBot.py` calls `Saveall(...)` after the interview ends.
- `Saveall(...)` calls `Savejson(...)` and `Savedocx(...)`.
- Both outputs share the same timestamped base filename so they belong to the same run.
"""

# Import os so the exporter can build folder paths and create folders.
import os

# Import json so the raw session can be saved in a structured machine-readable format.
import json

# Import time so exported filenames and document timestamps can include the current time.
import time

# Import Document from python-docx so the app can create Microsoft Word files.
from docx import Document

# Import Config so the output directory can come from `config.yml`.
from config import Config


class JournalExporter:
    """
    Writes completed journal sessions to disk.

    What this class does:
    - Creates the output directory if it does not already exist.
    - Builds one timestamped base path for each session.
    - Saves raw session data as JSON.
    - Saves a readable report as DOCX.

    Why:
    - Exporting is the final product artifact of the journaling assistant.
    - Keeping export code in one class makes the main app simpler.
    """

    def __init__(self):
        """
        Prepare the exporter and output directory.

        Why:
        - The program should not fail at the end just because the sessions folder is missing.
        - Creating the directory during setup makes later saves straightforward.
        """

        # Create a config object so we can read `export.outputdir` from YAML.
        config = Config()

        # Get the absolute folder containing this exporter file.
        basedir = os.path.dirname(os.path.abspath(__file__))

        # Build the default output folder `/home/pranal/SHRIProject/Results/sessions`.
        defaultdir = os.path.join(basedir, "Results", "sessions")

        # Use the configured output directory if present; otherwise use the default folder.
        self.outputdir = config.Get("export.outputdir", defaultdir)

        # Create the output folder if it does not exist; do nothing if it already exists.
        os.makedirs(self.outputdir, exist_ok=True)

    def Buildbasepath(self):
        """
        Build a shared filename prefix for one journal run.

        Why:
        - JSON and DOCX files from the same session should be easy to match.

        How:
        - Use the current date and time to make a unique filename.
        - Return the path without an extension.
        """

        # Create a compact timestamp such as `20260417_154830`.
        timestamp = time.strftime("%Y%m%d_%H%M%S")

        # Combine output folder and timestamp into a base path with no file extension.
        return os.path.join(self.outputdir, f"journalrun_{timestamp}")

    def Savejson(self, basepath, sessionrecords, finalscores, finalsummary, metadata):
        """
        Save the complete raw session as JSON.

        Parameters:
        - basepath: shared path prefix for this run.
        - sessionrecords: every question/follow-up turn collected by the app.
        - finalscores: final stress, happiness, productivity, balance, and overall scores.
        - finalsummary: final journal reflection text.
        - metadata: model/backend settings used for the run.

        Why:
        - JSON is useful for debugging, later analysis, graphs, and model evaluation.
        """

        # Add the `.json` extension to the shared base path.
        path = f"{basepath}.json"

        # Build one dictionary containing all important information from the run.
        payload = {
            # Store a human-readable creation time.
            "createdat": time.strftime("%Y-%m-%d %H:%M:%S"),
            # Store run settings such as model name and voice backend.
            "metadata": metadata,
            # Store final numeric scores.
            "scores": finalscores,
            # Store final natural-language reflection.
            "finalsummary": finalsummary,
            # Store every recorded turn with emotion and score details.
            "turns": sessionrecords,
        }

        # Open the output JSON file for writing text.
        with open(path, "w", encoding="utf-8") as f:
            # Serialize the payload into readable JSON with indentation.
            json.dump(payload, f, indent=2)

        # Return the saved path so the main app can print it for the user.
        return path

    def Savedocx(self, basepath, sessionrecords, finalscores, finalsummary, metadata):
        """
        Save a readable Word document version of the session.

        Why:
        - The DOCX file is easier to review than raw JSON.
        - It is useful for demonstration and final project submission artifacts.

        How:
        - Create headings, paragraphs, and a small score table.
        - Add each turn as a section.
        - Add the final reflection at the end.
        """

        # Add the `.docx` extension to the shared base path.
        path = f"{basepath}.docx"

        # Create an empty Word document object.
        document = Document()

        # Add the main document title.
        document.add_heading("Emotion-Aware Structured Journal", 0)

        # Add the creation timestamp near the top of the document.
        document.add_paragraph(f"Created: {time.strftime('%Y-%m-%d %H:%M:%S')}")

        # Add a section describing the runtime setup.
        document.add_heading("Run Configuration", level=1)

        # Write the text model used for LLM replies.
        document.add_paragraph(f"Text model: {metadata.get('textmodel', 'unknown')}")

        # Write which voice backend was selected.
        document.add_paragraph(f"Voice backend: {metadata.get('voicebackend', 'unknown')}")

        # Write whether Russell or Ekman scoring was active.
        document.add_paragraph(f"Score mode: {metadata.get('scoremode', 'unknown')}")

        # Write whether the user used text, voice, or hybrid input.
        document.add_paragraph(f"Input mode: {metadata.get('inputmode', 'unknown')}")

        # Write whether assistant replies were spoken aloud.
        document.add_paragraph(f"Voice output: {metadata.get('voiceoutput', False)}")

        # Add a section for the final numeric scores.
        document.add_heading("Final Scores", level=1)

        # Create a table with one header row and two columns.
        scoretable = document.add_table(rows=1, cols=2)

        # Set the first header cell label.
        scoretable.rows[0].cells[0].text = "Metric"

        # Set the second header cell label.
        scoretable.rows[0].cells[1].text = "Value"

        # Loop over all final score values that should appear in the table.
        for label, value in [
            # Add stress score out of 10.
            ("Stress", f"{finalscores['stress']}/10"),
            # Add happiness score out of 10.
            ("Happiness", f"{finalscores['happiness']}/10"),
            # Add productivity score out of 10.
            ("Productivity", f"{finalscores['productivity']}/10"),
            # Add emotional balance score out of 10.
            ("Emotional Balance", f"{finalscores['emotionalbalance']}/10"),
            # Add overall day score out of 10.
            ("Overall Day", f"{finalscores['overallday']}/10"),
            # Add the most frequent dominant emotion.
            ("Dominant Emotion", finalscores["dominantemotion"]),
            # Add the number of text/emotion mismatch notes.
            ("Mismatch Count", str(finalscores["mismatchcount"])),
        ]:
            # Create a new table row for this metric.
            row = scoretable.add_row().cells

            # Put the metric name in the first column.
            row[0].text = label

            # Put the metric value in the second column.
            row[1].text = value

        # Add a section for all question and follow-up turns.
        document.add_heading("Session Turns", level=1)

        # Loop through each recorded turn, numbering them from 1.
        for idx, row in enumerate(sessionrecords, start=1):
            # Label the turn as `Follow-up` if it came from adaptive follow-up logic.
            prefix = "Follow-up" if row.get("isfollowup") else "Core"

            # Add a heading for this turn.
            document.add_heading(f"Turn {idx} ({prefix})", level=2)

            # Add the internal question category key.
            document.add_paragraph(f"Question Key: {row['questionkey']}")

            # Add the exact question text shown to the user.
            document.add_paragraph(f"Question Asked: {row['askedtext']}")

            # Add the user's answer text.
            document.add_paragraph(f"User Answer: {row['answertext']}")

            # Add whether the answer came from typed text or speech transcription.
            document.add_paragraph(f"Input Modality: {row['inputmodality']}")

            # Add the dominant facial emotion for this turn.
            document.add_paragraph(f"Detected Emotion: {row['dominantemotion']}")

            # Add the model confidence for the detected emotion.
            document.add_paragraph(f"Confidence: {row['confidence']:.2f}")

            # Add how many webcam emotion samples were captured.
            document.add_paragraph(f"Sample Count: {row['samplecount']}")

            # Add how long the capture window lasted.
            document.add_paragraph(f"Duration Seconds: {row['durationsec']:.2f}")

            # Add the final blended valence value.
            document.add_paragraph(f"Valence: {row['valence']:.2f}")

            # Add the final arousal value.
            document.add_paragraph(f"Arousal: {row['arousal']:.2f}")

            # Add the computed emotion intensity value.
            document.add_paragraph(f"Emotion Intensity: {row['emotionintensity']:.2f}")

            # Add mismatch note, if any.
            document.add_paragraph(f"Mismatch Note: {row['mismatchnote']}")

            # Add the assistant's reply for this turn.
            document.add_paragraph(f"Assistant Reply: {row.get('assistantreply', '')}")

        # Add a final section containing the generated/reflected journal summary.
        document.add_heading("Final Reflection", level=1)

        # Insert the final summary text as a paragraph.
        document.add_paragraph(finalsummary)

        # Save the Word file to disk.
        document.save(path)

        # Return the saved file path so the main app can print it.
        return path

    def Saveall(self, sessionrecords, finalscores, finalsummary, metadata):
        """
        Save both JSON and DOCX outputs for one completed session.

        Why:
        - The main app only needs to call one export function.
        - Both output files are guaranteed to share the same timestamp prefix.
        """

        # Build one shared timestamped base path for the export pair.
        basepath = self.Buildbasepath()

        # Save the raw structured data as JSON.
        jsonpath = self.Savejson(
            basepath, sessionrecords, finalscores, finalsummary, metadata
        )

        # Save the readable Word report as DOCX.
        docxpath = self.Savedocx(
            basepath, sessionrecords, finalscores, finalsummary, metadata
        )

        # Return both paths in a dictionary for easy printing by the main app.
        return {
            # JSON output path.
            "jsonpath": jsonpath,
            # DOCX output path.
            "docxpath": docxpath,
        }
