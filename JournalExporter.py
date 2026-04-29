"""
Session export layer.

What this file does:
1. Save the finished journal session as JSON.
2. Save the same session as a readable Word `.docx` document.
3. Keep both files under the same timestamped base name so they belong to the same run.

Why this file exists:
- The main application should focus on conversation flow, not file formatting.
- JSON is useful for debugging and future analysis.
- DOCX is useful for demos, review, and sharing.

Python syntax notes used here:
- Dictionaries are used to build structured JSON payloads.
- `Document()` comes from `python-docx` and creates a new Word document object.
"""

# Import `os` so this file can create folders and build file paths.
import os

# Import `json` so the session can be written as structured machine-readable text.
import json

# Import `time` so filenames and export metadata can include the current timestamp.
import time

# Import `Document` so the app can create a Word document.
from docx import Document

# Import the config helper so the export folder can come from `config.yml`.
from config import Config


# Define the exporter class used by the main app.
class JournalExporter:
    """
    Export the completed session to disk.

    What this class stores:
    - `self.OutputDir`: the folder where JSON and DOCX files are saved.
    """

    # `__init__` runs automatically when the object is created.
    def __init__(self):
        """
        Create the exporter and prepare the output folder.
        """

        # Create a config object so this class can read export settings.
        ConfigObject = Config()

        # Resolve the export output folder from config and fall back to `Results/sessions`.
        self.OutputDir = ConfigObject.ResolvePath(
            ConfigObject.Get("export.outputdir"),
            "Results/sessions",
        )

        # Create the folder if it does not already exist.
        os.makedirs(self.OutputDir, exist_ok=True)

    # Define a helper that creates a shared base path for one session export.
    def BuildBasePath(self):
        """
        Build one timestamped base path used by both JSON and DOCX output files.
        """

        # Build a compact timestamp string.
        TimeStamp = time.strftime("%Y%m%d_%H%M%S")

        # Join the output folder and the timestamped filename prefix.
        return os.path.join(self.OutputDir, f"journalrun_{TimeStamp}")

    # Define a helper that writes the raw JSON export.
    def SaveJson(self, BasePath, SessionRecords, FinalScores, FinalSummary, Metadata):
        """
        Save the full session payload as JSON.
        """

        # Add the `.json` extension to the shared base path.
        Path = f"{BasePath}.json"

        # Build the structured payload dictionary.
        Payload = {
            "createdat": time.strftime("%Y-%m-%d %H:%M:%S"),
            "metadata": Metadata,
            "scores": FinalScores,
            "finalsummary": FinalSummary,
            "turns": SessionRecords,
        }

        # Open the output file for writing.
        with open(Path, "w", encoding="utf-8") as File:

            # Serialize the payload as readable pretty-printed JSON.
            json.dump(Payload, File, indent=2)

        # Return the saved path so the caller can print it.
        return Path

    # Define a helper that writes the user-readable DOCX export.
    def SaveDocx(self, BasePath, SessionRecords, FinalScores, FinalSummary, Metadata):
        """
        Save the full session as a readable Word document.
        """

        # Add the `.docx` extension to the shared base path.
        Path = f"{BasePath}.docx"

        # Create an empty Word document object.
        DocumentObject = Document()

        # Add the document title.
        DocumentObject.add_heading("Emotion-Aware Structured Journal", 0)

        # Add the creation timestamp.
        DocumentObject.add_paragraph(f"Created: {time.strftime('%Y-%m-%d %H:%M:%S')}")

        # Add the configuration section.
        DocumentObject.add_heading("Run Configuration", level=1)
        DocumentObject.add_paragraph(f"Input mode: {Metadata.get('inputmode', 'unknown')}")
        DocumentObject.add_paragraph(f"Voice output: {Metadata.get('voiceoutput', False)}")
        DocumentObject.add_paragraph(f"Voice backend: {Metadata.get('voicebackend', 'unknown')}")
        DocumentObject.add_paragraph(f"Emotion mode: {Metadata.get('emotionmode', 'ekman')}")
        DocumentObject.add_paragraph(f"Text model: {Metadata.get('textmodel', 'unknown')}")

        # Add the final-score section.
        DocumentObject.add_heading("Final Scores", level=1)

        # Create a simple two-column score table.
        ScoreTable = DocumentObject.add_table(rows=1, cols=2)
        ScoreTable.rows[0].cells[0].text = "Metric"
        ScoreTable.rows[0].cells[1].text = "Value"

        # Loop through the final score items that should appear in the table.
        for Label, Value in [
            ("Stress", f"{FinalScores['stress']}/10"),
            ("Happiness", f"{FinalScores['happiness']}/10"),
            ("Productivity", f"{FinalScores['productivity']}/10"),
            ("Overall Day", f"{FinalScores['overallday']}/10"),
            ("Dominant Emotion", FinalScores["dominantemotion"]),
            ("Mismatch Count", str(FinalScores["mismatchcount"])),
            ("Turn Count", str(FinalScores["turncount"])),
        ]:

            # Add a new row and fill its two cells.
            Row = ScoreTable.add_row().cells
            Row[0].text = Label
            Row[1].text = Value

        # Add the turn-by-turn section.
        DocumentObject.add_heading("Session Turns", level=1)

        # Loop through each recorded turn.
        for Index, Row in enumerate(SessionRecords, start=1):

            # Decide whether this turn was a core question or a follow-up.
            Prefix = "Follow-up" if Row.get("isfollowup") else "Core"

            # Add a section heading for the turn.
            DocumentObject.add_heading(f"Turn {Index} ({Prefix})", level=2)

            # Add the key fields for this turn as plain paragraphs.
            DocumentObject.add_paragraph(f"Question Key: {Row['questionkey']}")
            DocumentObject.add_paragraph(f"Question Asked: {Row['askedtext']}")
            DocumentObject.add_paragraph(f"User Answer: {Row['answertext']}")
            DocumentObject.add_paragraph(f"Input Modality: {Row['inputmodality']}")
            DocumentObject.add_paragraph(f"Detected Emotion: {Row['dominantemotion']}")
            DocumentObject.add_paragraph(f"Emotion Tone: {Row['emotiontone']}")
            DocumentObject.add_paragraph(f"Text Tone: {Row['texttone']}")
            DocumentObject.add_paragraph(f"Confidence: {Row['confidence']:.2f}")
            DocumentObject.add_paragraph(f"Sample Count: {Row['samplecount']}")
            DocumentObject.add_paragraph(f"Duration Seconds: {Row['durationsec']:.2f}")
            DocumentObject.add_paragraph(f"Stress Score: {Row['stressscore']:.2f}")
            DocumentObject.add_paragraph(f"Happiness Score: {Row['happinessscore']:.2f}")
            DocumentObject.add_paragraph(f"Productivity Score: {Row['productivityscore']:.2f}")
            DocumentObject.add_paragraph(f"Overall Turn Score: {Row['overallturnscore']:.2f}")
            DocumentObject.add_paragraph(f"Mismatch Note: {Row['mismatchnote']}")
            DocumentObject.add_paragraph(f"Assistant Reply: {Row.get('assistantreply', '')}")

        # Add the final reflection section.
        DocumentObject.add_heading("Final Reflection", level=1)
        DocumentObject.add_paragraph(FinalSummary)

        # Save the Word document to disk.
        DocumentObject.save(Path)

        # Return the saved path so the caller can print it.
        return Path

    # Define the single public export method used by the main app.
    def SaveAll(self, SessionRecords, FinalScores, FinalSummary, Metadata):
        """
        Save both JSON and DOCX files for one completed session.
        """

        # Build one shared timestamped base path.
        BasePath = self.BuildBasePath()

        # Save the JSON file.
        JsonPath = self.SaveJson(BasePath, SessionRecords, FinalScores, FinalSummary, Metadata)

        # Save the DOCX file.
        DocxPath = self.SaveDocx(BasePath, SessionRecords, FinalScores, FinalSummary, Metadata)

        # Return both output paths in one dictionary.
        return {
            "jsonpath": JsonPath,
            "docxpath": DocxPath,
        }
