"""
Configuration helper for the emotion-aware journaling assistant.

Step-by-step role of this file:
1. Find the project folder that contains this file.
2. Load private secrets from `.env`, such as the OpenRouter API key.
3. Load non-secret settings from `config.yml`, such as model names and paths.
4. Provide `Get(...)` for normal nested YAML values.
5. Provide `Secret(...)` for environment variables and `.env` secrets.

Why this file exists:
- The rest of the app should not hard-code model names, checkpoint paths, or API keys.
- `config.yml` can be shown or shared because it should only contain normal settings.
- `.env` should stay private because it contains secrets.

How it connects to the pipeline:
- `EmotionTracker.py` reads checkpoint paths and camera settings from here.
- `VoiceEngine.py` reads voice backend, recording duration, and speech model settings from here.
- `ScoreEngine.py` reads the selected scoring mode from here.
- `LLMClient.py` reads the OpenRouter model and API key through here.
- `JournalExporter.py` reads the export folder through here.
"""

# Import os so the code can build file paths and read environment variables.
import os

# Import yaml so Python can parse the `config.yml` settings file.
import yaml

# Import load_dotenv so values inside `.env` become available through os.getenv.
from dotenv import load_dotenv


# Compute the absolute folder path that contains this `config.py` file.
# This is needed so config loading works even if the terminal starts somewhere else.
basedir = os.path.dirname(os.path.abspath(__file__))

# Load `/home/pranal/SHRIProject/.env` into environment variables.
# This keeps secrets separate from `config.yml`.
load_dotenv(os.path.join(basedir, ".env"))


class Config:
    """
    Small configuration reader used by all other project files.

    What this class does:
    - Loads YAML settings once when the object is created.
    - Lets other files ask for nested config values using dot paths.
    - Lets other files ask for secrets using environment variable names.

    Why the class is simple:
    - The project is easier to understand if config access is predictable.
    - Every module can create `Config()` and read from the same `config.yml`.
    """

    def __init__(self, path=None):
        """
        Create a Config object and load YAML data.

        Parameters:
        - path: optional custom YAML file path.

        Why:
        - Normal app code uses the default `config.yml`.
        - Tests or experiments could pass a different file if needed.
        """

        # If no custom YAML path is passed, use the project's default config file.
        if path is None:
            # Build `/home/pranal/SHRIProject/config.yml` from the project folder path.
            path = os.path.join(basedir, "config.yml")

        # Store the path so it can be inspected later if debugging is needed.
        self.path = path

        # Load YAML into a Python dictionary and store it on the object.
        self.data = self.Loadyaml(path)

    def Loadyaml(self, path):
        """
        Read a YAML file and return its contents as a dictionary.

        Why:
        - YAML is easier to edit than Python code for model names, paths, and settings.

        How:
        - If the file is missing, return an empty dictionary.
        - If the file exists, parse it safely with `yaml.safe_load`.
        """

        # If the YAML file does not exist, return an empty config instead of crashing.
        if not os.path.exists(path):
            return {}

        # Open the YAML file as text using UTF-8 encoding.
        with open(path, "r", encoding="utf-8") as f:
            # Convert YAML text into Python data; if the file is empty, use `{}`.
            return yaml.safe_load(f) or {}

    def Get(self, keypath, default=None):
        """
        Read a normal config value from nested YAML data.

        Example:
        - `Get("voice.local.sttmodel", "base.en")`
        - This means: data["voice"]["local"]["sttmodel"].

        Why:
        - Dot paths are simpler to use across the project than repeated dictionary indexing.
        - A default value prevents crashes when a setting is missing.
        """

        # Start at the full YAML dictionary.
        current = self.data

        # Split a key path like `"voice.local.sttmodel"` into individual keys.
        for key in keypath.split("."):
            # If the current level is not a dictionary, the path cannot continue.
            if not isinstance(current, dict):
                return default

            # If this key is missing, return the safe fallback value.
            if key not in current:
                return default

            # Move one level deeper into the nested dictionary.
            current = current[key]

        # Return the final value found at the end of the path.
        return current

    def Secret(self, key, default=None):
        """
        Read a secret from environment variables or the loaded `.env` file.

        Why:
        - API keys should not be stored in `config.yml`.
        - `os.getenv` reads values loaded by `load_dotenv`.
        """

        # Return the environment value if it exists; otherwise return the default.
        return os.getenv(key, default)
