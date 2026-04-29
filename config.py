"""
Configuration helper for the emotion-aware journaling assistant.

What this file does:
1. Find the project root folder by using the location of this file.
2. Load private values from `.env` by calling `load_dotenv(...)`.
3. Load non-secret values from `config.yml`.
4. Give the rest of the project a very small API:
   - `Get(...)` for normal config values.
   - `Secret(...)` for API keys and other private values.
   - `ResolvePath(...)` so relative paths inside `config.yml` become absolute paths.

Why this file exists:
- The rest of the project should not hard-code model paths, output folders, or API keys.
- Putting config logic in one place makes the app easier to understand.
- It also makes the other files shorter because they can ask this file for what they need.

Python syntax notes used in this file:
- Triple quotes `\"\"\" ... \"\"\"` create a multi-line string. Here we use that as a file-level explanation.
- `import ...` brings a library into this file so we can use it later.
- `class Config:` defines a class. A class groups related data and functions together.
- `def Name(...):` defines a function or method.
- `self` means "this current object". Python uses it to let one method read data stored by another method.
- `if ...:` starts a conditional block.
- `return ...` sends a value back to the caller.
"""

# Import `os` so this file can build paths and read environment variables.
import os

# Import `yaml` so Python can parse the human-readable `config.yml` file.
import yaml

# Import `load_dotenv` so values inside `.env` become available through `os.getenv(...)`.
from dotenv import load_dotenv


# `os.path.abspath(__file__)` gives the absolute path to this file.
# `os.path.dirname(...)` then removes the filename and keeps only the folder path.
# We store that folder path in `BaseDir` because many other paths are relative to the project root.
BaseDir = os.path.dirname(os.path.abspath(__file__))

# Build the full path to the `.env` file by joining the project folder and the filename.
EnvPath = os.path.join(BaseDir, ".env")

# Load values from `.env` into the current process environment.
# If `.env` does not exist, `load_dotenv(...)` simply does nothing, which is safe.
load_dotenv(EnvPath)


# Define a small configuration class used by the rest of the project.
class Config:
    """
    Small configuration reader for the whole application.

    What this class stores:
    - `self.Path`: the full path to the YAML file being used.
    - `self.Data`: the parsed YAML data as a Python dictionary.

    Why this class is intentionally small:
    - A simple project is easier to debug than a "smart" config system.
    - Every runtime file can create `Config()` and ask for exactly the setting it needs.
    """

    # `__init__` is the Python constructor.
    # Python calls it automatically when we create an object like `Config()`.
    def __init__(self, Path=None):
        """
        Create a Config object and load YAML settings.

        Parameters:
        - `Path`: an optional custom path to a YAML file.

        How this works:
        - If the caller does not pass a path, this method uses `config.yml` in the project root.
        - Then it reads the YAML file and stores the parsed result in `self.Data`.
        """

        # If the caller did not pass a custom YAML path, use the default `config.yml`.
        if Path is None:
            Path = os.path.join(BaseDir, "config.yml")

        # Save the selected YAML path on the object so other methods can inspect it if needed.
        self.Path = Path

        # Load the YAML file and store the parsed dictionary on the object.
        self.Data = self.LoadYaml(Path)

    # Define a method that reads one YAML file and returns a Python dictionary.
    def LoadYaml(self, Path):
        """
        Read a YAML file and return its contents.

        Parameters:
        - `Path`: full path to the YAML file.

        Python syntax notes:
        - `with open(...) as File:` opens a file and closes it automatically when the block ends.
        - `yaml.safe_load(...)` converts YAML text into Python data safely.
        """

        # If the YAML file does not exist, return an empty dictionary instead of crashing.
        if not os.path.exists(Path):
            return {}

        # Open the YAML file using UTF-8 text encoding.
        with open(Path, "r", encoding="utf-8") as File:

            # Parse the YAML text.
            # If the file is empty, `yaml.safe_load(...)` returns `None`,
            # so `or {}` makes sure we still return a dictionary.
            return yaml.safe_load(File) or {}

    # Define a method that reads a normal, non-secret config value from YAML.
    def Get(self, KeyPath, Default=None):
        """
        Read one nested YAML value using dot notation.

        Example:
        - `Get("voice.backend", "local")`

        How this works:
        - Split `"voice.backend"` into `["voice", "backend"]`.
        - Walk through the nested dictionary one key at a time.
        - If any key is missing, return the provided default value.
        """

        # Start from the full YAML dictionary.
        Current = self.Data

        # `split(".")` breaks a string like `"voice.backend"` into separate pieces.
        for Key in KeyPath.split("."):

            # If the current level is not a dictionary, the path cannot continue safely.
            if not isinstance(Current, dict):
                return Default

            # If the next key is missing, return the default value instead of crashing.
            if Key not in Current:
                return Default

            # Move one level deeper into the nested dictionary.
            Current = Current[Key]

        # Return the final value found at the end of the path.
        return Current

    # Define a method that reads a secret from environment variables.
    def Secret(self, Key, Default=None):
        """
        Read a secret value from the environment.

        Why this is separate from `Get(...)`:
        - Secrets such as API keys should not live inside `config.yml`.
        - `.env` values are loaded into the environment, so `os.getenv(...)` can read them.
        """

        # Return the environment value if it exists; otherwise return the caller's default.
        return os.getenv(Key, Default)

    # Define a helper that turns config paths into absolute paths.
    def ResolvePath(self, Value, Default=None):
        """
        Convert a possibly-relative path into an absolute project path.

        Parameters:
        - `Value`: the path from config or caller input.
        - `Default`: fallback value if `Value` is empty.

        How this works:
        - If the caller passed nothing, use the default.
        - If the path is already absolute, keep it.
        - If the path is relative, join it to the project root folder.
        """

        # If `Value` is empty or false-like, use the provided default instead.
        if not Value:
            Value = Default

        # If we still do not have a usable path, return `None`.
        if not Value:
            return None

        # If the path is already absolute, return it unchanged.
        if os.path.isabs(Value):
            return Value

        # Otherwise join the relative path to the project root and return the absolute result.
        return os.path.join(BaseDir, Value)
