"""
Evaluate LLM models from real saved live journal sessions.

What this file does:
1. It reads every `live_session_*.json` file saved by the GUI when `Evaluate LLM` is enabled.
2. It groups those sessions by the LLM model name recorded inside each session.
3. It computes only the final minimum live LLM metrics:
   - average user rating
   - session completion rate
   - average response time
4. It converts those metrics into one normalized LLM score.
5. It saves CSV, JSON, and one line graph for report/presentation use.

Why this file exists:
- Static scripted LLM prompts did not separate models clearly.
- Our project is about real adaptive journaling, so LLM quality is better judged from live sessions.
- This file keeps live LLM evaluation separate from the GUI so the app stays simple.

Important Python syntax used here:
- `def Name(...):` defines a reusable function.
- `for Item in Items:` loops through every item in a list.
- `with open(...) as File:` opens a file and closes it safely.
- `dict.get("key", default)` reads a dictionary value without crashing if the key is missing.
- `json.dump(...)` saves Python dictionaries/lists into JSON files.
"""

# Import `argparse` so input/output folders can be changed from the terminal.
import argparse

# Import `csv` so final metrics can be saved in spreadsheet-friendly format.
import csv

# Import `glob` so many live-session JSON files can be found with one pattern.
import glob

# Import `json` so live-session files can be loaded and summary files can be saved.
import json

# Import `os` so paths and folders can be handled safely.
import os

# Import `textwrap` so long graph labels can be wrapped without diagonal text.
import textwrap

# Store Matplotlib cache files in `/tmp` so chart generation works from terminal or GUI contexts.
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

# Import matplotlib so the script can create charts.
import matplotlib

# Use the non-GUI backend because this script saves images instead of opening windows.
matplotlib.use("Agg")

# Import pyplot for drawing the final line graph.
import matplotlib.pyplot as plt


def EnsureDirectory(FolderPath):
    """
    Create a folder if it does not already exist.
    """

    # Create the folder and any missing parent folders.
    os.makedirs(FolderPath, exist_ok=True)


def LoadJson(FilePath):
    """
    Load one JSON file and return its Python data.
    """

    # Open the JSON file as text.
    with open(FilePath, "r", encoding="utf-8") as File:

        # Parse JSON into Python dictionaries/lists.
        return json.load(File)


def SaveJson(FilePath, Data):
    """
    Save Python data as readable JSON.
    """

    # Open the output file for writing.
    with open(FilePath, "w", encoding="utf-8") as File:

        # Save the data with indentation so humans can inspect it.
        json.dump(Data, File, indent=2)


def SafeDivide(Numerator, Denominator):
    """
    Divide safely and return zero when the denominator is zero.
    """

    # Avoid division by zero.
    if Denominator == 0:
        return 0.0

    # Return normal division.
    return Numerator / Denominator


def FindSessionFiles(InputFolder):
    """
    Find all live-session JSON files in the evaluation folder.
    """

    # Build the file pattern used by LiveEvaluation.py.
    Pattern = os.path.join(InputFolder, "live_session_*.json")

    # Return files in stable sorted order.
    return sorted(glob.glob(Pattern))


def ReadSessions(InputFolder):
    """
    Load every live-session JSON file.
    """

    # Create an empty list for loaded sessions.
    Sessions = []

    # Loop through every matching file.
    for FilePath in FindSessionFiles(InputFolder):

        # Load the JSON file.
        Data = LoadJson(FilePath)

        # Store the source path for traceability.
        Data["sourcepath"] = FilePath

        # Add the loaded session to the list.
        Sessions.append(Data)

    # Return all loaded sessions.
    return Sessions


def GroupByLlm(Sessions):
    """
    Group live sessions by LLM model name.
    """

    # Create an empty dictionary where each key is one model name.
    Groups = {}

    # Loop through every live session.
    for Session in Sessions:

        # Read the LLM model name from the session file.
        ModelName = Session.get("llmmodel", "unknown-llm-model")

        # Create a list for this model if it does not already exist.
        Groups.setdefault(ModelName, [])

        # Add this session to the matching model group.
        Groups[ModelName].append(Session)

    # Return grouped sessions.
    return Groups


def Average(Values):
    """
    Return the average of a list, or zero for an empty list.
    """

    # Return zero when there are no values.
    if not Values:
        return 0.0

    # Return arithmetic mean.
    return sum(Values) / len(Values)


def BuildModelMetric(ModelName, Sessions):
    """
    Calculate final live LLM metrics for one model.
    """

    # Count how many live sessions used this model.
    SessionCount = len(Sessions)

    # Collect user ratings that were actually provided.
    Ratings = [float(Session.get("userrating")) for Session in Sessions if Session.get("userrating") not in [None, ""]]

    # Calculate raw average rating out of five.
    AverageRating = Average(Ratings)

    # Convert rating to a zero-to-one score.
    RatingScore = SafeDivide(AverageRating, 5.0)

    # Count completed sessions.
    CompletedCount = sum(1 for Session in Sessions if Session.get("sessioncompleted", False))

    # Calculate completion rate from zero to one.
    CompletionRate = SafeDivide(CompletedCount, SessionCount)

    # Collect average LLM response seconds from each session.
    ResponseTimes = [float(Session.get("averagellmseconds", 0.0)) for Session in Sessions]

    # Calculate mean response time.
    AverageResponseSeconds = Average(ResponseTimes)

    # Convert response speed into a zero-to-one score where ten seconds or slower becomes zero.
    ResponseSpeedScore = 1.0 - min(AverageResponseSeconds / 10.0, 1.0)

    # Calculate final live LLM score from the boiled-down metric formula.
    LlmScore = 0.60 * RatingScore + 0.25 * CompletionRate + 0.15 * ResponseSpeedScore

    # Return the model-level metric row.
    return {
        "modelname": ModelName,
        "sessioncount": SessionCount,
        "ratedsessioncount": len(Ratings),
        "averagerating": AverageRating,
        "ratingscore": RatingScore,
        "completionrate": CompletionRate,
        "averageresponsetime": AverageResponseSeconds,
        "responsespeedscore": ResponseSpeedScore,
        "llmscore": LlmScore,
    }


def BuildMetrics(Sessions):
    """
    Build live LLM metrics for every model found in the session files.
    """

    # Group sessions by LLM model.
    Groups = GroupByLlm(Sessions)

    # Create an empty result list.
    Results = []

    # Loop through each model group.
    for ModelName, ModelSessions in Groups.items():

        # Calculate this model's metrics.
        Metric = BuildModelMetric(ModelName, ModelSessions)

        # Add the metric row to the result list.
        Results.append(Metric)

    # Sort best LLM score first.
    Results.sort(key=lambda Row: Row["llmscore"], reverse=True)

    # Return sorted metrics.
    return Results


def SaveCsv(FilePath, Results):
    """
    Save final LLM live metrics as CSV.
    """

    # Define the CSV columns.
    Columns = [
        "modelname",
        "sessioncount",
        "ratedsessioncount",
        "averagerating",
        "completionrate",
        "averageresponsetime",
        "llmscore",
    ]

    # Open CSV file for writing.
    with open(FilePath, "w", newline="", encoding="utf-8") as File:

        # Create a dictionary writer.
        Writer = csv.DictWriter(File, fieldnames=Columns)

        # Write the header row.
        Writer.writeheader()

        # Loop through model metrics.
        for Result in Results:

            # Keep only CSV columns.
            Row = {Column: Result.get(Column, "") for Column in Columns}

            # Write one row.
            Writer.writerow(Row)


def WrapLabel(Text, MaxWidth=18, MaxLines=2):
    """
    Wrap long graph labels into one or two straight lines.
    """

    # Convert label to string.
    Text = str(Text)

    # Split text into wrapped lines.
    Lines = textwrap.wrap(Text, width=MaxWidth)

    # Return original text if wrapping produced nothing.
    if not Lines:
        return Text

    # Shorten labels that would need too many lines.
    if len(Lines) > MaxLines:

        # Keep only allowed lines.
        Lines = Lines[:MaxLines]

        # Add ellipsis to the last line.
        Lines[-1] = Lines[-1].rstrip(".") + "..."

    # Join lines vertically.
    return "\n".join(Lines)


def DrawLineChart(FilePath, Results):
    """
    Draw one final live LLM comparison line chart.
    """

    # Stop if there are no results.
    if not Results:
        return

    # Collect model names.
    Names = [Result["modelname"] for Result in Results]

    # Wrap long model names.
    Labels = [WrapLabel(Name) for Name in Names]

    # Create numeric x positions.
    Positions = list(range(len(Names)))

    # Create figure.
    plt.figure(figsize=(max(9, len(Names) * 2.4), 5))

    # Draw user rating score line.
    plt.plot(Positions, [Result["ratingscore"] for Result in Results], marker="o", linewidth=2, label="user rating")

    # Draw completion rate line.
    plt.plot(Positions, [Result["completionrate"] for Result in Results], marker="o", linewidth=2, label="completion rate")

    # Draw response speed line.
    plt.plot(Positions, [Result["responsespeedscore"] for Result in Results], marker="o", linewidth=2, label="response speed")

    # Draw final LLM score line.
    plt.plot(Positions, [Result["llmscore"] for Result in Results], marker="o", linewidth=3, label="LLM score")

    # Add chart title.
    plt.title("Live LLM Evaluation")

    # Add y-axis label.
    plt.ylabel("Normalized score")

    # Set y-axis range.
    plt.ylim(0, 1.05)

    # Apply straight wrapped x labels.
    plt.xticks(Positions, Labels, rotation=0, ha="center")

    # Add legend.
    plt.legend(fontsize=8)

    # Add grid.
    plt.grid(alpha=0.25)

    # Leave room for wrapped labels.
    plt.subplots_adjust(bottom=0.22)

    # Tighten layout.
    plt.tight_layout()

    # Save image.
    plt.savefig(FilePath)

    # Close figure.
    plt.close()


def ParseArguments():
    """
    Read terminal arguments.
    """

    # Create argument parser.
    Parser = argparse.ArgumentParser(description="Evaluate live LLM sessions.")

    # Add input folder option.
    Parser.add_argument("--input", default="Results/evaluation", help="Folder containing live_session_*.json files.")

    # Add output folder option.
    Parser.add_argument("--output", default="Results/evaluation", help="Folder where LLM live metrics will be saved.")

    # Return parsed arguments.
    return Parser.parse_args()


def Main():
    """
    Run the complete live LLM evaluation.
    """

    # Read terminal arguments.
    Arguments = ParseArguments()

    # Create output folder.
    EnsureDirectory(Arguments.output)

    # Load live sessions.
    Sessions = ReadSessions(Arguments.input)

    # Stop clearly if no sessions exist.
    if not Sessions:
        raise SystemExit(f"No live_session_*.json files found in: {Arguments.input}")

    # Build model metrics.
    Results = BuildMetrics(Sessions)

    # Save detailed JSON.
    SaveJson(os.path.join(Arguments.output, "llm_live_metrics.json"), Results)

    # Save CSV summary.
    SaveCsv(os.path.join(Arguments.output, "llm_live_metrics.csv"), Results)

    # Save line chart.
    DrawLineChart(os.path.join(Arguments.output, "llm_live_comparison_line.png"), Results)

    # Print compact summary.
    for Result in Results:

        # Print one line per model.
        print(
            f"{Result['modelname']}: "
            f"rating={Result['averagerating']:.2f}/5, "
            f"completion={Result['completionrate']:.2f}, "
            f"response={Result['averageresponsetime']:.2f}s, "
            f"llmScore={Result['llmscore']:.4f}"
        )

    # Print output folder.
    print(f"Live LLM evaluation saved to: {Arguments.output}")


# Run main only when this file is executed directly.
if __name__ == "__main__":
    Main()
