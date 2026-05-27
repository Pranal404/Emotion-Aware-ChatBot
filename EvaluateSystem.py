"""
Build the final system evaluation report.

What this file does:
1. It reads CNN emotion-model metrics from `emotion_metrics.json`.
2. It reads live LLM metrics from `llm_live_metrics.json`.
3. It calculates the final simplified CNN score.
4. It uses the LLM live score already calculated by `EvaluateLLMFinal.py`.
5. It combines every CNN model with every LLM model.
6. It ranks all possible full-system combinations.
7. It saves a CSV table and a readable text report.

Final scoring used here:
- CNN Score = 0.70 * Macro F1 + 0.30 * normalized FPS
- LLM Score = 0.60 * user rating + 0.25 * completion rate + 0.15 * response speed
- Final System Score = 0.50 * CNN Score + 0.50 * LLM Score

Why this file exists:
- CNN evaluation and LLM evaluation are separate experiments.
- The final project needs one clear answer: which CNN + LLM combination is best.
- Keeping the formula simple makes the report easier to defend.

Important Python syntax used here:
- `def Name(...):` defines a reusable function.
- `for Item in Items:` repeats code for every item.
- `with open(...) as File:` opens files safely.
- `list.sort(...)` sorts results in-place.
- `dict.get("key", default)` reads dictionary values safely.
"""

# Import `argparse` so the output folder can be changed from the terminal.
import argparse

# Import `csv` so final system scores can be saved in spreadsheet-friendly format.
import csv

# Import `json` so prior evaluation outputs can be loaded.
import json

# Import `os` so file paths and folders can be handled safely.
import os


def EnsureDirectory(FolderPath):
    """
    Create a folder if it does not already exist.
    """

    # Create the folder and any missing parent folders.
    os.makedirs(FolderPath, exist_ok=True)


def LoadJson(FilePath):
    """
    Load a JSON file if it exists.
    """

    # Return an empty list when the file does not exist.
    if not os.path.exists(FilePath):
        return []

    # Open the JSON file as text.
    with open(FilePath, "r", encoding="utf-8") as File:

        # Parse JSON into Python data.
        return json.load(File)


def SafeDivide(Numerator, Denominator):
    """
    Divide safely and return zero when the denominator is zero.
    """

    # Avoid division by zero.
    if Denominator == 0:
        return 0.0

    # Return normal division.
    return Numerator / Denominator


def ScoreEmotionModels(EmotionResults):
    """
    Add final CNN score to each emotion model.
    """

    # Find the fastest evaluated model so FPS can be normalized.
    MaxFps = max([float(Result.get("fps", 0.0)) for Result in EmotionResults] or [1.0])

    # Avoid divide-by-zero when all FPS values are zero.
    if MaxFps <= 0:
        MaxFps = 1.0

    # Loop through each emotion model result.
    for Result in EmotionResults:

        # Read Macro F1 because it is the final quality metric for CNN classification.
        MacroF1 = float(Result.get("macrof1", 0.0))

        # Normalize FPS relative to the fastest model.
        FpsScore = SafeDivide(float(Result.get("fps", 0.0)), MaxFps)

        # Store normalized FPS for transparency.
        Result["fpsscore"] = FpsScore

        # Calculate final CNN score.
        Result["cnnscore"] = 0.70 * MacroF1 + 0.30 * FpsScore

    # Sort best CNN score first.
    EmotionResults.sort(key=lambda Row: Row.get("cnnscore", 0.0), reverse=True)

    # Return updated results.
    return EmotionResults


def ScoreLlmModels(LlmResults):
    """
    Ensure each LLM model has a final LLM score.
    """

    # Loop through each LLM result.
    for Result in LlmResults:

        # If EvaluateLLMFinal.py already saved llmscore, keep it.
        if "llmscore" in Result:
            continue

        # Convert average rating to zero-to-one.
        RatingScore = SafeDivide(float(Result.get("averagerating", 0.0)), 5.0)

        # Read completion rate.
        CompletionRate = float(Result.get("completionrate", 0.0))

        # Read response speed score.
        ResponseSpeedScore = float(Result.get("responsespeedscore", 0.0))

        # Calculate final LLM score.
        Result["llmscore"] = 0.60 * RatingScore + 0.25 * CompletionRate + 0.15 * ResponseSpeedScore

    # Sort best LLM score first.
    LlmResults.sort(key=lambda Row: Row.get("llmscore", 0.0), reverse=True)

    # Return updated results.
    return LlmResults


def BuildSystemPairs(EmotionResults, LlmResults):
    """
    Combine every CNN model with every LLM model.
    """

    # Create empty list for all pair combinations.
    Pairs = []

    # Loop through CNN emotion models.
    for EmotionResult in EmotionResults:

        # Loop through live-tested LLM models.
        for LlmResult in LlmResults:

            # Read CNN model name.
            EmotionName = EmotionResult.get("modelname", "unknown-cnn-model")

            # Read LLM model name.
            LlmName = LlmResult.get("modelname", "unknown-llm-model")

            # Read CNN score.
            CnnScore = float(EmotionResult.get("cnnscore", 0.0))

            # Read LLM score.
            LlmScore = float(LlmResult.get("llmscore", 0.0))

            # Calculate final system score.
            SystemScore = 0.50 * CnnScore + 0.50 * LlmScore

            # Store the pair.
            Pairs.append({
                "emotionmodel": EmotionName,
                "llmmodel": LlmName,
                "cnnscore": CnnScore,
                "llmscore": LlmScore,
                "systemscore": SystemScore,
            })

    # Sort best full system first.
    Pairs.sort(key=lambda Row: Row["systemscore"], reverse=True)

    # Return ranked pairs.
    return Pairs


def SavePairsCsv(FilePath, Pairs):
    """
    Save final full-system combinations as CSV.
    """

    # Define CSV columns.
    Columns = ["emotionmodel", "llmmodel", "cnnscore", "llmscore", "systemscore"]

    # Open CSV file for writing.
    with open(FilePath, "w", newline="", encoding="utf-8") as File:

        # Create dictionary writer.
        Writer = csv.DictWriter(File, fieldnames=Columns)

        # Write header row.
        Writer.writeheader()

        # Write all pair rows.
        Writer.writerows(Pairs)


def BuildReportText(EmotionResults, LlmResults, Pairs):
    """
    Build a readable final evaluation report.
    """

    # Create an empty list of report lines.
    Lines = []

    # Add report title.
    Lines.append("Emotion-Aware Journaling Assistant Final Evaluation")

    # Add separator.
    Lines.append("=" * 60)

    # Add blank line.
    Lines.append("")

    # Add CNN section title.
    Lines.append("CNN emotion model ranking")

    # Loop through CNN models.
    for Result in EmotionResults:

        # Add one CNN summary line.
        Lines.append(
            f"- {Result.get('modelname')}: "
            f"macroF1={float(Result.get('macrof1', 0.0)):.4f}, "
            f"fps={float(Result.get('fps', 0.0)):.2f}, "
            f"cnnScore={float(Result.get('cnnscore', 0.0)):.4f}"
        )

    # Add blank line.
    Lines.append("")

    # Add LLM section title.
    Lines.append("Live LLM model ranking")

    # Loop through LLM models.
    for Result in LlmResults:

        # Add one LLM summary line.
        Lines.append(
            f"- {Result.get('modelname')}: "
            f"rating={float(Result.get('averagerating', 0.0)):.2f}/5, "
            f"completion={float(Result.get('completionrate', 0.0)):.2f}, "
            f"response={float(Result.get('averageresponsetime', 0.0)):.2f}s, "
            f"llmScore={float(Result.get('llmscore', 0.0)):.4f}"
        )

    # Add blank line.
    Lines.append("")

    # Add final system section title.
    Lines.append("Best full-system combinations")

    # Loop through top five system combinations.
    for Pair in Pairs[:5]:

        # Add one final pair summary line.
        Lines.append(
            f"- {Pair['emotionmodel']} + {Pair['llmmodel']}: "
            f"systemScore={Pair['systemscore']:.4f}"
        )

    # Add blank line.
    Lines.append("")

    # Add formula section title.
    Lines.append("Final scoring formula")

    # Add CNN formula.
    Lines.append("- CNN Score = 0.70 * Macro F1 + 0.30 * normalized FPS")

    # Add LLM formula.
    Lines.append("- LLM Score = 0.60 * user rating + 0.25 * completion rate + 0.15 * response speed")

    # Add system formula.
    Lines.append("- Final System Score = 0.50 * CNN Score + 0.50 * LLM Score")

    # Join lines into one text block.
    return "\n".join(Lines)


def SaveReport(FilePath, Text):
    """
    Save the readable final report.
    """

    # Open report file for writing.
    with open(FilePath, "w", encoding="utf-8") as File:

        # Write the report text.
        File.write(Text)


def ParseArguments():
    """
    Read terminal arguments.
    """

    # Create argument parser.
    Parser = argparse.ArgumentParser(description="Build final system evaluation report.")

    # Add output folder option.
    Parser.add_argument("--output", default="Results/evaluation", help="Folder containing evaluation files and receiving the report.")

    # Return parsed arguments.
    return Parser.parse_args()


def Main():
    """
    Run final system evaluation.
    """

    # Read terminal arguments.
    Arguments = ParseArguments()

    # Create output folder if missing.
    EnsureDirectory(Arguments.output)

    # Load CNN emotion metrics.
    EmotionResults = LoadJson(os.path.join(Arguments.output, "emotion_metrics.json"))

    # Load live LLM metrics.
    LlmResults = LoadJson(os.path.join(Arguments.output, "llm_live_metrics.json"))

    # Stop clearly if CNN evaluation has not been run.
    if not EmotionResults:
        raise SystemExit("Missing emotion_metrics.json. Run EvaluateEmotionModels.py first.")

    # Stop clearly if live LLM evaluation has not been run.
    if not LlmResults:
        raise SystemExit("Missing llm_live_metrics.json. Run EvaluateLLMFinal.py after recording live LLM sessions.")

    # Add final CNN scores.
    EmotionResults = ScoreEmotionModels(EmotionResults)

    # Add final LLM scores.
    LlmResults = ScoreLlmModels(LlmResults)

    # Build final CNN + LLM combinations.
    Pairs = BuildSystemPairs(EmotionResults, LlmResults)

    # Save final system CSV.
    SavePairsCsv(os.path.join(Arguments.output, "system_comparison.csv"), Pairs)

    # Build readable report.
    ReportText = BuildReportText(EmotionResults, LlmResults, Pairs)

    # Save readable report.
    SaveReport(os.path.join(Arguments.output, "final_system_report.txt"), ReportText)

    # Print report so terminal users can see it immediately.
    print(ReportText)

    # Print output folder.
    print(f"\nSystem evaluation saved to: {Arguments.output}")


# Run main only when this file is executed directly.
if __name__ == "__main__":
    Main()
