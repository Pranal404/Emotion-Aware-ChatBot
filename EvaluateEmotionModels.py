"""
Evaluate emotion-recognition checkpoints and generate comparison files.

How this file works:
1. It reads a validation dataset folder where each subfolder name is an emotion label.
2. It loads each configured emotion checkpoint with the existing `Inference.py` helper.
3. It predicts every validation image with every checkpoint.
4. It computes the final boiled-down metrics: macro F1, inference FPS, and confusion matrix.
5. It saves machine-readable results as CSV and JSON.
6. It saves a small report-friendly chart set:
   - one dataset class-distribution line graph
   - one emotion-model comparison line graph
   - one train/validation accuracy line graph when training metadata exists
   - one confusion matrix per model

Why this file exists:
- The GUI journaling app tests the integrated user experience.
- This file tests the emotion model itself in a repeatable and measurable way.
- Keeping evaluation separate prevents the normal GUI session from becoming slow or unstable.

Important Python syntax used here:
- `def Name(...):` defines a reusable function.
- `for Item in Items:` repeats code for every item in a list.
- `with open(...) as File:` opens a file and closes it automatically afterward.
- `if Condition:` runs code only when the condition is true.
- `return Value` sends one result back to the caller.
"""

# Import `argparse` so the dataset path and model list can be changed from the terminal.
import argparse

# Import `csv` so summary metrics can be saved in spreadsheet-friendly format.
import csv

# Import `json` so complete results can be saved with nested dictionaries.
import json

# Import `os` so paths, folders, and file sizes can be handled safely.
import os

# Import `textwrap` so long graph labels can be split into readable two-line labels.
import textwrap

# Store Matplotlib cache files in `/tmp` so the GUI does not depend on user config-folder permissions.
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

# Import `time` so inference latency can be measured.
import time

# Import `cv2` so validation images can be loaded in the same OpenCV format used by the webcam.
import cv2

# Tell matplotlib to use a non-GUI backend before importing pyplot.
import matplotlib

# Select the `Agg` backend because evaluation may run from terminal or GUI background threads.
matplotlib.use("Agg")

# Import pyplot for line graphs and confusion-matrix images.
import matplotlib.pyplot as plt

# Import the project inference helper so model loading stays consistent with runtime inference.
from Inference import ClassNames, Inferencer


# Store the default model list used when the user does not pass custom models.
DefaultModels = [
    ("convnext-pico-original-best", "Modelweights/convnextv2/checkpoints/best.pt"),
    ("convnext-pico-80-20-best", "Modelweights/convnextv2/checkpoints80-20/best.pt"),
    ("convnext-pico-80-20-freeze-best", "Modelweights/convnextv2/checkpoints80-20freeze/best.pt"),
    ("convnextv2-tiny-best", "Modelweights/convnextv2tiny/best.pt"),
    ("efficientnet-b0-best", "Modelweights/efficientnetb0 weights/best.pt"),
    ("resnet18-best", "Modelweights/resnet18weights/best.pt"),
]


# Store valid image extensions so non-image files are ignored.
ImageExtensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def EnsureDirectory(FolderPath):
    """
    Create a folder if it does not already exist.
    """

    # Create the folder and any missing parent folders.
    os.makedirs(FolderPath, exist_ok=True)


def SafeModelName(ModelName):
    """
    Convert one model name into a safe folder/file name.
    """

    # Replace common path separators and spaces with hyphens.
    SafeName = str(ModelName).replace("/", "-").replace("\\", "-").replace(" ", "-")

    # Replace colons because some operating systems dislike them in file names.
    SafeName = SafeName.replace(":", "-")

    # Return the cleaned name.
    return SafeName


def FindImages(DatasetPath):
    """
    Find validation images inside class-name subfolders.
    """

    # Create an empty list that will hold `(image path, label name)` pairs.
    ImageRows = []

    # Loop through each known class label in the fixed training order.
    for Label in ClassNames:

        # Build the expected folder path for this label.
        LabelFolder = os.path.join(DatasetPath, Label)

        # Skip this label if the folder does not exist.
        if not os.path.isdir(LabelFolder):
            continue

        # Walk through all files under this label folder.
        for Root, FolderNames, FileNames in os.walk(LabelFolder):

            # Sort folder names in-place so repeated runs use stable traversal order.
            FolderNames.sort()

            # Loop through sorted file names for stable evaluation order.
            for FileName in sorted(FileNames):

                # Split the file name into base name and extension.
                Extension = os.path.splitext(FileName)[1].lower()

                # Skip files that are not recognized image formats.
                if Extension not in ImageExtensions:
                    continue

                # Store the full file path and the true label.
                ImageRows.append((os.path.join(Root, FileName), Label))

    # Return the complete image list.
    return ImageRows


def CountDatasetClasses(ImageRows):
    """
    Count how many validation images exist for each emotion class.
    """

    # Start every class at zero so missing classes still appear in the chart.
    Counts = {Label: 0 for Label in ClassNames}

    # Loop through each image row.
    for ImagePath, Label in ImageRows:

        # Add one image count to the matching label.
        Counts[Label] = Counts.get(Label, 0) + 1

    # Return the class-count dictionary.
    return Counts


def ParseModels(ModelText):
    """
    Convert a simple `name=path,name=path` string into a model list.
    """

    # If no custom model text was provided, return the default models.
    if not ModelText:
        return list(DefaultModels)

    # Create an empty list for parsed model pairs.
    Models = []

    # Split the text by commas so each piece should describe one model.
    for Piece in ModelText.split(","):

        # Remove surrounding whitespace from this piece.
        Piece = Piece.strip()

        # Skip empty pieces.
        if not Piece:
            continue

        # Require the `name=path` format so labels and paths are unambiguous.
        if "=" not in Piece:
            raise ValueError("Model format must be: name=path,name=path")

        # Split only once because paths might theoretically contain equals signs.
        Name, Path = Piece.split("=", 1)

        # Store the cleaned model name and path.
        Models.append((Name.strip(), Path.strip()))

    # Return the parsed models.
    return Models


def SafeDivide(Numerator, Denominator):
    """
    Divide numbers while safely returning zero when the denominator is zero.
    """

    # Return zero if division would be invalid.
    if Denominator == 0:
        return 0.0

    # Return normal division otherwise.
    return Numerator / Denominator


def CalculateMetrics(ConfusionMatrix, TotalImages, CorrectImages, Latencies, ModelPath):
    """
    Calculate summary metrics from one model's confusion matrix.
    """

    # Create empty dictionaries for class-level metrics.
    PerClassRecall = {}
    PerClassPrecision = {}
    PerClassF1 = {}

    # Loop through each class index and class label.
    for ClassIndex, Label in enumerate(ClassNames):

        # True positives are correct predictions for this class.
        TruePositive = ConfusionMatrix[ClassIndex][ClassIndex]

        # False negatives are samples of this true class predicted as another class.
        FalseNegative = sum(ConfusionMatrix[ClassIndex]) - TruePositive

        # False positives are samples of other true classes predicted as this class.
        FalsePositive = sum(Row[ClassIndex] for Row in ConfusionMatrix) - TruePositive

        # Recall measures how many real samples of this class were found.
        Recall = SafeDivide(TruePositive, TruePositive + FalseNegative)

        # Precision measures how many predictions of this class were correct.
        Precision = SafeDivide(TruePositive, TruePositive + FalsePositive)

        # F1 combines precision and recall into one balanced class score.
        F1 = SafeDivide(2 * Precision * Recall, Precision + Recall)

        # Store the class recall.
        PerClassRecall[Label] = Recall

        # Store the class precision.
        PerClassPrecision[Label] = Precision

        # Store the class F1 score.
        PerClassF1[Label] = F1

    # Compute overall accuracy.
    Accuracy = SafeDivide(CorrectImages, TotalImages)

    # Compute macro precision by averaging all class precision values equally.
    MacroPrecision = sum(PerClassPrecision.values()) / len(ClassNames)

    # Compute macro recall by averaging all class recall values equally.
    MacroRecall = sum(PerClassRecall.values()) / len(ClassNames)

    # Compute macro F1 by averaging all class F1 values equally.
    MacroF1 = sum(PerClassF1.values()) / len(ClassNames)

    # Compute average inference time per image.
    AverageLatency = sum(Latencies) / len(Latencies) if Latencies else 0.0

    # Convert average latency into frames per second.
    FramesPerSecond = SafeDivide(1.0, AverageLatency)

    # Read model size in megabytes if the file exists.
    ModelSizeMb = os.path.getsize(ModelPath) / (1024 * 1024) if os.path.exists(ModelPath) else 0.0

    # Return all metrics in one dictionary.
    return {
        "accuracy": Accuracy,
        "macroprecision": MacroPrecision,
        "macrorecall": MacroRecall,
        "macrof1": MacroF1,
        "averagelatencysec": AverageLatency,
        "fps": FramesPerSecond,
        "modelsizemb": ModelSizeMb,
        "perclassrecall": PerClassRecall,
        "perclassprecision": PerClassPrecision,
        "perclassf1": PerClassF1,
    }


def EvaluateOneModel(ModelName, ModelPath, ImageRows):
    """
    Evaluate one checkpoint on the full validation image list.
    """

    # Print progress so terminal and GUI users can see what is happening.
    print(f"Evaluating emotion model: {ModelName}")

    # Stop early if the checkpoint path does not exist.
    if not os.path.exists(ModelPath):
        raise FileNotFoundError(f"Checkpoint not found: {ModelPath}")

    # Load the model once before the image loop.
    Model = Inferencer(ModelPath)

    # Create an empty square confusion matrix.
    ConfusionMatrix = [[0 for Column in ClassNames] for Row in ClassNames]

    # Create a dictionary for label-to-index lookup.
    LabelToIndex = {Label: Index for Index, Label in enumerate(ClassNames)}

    # Start counters for this model.
    CorrectImages = 0
    TotalImages = 0
    Latencies = []

    # Loop through all validation images.
    for ImagePath, TrueLabel in ImageRows:

        # Read the image with OpenCV.
        ImageData = cv2.imread(ImagePath)

        # Skip unreadable images instead of crashing the whole evaluation.
        if ImageData is None:
            print(f"Skipping unreadable image: {ImagePath}")
            continue

        # Record the start time immediately before model prediction.
        StartedAt = time.perf_counter()

        # Predict the emotion class index and confidence.
        PredictedIndex, Confidence = Model.Predict(ImageData)

        # Record the end time immediately after model prediction.
        FinishedAt = time.perf_counter()

        # Store the inference duration for speed metrics.
        Latencies.append(FinishedAt - StartedAt)

        # Convert the predicted class index into a label.
        PredictedLabel = Model.ClassNames[PredictedIndex]

        # Convert labels into confusion matrix indices.
        TrueIndex = LabelToIndex[TrueLabel]
        MatrixPredictedIndex = LabelToIndex.get(PredictedLabel, PredictedIndex)

        # Count this prediction inside the confusion matrix.
        ConfusionMatrix[TrueIndex][MatrixPredictedIndex] += 1

        # Count one evaluated image.
        TotalImages += 1

        # Count a correct image when predicted and true labels match.
        if PredictedLabel == TrueLabel:
            CorrectImages += 1

    # Calculate summary metrics after all images are processed.
    Metrics = CalculateMetrics(ConfusionMatrix, TotalImages, CorrectImages, Latencies, ModelPath)

    # Add identifying information to the metrics dictionary.
    Metrics["modelname"] = ModelName
    Metrics["modelpath"] = ModelPath
    Metrics["totalimages"] = TotalImages
    Metrics["correctimages"] = CorrectImages
    Metrics["confusionmatrix"] = ConfusionMatrix

    # Return the completed metrics dictionary.
    return Metrics


def SaveJson(OutputPath, Data):
    """
    Save nested result data as JSON.
    """

    # Open the target file for writing text.
    with open(OutputPath, "w", encoding="utf-8") as File:

        # Write readable indented JSON.
        json.dump(Data, File, indent=2)


def SaveCsv(OutputPath, Results):
    """
    Save one flat CSV row per model.
    """

    # Define the fixed CSV columns.
    Columns = [
        "modelname",
        "modelpath",
        "totalimages",
        "macrof1",
        "averagelatencysec",
        "fps",
    ]

    # Open the CSV file for writing.
    with open(OutputPath, "w", newline="", encoding="utf-8") as File:

        # Create a dictionary-based CSV writer.
        Writer = csv.DictWriter(File, fieldnames=Columns)

        # Write the header row.
        Writer.writeheader()

        # Write one row per model.
        for Result in Results:

            # Keep only the final flat columns in this CSV.
            Row = {Column: Result.get(Column, "") for Column in Columns}

            # Write the row.
            Writer.writerow(Row)


def SaveSingleModelCsv(OutputPath, Result):
    """
    Save one model's final metrics into its own CSV file.
    """

    # Reuse the normal CSV writer by passing a one-item list.
    SaveCsv(OutputPath, [Result])


def BuildComparativeMetrics(Results):
    """
    Add one final comparative CNN score to every model.

    Formula:
    CNN Score = 0.70 * Macro F1 + 0.30 * normalized FPS
    """

    # Find the fastest model so FPS can be normalized between zero and one.
    MaxFps = max([Result.get("fps", 0.0) for Result in Results] or [1.0])

    # Avoid divide-by-zero if no valid FPS exists.
    if MaxFps <= 0:
        MaxFps = 1.0

    # Create an empty list for scored results.
    ComparativeResults = []

    # Loop through every model result.
    for Result in Results:

        # Copy the result so the original detailed dictionary stays available.
        Row = dict(Result)

        # Calculate normalized FPS.
        FpsScore = SafeDivide(Row.get("fps", 0.0), MaxFps)

        # Store normalized FPS score.
        Row["fpsscore"] = FpsScore

        # Calculate the final comparative CNN score.
        Row["cnnscore"] = 0.70 * Row.get("macrof1", 0.0) + 0.30 * FpsScore

        # Add the scored row.
        ComparativeResults.append(Row)

    # Sort best CNN score first.
    ComparativeResults.sort(key=lambda Row: Row.get("cnnscore", 0.0), reverse=True)

    # Return scored and sorted model results.
    return ComparativeResults


def SaveComparativeCsv(OutputPath, Results):
    """
    Save the combined comparative model metrics as CSV.
    """

    # Define columns for the final comparison file.
    Columns = [
        "modelname",
        "modelpath",
        "totalimages",
        "macrof1",
        "fps",
        "fpsscore",
        "cnnscore",
    ]

    # Open the CSV file for writing.
    with open(OutputPath, "w", newline="", encoding="utf-8") as File:

        # Create CSV writer.
        Writer = csv.DictWriter(File, fieldnames=Columns)

        # Write header row.
        Writer.writeheader()

        # Loop through comparative results.
        for Result in Results:

            # Keep only comparison columns.
            Row = {Column: Result.get(Column, "") for Column in Columns}

            # Write one model row.
            Writer.writerow(Row)


def WrapLabel(Text, MaxWidth=16, MaxLines=2):
    """
    Convert a long graph label into one or two straight readable lines.

    Why:
    - Diagonal labels look messy in the report.
    - Two-line labels keep the graph readable without rotating text.
    """

    # Convert the label into a normal string.
    Text = str(Text)

    # Split the label into pieces no wider than `MaxWidth`.
    Lines = textwrap.wrap(Text, width=MaxWidth)

    # If wrapping produced no lines, return the original text.
    if not Lines:
        return Text

    # If the label needs too many lines, keep only the first allowed lines.
    if len(Lines) > MaxLines:

        # Keep the allowed number of lines.
        Lines = Lines[:MaxLines]

        # Add ellipsis to show the label was shortened.
        Lines[-1] = Lines[-1].rstrip(".") + "..."

    # Join the lines with newline characters so Matplotlib prints them stacked.
    return "\n".join(Lines)


def WrapLabels(Labels, MaxWidth=16, MaxLines=2):
    """
    Wrap every graph label in a list.
    """

    # Return one wrapped label for every input label.
    return [WrapLabel(Label, MaxWidth, MaxLines) for Label in Labels]


def ReadJsonFile(FilePath):
    """
    Read one JSON file and return its data.
    """

    # Open the JSON file as text.
    with open(FilePath, "r", encoding="utf-8") as File:

        # Parse the JSON into Python dictionaries/lists.
        return json.load(File)


def BuildRowsFromHistoryFile(HistoryPath, ModelName):
    """
    Read a full training-history file if one exists.

    Expected flexible formats:
    - a list of epoch dictionaries
    - a dictionary containing a `history` list
    """

    # Return an empty list if the file is missing.
    if not HistoryPath or not os.path.exists(HistoryPath):
        return []

    # Load the JSON content.
    Data = ReadJsonFile(HistoryPath)

    # If the JSON is a dictionary with a history list, use that list.
    if isinstance(Data, dict) and isinstance(Data.get("history"), list):
        RawRows = Data["history"]

    # If the JSON itself is a list, use it directly.
    elif isinstance(Data, list):
        RawRows = Data

    # Otherwise the file is not a supported history format.
    else:
        return []

    # Create the normalized row list.
    Rows = []

    # Loop through each raw epoch row.
    for Row in RawRows:

        # Skip anything that is not a dictionary.
        if not isinstance(Row, dict):
            continue

        # Read the epoch number.
        Epoch = Row.get("epoch")

        # Read train accuracy from common possible key names.
        TrainAccuracy = Row.get("train_accuracy", Row.get("trainaccuracy"))

        # Read validation/test accuracy from common possible key names.
        TestAccuracy = Row.get("test_accuracy", Row.get("validation_accuracy", Row.get("testaccuracy")))

        # Skip incomplete rows.
        if Epoch is None or TrainAccuracy is None or TestAccuracy is None:
            continue

        # Store the normalized row.
        Rows.append({
            "modelname": ModelName,
            "epoch": int(Epoch),
            "trainaccuracy": float(TrainAccuracy),
            "testaccuracy": float(TestAccuracy),
        })

    # Return normalized rows.
    return Rows


def BuildRowsFromCheckpointJson(ModelName, ModelPath):
    """
    Build a small fallback training line from `best.json` and `last.json`.

    Why:
    - Older training runs did not save full epoch-by-epoch history.
    - The checkpoint sidecar JSON files still give useful best and last points.
    """

    # Get the folder containing the checkpoint.
    ModelFolder = os.path.dirname(ModelPath)

    # Create empty rows.
    Rows = []

    # Read the two sidecar files when available.
    for FileName in ["best.json", "last.json"]:

        # Build the full JSON path.
        JsonPath = os.path.join(ModelFolder, FileName)

        # Skip missing files.
        if not os.path.exists(JsonPath):
            continue

        # Load checkpoint metadata.
        Data = ReadJsonFile(JsonPath)

        # Read metrics dictionary.
        Metrics = Data.get("metrics", {})

        # Skip if metrics are missing.
        if not Metrics:
            continue

        # Store one fallback point.
        Rows.append({
            "modelname": ModelName,
            "epoch": int(Data.get("epoch", 0)),
            "trainaccuracy": float(Metrics.get("train_accuracy", 0.0)),
            "testaccuracy": float(Metrics.get("test_accuracy", 0.0)),
            "source": FileName,
        })

    # Return fallback rows.
    return Rows


def BuildBestCheckpointRows(Models):
    """
    Read best-checkpoint metadata for each model.
    """

    # Create empty row list.
    Rows = []

    # Loop through each model.
    for ModelName, ModelPath in Models:

        # Build best metadata path next to the checkpoint.
        JsonPath = os.path.join(os.path.dirname(ModelPath), "best.json")

        # Skip if best metadata does not exist.
        if not os.path.exists(JsonPath):
            continue

        # Read metadata.
        Data = ReadJsonFile(JsonPath)

        # Read metrics dictionary.
        Metrics = Data.get("metrics", {})

        # Skip if there are no metrics.
        if not Metrics:
            continue

        # Add one summary row.
        Rows.append({
            "modelname": ModelName,
            "epoch": int(Data.get("epoch", 0)),
            "trainaccuracy": float(Metrics.get("train_accuracy", 0.0)),
            "testaccuracy": float(Metrics.get("test_accuracy", 0.0)),
        })

    # Return metadata rows.
    return Rows


def BuildTrainingHistoryRows(Models, HistoryPath=None):
    """
    Build line-graph rows from full history if possible, otherwise from checkpoint metadata.
    """

    # If the user provided a history path, try that first.
    if HistoryPath:

        # Use a general label for manually provided history.
        Rows = BuildRowsFromHistoryFile(HistoryPath, "training-history")

        # Return rows if the file had usable data.
        if Rows:
            return Rows

    # Create the fallback row list.
    Rows = []

    # Loop through every evaluated model.
    for ModelName, ModelPath in Models:

        # Try a full history file next to the checkpoint.
        ModelFolder = os.path.dirname(ModelPath)
        HistoryRows = BuildRowsFromHistoryFile(
            os.path.join(ModelFolder, "training_history.json"),
            ModelName,
        )

        # If no full history exists, use best/last metadata.
        if not HistoryRows:
            HistoryRows = BuildRowsFromCheckpointJson(ModelName, ModelPath)

        # Add this model's rows.
        Rows.extend(HistoryRows)

    # Return all discovered rows.
    return Rows


def DrawLineGraph(OutputPath, XLabels, SeriesList, ChartTitle, YLabel):
    """
    Draw a simple line graph with straight wrapped labels.
    """

    # Wrap x-axis labels so long model names stay readable without diagonal text.
    WrappedLabels = WrapLabels(XLabels, MaxWidth=18, MaxLines=2)

    # Create a chart figure.
    plt.figure(figsize=(max(9, len(XLabels) * 2.4), 5))

    # Create numeric x positions so wrapped labels can be placed cleanly.
    Positions = list(range(len(XLabels)))

    # Draw every requested line series.
    for Series in SeriesList:

        # Draw one metric line.
        plt.plot(Positions, Series["values"], marker="o", linewidth=2, label=Series["label"])

    # Add the title.
    plt.title(ChartTitle)

    # Add the y-axis label.
    plt.ylabel(YLabel)

    # Keep labels straight and wrapped.
    plt.xticks(Positions, WrappedLabels, rotation=0, ha="center")

    # Add a legend when more than one metric is shown.
    if len(SeriesList) > 1:
        plt.legend(fontsize=8)

    # Add a light grid for readability.
    plt.grid(alpha=0.25)

    # Add extra bottom space for two-line labels.
    plt.subplots_adjust(bottom=0.22)

    # Tighten layout so labels are not clipped.
    plt.tight_layout()

    # Save the chart as an image.
    plt.savefig(OutputPath)

    # Close the figure to free memory.
    plt.close()


def DrawDatasetDistributionLineChart(OutputPath, DatasetCounts):
    """
    Draw dataset class distribution as a line graph.
    """

    # Use the fixed class order for the x-axis.
    Labels = list(ClassNames)

    # Read counts in fixed class order.
    Values = [DatasetCounts.get(Label, 0) for Label in Labels]

    # Draw the dataset line graph.
    DrawLineGraph(
        OutputPath,
        Labels,
        [{"label": "validation image count", "values": Values}],
        "Validation Dataset Class Distribution",
        "Image count",
    )


def DrawDatasetDistributionPieChart(OutputPath, DatasetCounts):
    """
    Draw validation dataset class distribution as a pie chart.
    """

    # Keep only classes that have at least one image.
    Labels = [Label for Label in ClassNames if DatasetCounts.get(Label, 0) > 0]

    # Read image counts for those classes.
    Values = [DatasetCounts.get(Label, 0) for Label in Labels]

    # Skip if no counts exist.
    if not Values:
        return

    # Build labels with class name and count.
    PieLabels = [f"{Label}\n{Value}" for Label, Value in zip(Labels, Values)]

    # Create figure.
    plt.figure(figsize=(8, 8))

    # Draw pie chart.
    plt.pie(
        Values,
        labels=PieLabels,
        autopct="%1.1f%%",
        startangle=90,
        counterclock=False,
        textprops={"fontsize": 9},
    )

    # Keep pie circular.
    plt.axis("equal")

    # Add title.
    plt.title("Validation Dataset Emotion Distribution")

    # Tighten layout.
    plt.tight_layout()

    # Save chart.
    plt.savefig(OutputPath)

    # Close figure.
    plt.close()


def DrawEmotionComparisonLineChart(OutputPath, Results):
    """
    Draw the final emotion-model comparison metrics in one line chart.
    """

    # Collect model names.
    Names = [Result["modelname"] for Result in Results]

    # Build normalized comparison lines.
    SeriesList = [
        {"label": "macro F1", "values": [Result.get("macrof1", 0.0) for Result in Results]},
        {"label": "FPS normalized", "values": [Result.get("fpsscore", 0.0) for Result in Results]},
        {"label": "CNN score", "values": [Result.get("cnnscore", 0.0) for Result in Results]},
    ]

    # Draw the line chart.
    DrawLineGraph(OutputPath, Names, SeriesList, "Emotion Model Comparison", "Normalized score")


def DrawColumnGraph(OutputPath, Results):
    """
    Draw a grouped column graph for the final comparative CNN metrics.
    """

    # Collect model names.
    Names = [Result["modelname"] for Result in Results]

    # Wrap labels so they stay straight and readable.
    WrappedNames = WrapLabels(Names, MaxWidth=18, MaxLines=2)

    # Create numeric positions for model groups.
    Positions = list(range(len(Names)))

    # Set the width of each metric column inside a group.
    ColumnWidth = 0.24

    # Read metric values.
    MacroF1Values = [Result.get("macrof1", 0.0) for Result in Results]
    FpsScoreValues = [Result.get("fpsscore", 0.0) for Result in Results]
    CnnScoreValues = [Result.get("cnnscore", 0.0) for Result in Results]

    # Create figure.
    plt.figure(figsize=(max(10, len(Names) * 2.6), 5.5))

    # Draw Macro F1 columns slightly left of each model position.
    plt.bar([Position - ColumnWidth for Position in Positions], MacroF1Values, width=ColumnWidth, label="Macro F1")

    # Draw normalized FPS columns at each model position.
    plt.bar(Positions, FpsScoreValues, width=ColumnWidth, label="FPS normalized")

    # Draw final CNN score columns slightly right of each model position.
    plt.bar([Position + ColumnWidth for Position in Positions], CnnScoreValues, width=ColumnWidth, label="CNN score")

    # Add title.
    plt.title("Emotion Model Comparative Metrics")

    # Add y-axis label.
    plt.ylabel("Normalized score")

    # Keep values on a zero-to-one scale.
    plt.ylim(0, 1.05)

    # Use straight wrapped x-axis labels.
    plt.xticks(Positions, WrappedNames, rotation=0, ha="center")

    # Add legend.
    plt.legend(fontsize=8)

    # Add grid for readability.
    plt.grid(axis="y", alpha=0.25)

    # Leave room for two-line model labels.
    plt.subplots_adjust(bottom=0.24)

    # Tighten layout.
    plt.tight_layout()

    # Save graph.
    plt.savefig(OutputPath)

    # Close graph.
    plt.close()


def DrawBestCheckpointAccuracyChart(OutputPath, Rows):
    """
    Draw best-checkpoint train/test accuracy as grouped columns.
    """

    # Skip if no metadata rows exist.
    if not Rows:
        print("No best checkpoint metadata found, so best-checkpoint accuracy chart was skipped.")
        return

    # Collect model names.
    Names = [Row["modelname"] for Row in Rows]

    # Wrap model labels.
    WrappedNames = WrapLabels(Names, MaxWidth=18, MaxLines=2)

    # Create x positions.
    Positions = list(range(len(Names)))

    # Set column width.
    ColumnWidth = 0.32

    # Read train accuracy values.
    TrainValues = [Row["trainaccuracy"] for Row in Rows]

    # Read validation/test accuracy values.
    TestValues = [Row["testaccuracy"] for Row in Rows]

    # Create figure.
    plt.figure(figsize=(max(10, len(Names) * 2.5), 5.5))

    # Draw train accuracy columns.
    plt.bar([Position - ColumnWidth / 2 for Position in Positions], TrainValues, width=ColumnWidth, label="Training accuracy")

    # Draw validation/test accuracy columns.
    plt.bar([Position + ColumnWidth / 2 for Position in Positions], TestValues, width=ColumnWidth, label="Validation accuracy")

    # Add title.
    plt.title("Best Checkpoint Accuracy Comparison")

    # Add y-axis label.
    plt.ylabel("Accuracy")

    # Keep accuracy scale from zero to one.
    plt.ylim(0, 1.05)

    # Format y-axis as percentage.
    plt.gca().yaxis.set_major_formatter(lambda Value, Position: f"{Value * 100:.0f}%")

    # Apply straight wrapped labels.
    plt.xticks(Positions, WrappedNames, rotation=0, ha="center")

    # Add legend.
    plt.legend(fontsize=8)

    # Add grid.
    plt.grid(axis="y", alpha=0.25)

    # Leave room for model labels.
    plt.subplots_adjust(bottom=0.24)

    # Tighten layout.
    plt.tight_layout()

    # Save chart.
    plt.savefig(OutputPath)

    # Close figure.
    plt.close()


def DrawComparativeMatrix(OutputPath, Results):
    """
    Draw a table-like comparative metrics matrix as an image.
    """

    # Define table headings.
    Headings = ["Model", "Macro F1", "FPS", "FPS score", "CNN score"]

    # Build table rows.
    Rows = []

    # Loop through each model result.
    for Result in Results:

        # Add one formatted row.
        Rows.append([
            WrapLabel(Result.get("modelname", ""), MaxWidth=22, MaxLines=2),
            f"{Result.get('macrof1', 0.0):.4f}",
            f"{Result.get('fps', 0.0):.2f}",
            f"{Result.get('fpsscore', 0.0):.4f}",
            f"{Result.get('cnnscore', 0.0):.4f}",
        ])

    # Create figure height based on number of rows.
    FigureHeight = max(3.5, 0.55 * len(Rows) + 1.5)

    # Create figure.
    Figure, Axis = plt.subplots(figsize=(12, FigureHeight))

    # Hide normal chart axes because this is a table image.
    Axis.axis("off")

    # Add table to the axis.
    Table = Axis.table(
        cellText=Rows,
        colLabels=Headings,
        cellLoc="center",
        colLoc="center",
        loc="center",
    )

    # Disable automatic font scaling.
    Table.auto_set_font_size(False)

    # Set table font size.
    Table.set_fontsize(9)

    # Scale row height for readable wrapped labels.
    Table.scale(1.0, 1.55)

    # Style header row with bold text.
    for ColumnIndex in range(len(Headings)):

        # Access header cell.
        Cell = Table[(0, ColumnIndex)]

        # Make header text bold.
        Cell.set_text_props(weight="bold")

        # Add light background to header.
        Cell.set_facecolor("#E8E2D6")

    # Add title.
    Axis.set_title("Emotion Model Comparative Metrics Matrix", fontweight="bold", pad=16)

    # Tighten layout.
    plt.tight_layout()

    # Save matrix image.
    plt.savefig(OutputPath)

    # Close figure.
    plt.close()


def DrawConfusionMatrix(OutputPath, Result):
    """
    Draw one confusion-matrix heatmap for one model.
    """

    # Read the matrix from the result dictionary.
    Matrix = Result["confusionmatrix"]

    # Create a chart figure.
    plt.figure(figsize=(8, 7))

    # Draw the matrix as an image.
    plt.imshow(Matrix, cmap="YlOrBr")

    # Add the chart title.
    plt.title(f"Confusion Matrix - {Result['modelname']}")

    # Add straight x-axis tick labels.
    plt.xticks(range(len(ClassNames)), WrapLabels(ClassNames, MaxWidth=10, MaxLines=2), rotation=0, ha="center")

    # Add straight y-axis tick labels.
    plt.yticks(range(len(ClassNames)), WrapLabels(ClassNames, MaxWidth=10, MaxLines=2))

    # Add axis labels.
    plt.xlabel("Predicted emotion")
    plt.ylabel("True emotion")

    # Write each cell value on top of the heatmap.
    for RowIndex, RowValues in enumerate(Matrix):
        for ColumnIndex, Value in enumerate(RowValues):
            plt.text(ColumnIndex, RowIndex, str(Value), ha="center", va="center", color="black", fontsize=8)

    # Add a color legend.
    plt.colorbar()

    # Tighten layout.
    plt.tight_layout()

    # Save the chart.
    plt.savefig(OutputPath)

    # Close the figure.
    plt.close()


def DrawCombinedConfusionMatrices(OutputPath, Results):
    """
    Draw all model confusion matrices in one comparative grid.
    """

    # Skip if there are no model results.
    if not Results:
        return

    # Count models.
    ModelCount = len(Results)

    # Use three columns when possible so the full figure is more compact and evenly distributed.
    ColumnCount = 3 if ModelCount >= 3 else ModelCount

    # Calculate how many rows are needed.
    RowCount = (ModelCount + ColumnCount - 1) // ColumnCount

    # Create a grid of subplots with compact spacing so matrices fill the page.
    Figure, Axes = plt.subplots(RowCount, ColumnCount, figsize=(ColumnCount * 4.6, max(4.4, RowCount * 4.35)))

    # Flatten axes so indexing is simple even with multiple rows.
    if RowCount == 1:
        AxesList = list(Axes) if ModelCount > 1 else [Axes]
    else:
        AxesList = [Axis for Row in Axes for Axis in Row]

    # Loop through every subplot axis.
    for AxisIndex, Axis in enumerate(AxesList):

        # Hide unused axes.
        if AxisIndex >= ModelCount:
            Axis.axis("off")
            continue

        # Read the matching model result.
        Result = Results[AxisIndex]

        # Read confusion matrix.
        Matrix = Result["confusionmatrix"]

        # Draw matrix on this subplot.
        Axis.imshow(Matrix, cmap="YlOrBr")

        # Add model name and CNN score to subplot title.
        Axis.set_title(
            f"{WrapLabel(Result['modelname'], MaxWidth=20, MaxLines=2)}\nCNN score={Result.get('cnnscore', 0.0):.4f}",
            fontsize=9,
            pad=4,
        )

        # Add straight class labels on x-axis.
        Axis.set_xticks(range(len(ClassNames)))
        Axis.set_xticklabels(WrapLabels(ClassNames, MaxWidth=8, MaxLines=2), rotation=0, ha="center", fontsize=7)

        # Add class labels on y-axis.
        Axis.set_yticks(range(len(ClassNames)))
        Axis.set_yticklabels(WrapLabels(ClassNames, MaxWidth=8, MaxLines=2), fontsize=7)

        # Label axes only inside each subplot.
        Axis.set_xlabel("Predicted", fontsize=8, labelpad=3)
        Axis.set_ylabel("True", fontsize=8, labelpad=3)

        # Remove extra tick marks so labels look cleaner.
        Axis.tick_params(axis="both", length=0, pad=2)

        # Write smaller cell values so matrix remains readable.
        for RowIndex, RowValues in enumerate(Matrix):
            for ColumnIndex, Value in enumerate(RowValues):
                Axis.text(ColumnIndex, RowIndex, str(Value), ha="center", va="center", color="black", fontsize=5)

    # Space subplots cleanly.
    Figure.subplots_adjust(
        left=0.035,
        right=0.995,
        top=0.985,
        bottom=0.035,
        wspace=0.12,
        hspace=0.22,
    )

    # Save the combined image.
    Figure.savefig(OutputPath, bbox_inches="tight")

    # Close the figure.
    plt.close()


def DrawTrainingLineChart(OutputPath, HistoryRows):
    """
    Draw a clean train/validation accuracy chart over epochs.
    """

    # If no history rows exist, skip line-graph generation.
    if not HistoryRows:
        print("No training history found, so training line graph was skipped.")
        return

    # Create a wide chart so labels and legend have space.
    Figure, Axis = plt.subplots(figsize=(13, 6))

    # Find unique model labels.
    ModelNames = sorted(set(Row["modelname"] for Row in HistoryRows))

    # Loop through each model/history label.
    for ModelName in ModelNames:

        # Select rows for this model.
        ModelRows = [Row for Row in HistoryRows if Row["modelname"] == ModelName]

        # Sort by epoch number.
        ModelRows.sort(key=lambda Row: Row["epoch"])

        # Extract epoch numbers.
        Epochs = [Row["epoch"] for Row in ModelRows]

        # Extract train accuracy values.
        TrainAccuracy = [Row["trainaccuracy"] for Row in ModelRows]

        # Extract validation/test accuracy values.
        TestAccuracy = [Row["testaccuracy"] for Row in ModelRows]

        # Wrap the model name for a shorter legend label.
        ShortName = WrapLabel(ModelName, MaxWidth=18, MaxLines=2).replace("\n", " ")

        # Draw train accuracy as a lighter dotted line.
        Axis.plot(Epochs, TrainAccuracy, marker="o", linestyle=":", alpha=0.55, label=f"{ShortName} train")

        # Draw validation accuracy as the main solid line.
        Axis.plot(Epochs, TestAccuracy, marker="s", linestyle="-", linewidth=2.2, label=f"{ShortName} validation")

    # Add title.
    Axis.set_title("Training and Validation Accuracy by Epoch")

    # Add x-axis label.
    Axis.set_xlabel("Epoch")

    # Add y-axis label.
    Axis.set_ylabel("Accuracy")

    # Keep accuracy scale readable.
    Axis.set_ylim(0, 1.05)

    # Add grid.
    Axis.grid(alpha=0.25)

    # Place legend outside the plot so it does not cover the lines.
    Axis.legend(
        fontsize=8,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        borderaxespad=0,
    )

    # Leave right-side room for the outside legend.
    Figure.subplots_adjust(right=0.72)

    # Save line graph.
    Figure.savefig(OutputPath, bbox_inches="tight")

    # Close the figure.
    plt.close()


def DrawValidationOnlyLineChart(OutputPath, HistoryRows):
    """
    Draw a presentation-style validation-only accuracy chart.
    """

    # Skip if no history exists.
    if not HistoryRows:
        return

    # Create a clean wide chart similar to a presentation slide graph.
    Figure, Axis = plt.subplots(figsize=(11.5, 6.2))

    # Find unique model labels.
    ModelNames = sorted(set(Row["modelname"] for Row in HistoryRows))

    # Loop through each model.
    for ModelName in ModelNames:

        # Select rows for this model.
        ModelRows = [Row for Row in HistoryRows if Row["modelname"] == ModelName]

        # Sort rows by epoch.
        ModelRows.sort(key=lambda Row: Row["epoch"])

        # Extract epoch numbers.
        Epochs = [Row["epoch"] for Row in ModelRows]

        # Extract validation accuracy.
        TestAccuracy = [Row["testaccuracy"] for Row in ModelRows]

        # Wrap model label for legend.
        ShortName = WrapLabel(ModelName, MaxWidth=18, MaxLines=2).replace("\n", " ")

        # Draw one validation curve with markers so epoch points are visible.
        Axis.plot(Epochs, TestAccuracy, marker="o", markersize=4, linewidth=2.0, label=ShortName)

    # Add title.
    Axis.set_title("Validation Accuracy vs Epoch - Emotion Recognition", fontsize=13, fontweight="bold")

    # Add x-axis label.
    Axis.set_xlabel("Epoch")

    # Add y-axis label.
    Axis.set_ylabel("Validation accuracy (%)")

    # Collect all validation values to choose a tighter readable y-axis range.
    AllValidationValues = [Row["testaccuracy"] for Row in HistoryRows]

    # Calculate lower y limit with padding.
    MinimumValue = max(0.0, min(AllValidationValues) - 0.05)

    # Calculate upper y limit with padding.
    MaximumValue = min(1.0, max(AllValidationValues) + 0.05)

    # Apply y-axis limits.
    Axis.set_ylim(MinimumValue, MaximumValue)

    # Format y-axis tick labels as percentages.
    Axis.yaxis.set_major_formatter(lambda Value, Position: f"{Value * 100:.0f}%")

    # Add grid.
    Axis.grid(alpha=0.22, linestyle="-")

    # Place legend inside the plot area in a compact box like the reference graph.
    Axis.legend(
        fontsize=8,
        loc="lower right",
        frameon=True,
        framealpha=0.9,
        borderpad=0.7,
    )

    # Keep chart edges clean.
    Figure.subplots_adjust(left=0.09, right=0.98, top=0.90, bottom=0.12)

    # Save graph.
    Figure.savefig(OutputPath, dpi=180)

    # Close figure.
    plt.close()


def SaveCharts(OutputFolder, Results, Models, DatasetCounts, HistoryPath=None):
    """
    Save the small report-friendly emotion chart set.
    """

    # Draw dataset class distribution.
    DrawDatasetDistributionLineChart(os.path.join(OutputFolder, "dataset_class_distribution_line.png"), DatasetCounts)

    # Draw dataset class distribution pie chart.
    DrawDatasetDistributionPieChart(os.path.join(OutputFolder, "dataset_class_distribution_pie.png"), DatasetCounts)

    # Draw model comparison line graph with the final metrics.
    DrawEmotionComparisonLineChart(os.path.join(OutputFolder, "emotion_model_comparison_line.png"), Results)

    # Draw model comparison column graph with the final metrics.
    DrawColumnGraph(os.path.join(OutputFolder, "emotion_model_comparison_columns.png"), Results)

    # Draw a comparative matrix image.
    DrawComparativeMatrix(os.path.join(OutputFolder, "emotion_comparative_matrix.png"), Results)

    # Build training history rows only when a true history file exists.
    HistoryRows = BuildRowsFromHistoryFile(HistoryPath, "training-history") if HistoryPath else []

    # Build best-checkpoint metadata rows.
    BestRows = BuildBestCheckpointRows(Models)

    # Save discovered history rows for transparency.
    SaveJson(os.path.join(OutputFolder, "emotion_training_history_points.json"), HistoryRows)

    # Save best-checkpoint accuracy metadata.
    SaveJson(os.path.join(OutputFolder, "emotion_best_checkpoint_accuracy_points.json"), BestRows)

    # Draw best-checkpoint accuracy chart.
    DrawBestCheckpointAccuracyChart(os.path.join(OutputFolder, "emotion_best_checkpoint_accuracy_columns.png"), BestRows)

    # Draw true training-history graphs only when a real history file is provided.
    if HistoryRows:

        # Draw training/validation line graph.
        DrawTrainingLineChart(os.path.join(OutputFolder, "emotion_training_accuracy_line.png"), HistoryRows)

        # Draw cleaner validation-only graph.
        DrawValidationOnlyLineChart(os.path.join(OutputFolder, "emotion_validation_accuracy_line.png"), HistoryRows)

    # Draw one confusion matrix per model.
    for Result in Results:

        # Build a safe filename from the model name.
        SafeName = SafeModelName(Result["modelname"])

        # Draw and save the confusion matrix.
        DrawConfusionMatrix(os.path.join(OutputFolder, f"confusion_{SafeName}.png"), Result)

    # Draw one combined comparative confusion matrix grid.
    DrawCombinedConfusionMatrices(os.path.join(OutputFolder, "emotion_confusion_matrices_comparative.png"), Results)


def SaveModelFolderOutputs(OutputFolder, Result):
    """
    Save one model's metrics and confusion matrix into its own folder.
    """

    # Build safe model folder name.
    SafeName = SafeModelName(Result["modelname"])

    # Build the model-specific output folder path.
    ModelFolder = os.path.join(OutputFolder, "emotion_models", SafeName)

    # Create the model-specific folder.
    EnsureDirectory(ModelFolder)

    # Save full detailed metrics for this model.
    SaveJson(os.path.join(ModelFolder, "metrics.json"), Result)

    # Save flat final metrics for this model.
    SaveSingleModelCsv(os.path.join(ModelFolder, "metrics.csv"), Result)

    # Save this model's confusion matrix.
    DrawConfusionMatrix(os.path.join(ModelFolder, "confusion_matrix.png"), Result)


def ParseArguments():
    """
    Read command-line options.
    """

    # Create the argument parser object.
    Parser = argparse.ArgumentParser(description="Evaluate emotion-recognition checkpoints.")

    # Add the dataset path option.
    Parser.add_argument("--dataset", default="emotion_recognition_CNN/test_images_20", help="Validation dataset folder with emotion subfolders.")

    # Add the optional model override.
    Parser.add_argument("--models", default="", help="Optional model list as name=path,name=path.")

    # Add the output folder option.
    Parser.add_argument("--output", default="Results/evaluation", help="Folder where evaluation results will be saved.")

    # Add optional training history path for a true epoch-by-epoch line graph.
    Parser.add_argument("--history", default="", help="Optional training_history.json file for the train/validation line graph.")

    # Return parsed arguments.
    return Parser.parse_args()


def Main():
    """
    Run the complete emotion-model evaluation.
    """

    # Read command-line arguments.
    Arguments = ParseArguments()

    # Create the output folder.
    EnsureDirectory(Arguments.output)

    # Parse the model list.
    Models = ParseModels(Arguments.models)

    # Find validation images.
    ImageRows = FindImages(Arguments.dataset)

    # Stop early if no validation images were found.
    if not ImageRows:
        raise SystemExit(f"No validation images found in: {Arguments.dataset}")

    # Print dataset summary.
    print(f"Found {len(ImageRows)} validation images.")

    # Count validation images per emotion class.
    DatasetCounts = CountDatasetClasses(ImageRows)

    # Save dataset counts.
    SaveJson(os.path.join(Arguments.output, "dataset_class_counts.json"), DatasetCounts)

    # Create an empty result list.
    Results = []

    # Evaluate each configured model.
    for ModelName, ModelPath in Models:

        # Run evaluation for this model.
        Result = EvaluateOneModel(ModelName, ModelPath, ImageRows)

        # Add result to the list.
        Results.append(Result)

        # Print the key result.
        print(f"{ModelName}: accuracy={Result['accuracy']:.4f}, macroF1={Result['macrof1']:.4f}, fps={Result['fps']:.2f}")

    # Build combined comparative metrics across all models.
    ComparativeResults = BuildComparativeMetrics(Results)

    # Save each scored model into its own output folder.
    for Result in ComparativeResults:

        # Save this model's outputs in its own folder.
        SaveModelFolderOutputs(Arguments.output, Result)

    # Save JSON results.
    SaveJson(os.path.join(Arguments.output, "emotion_metrics.json"), ComparativeResults)

    # Save CSV results.
    SaveCsv(os.path.join(Arguments.output, "emotion_metrics.csv"), ComparativeResults)

    # Save the final comparative metrics using the CNN score formula.
    SaveJson(os.path.join(Arguments.output, "emotion_comparative_metrics.json"), ComparativeResults)

    # Save the final comparative metrics as CSV.
    SaveComparativeCsv(os.path.join(Arguments.output, "emotion_comparative_metrics.csv"), ComparativeResults)

    # Save comparison charts.
    SaveCharts(Arguments.output, ComparativeResults, Models, DatasetCounts, Arguments.history)

    # Print final output location.
    print(f"Emotion evaluation saved to: {Arguments.output}")


# Run `Main()` only when this file is executed directly.
if __name__ == "__main__":
    Main()
