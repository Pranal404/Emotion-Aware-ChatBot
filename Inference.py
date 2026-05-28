"""
Emotion model inference helper.

What this file does:
1. Load the trained emotion checkpoint.
2. Accept either of the two checkpoint styles used in this project:
   - old full-model `.pt` files
   - new dictionary checkpoints that contain `model_state_dict`
3. Build the correct image transform for the checkpoint style.
4. Convert one OpenCV face crop into a PyTorch tensor.
5. Run the model and return the predicted class and confidence.

Why this file exists:
- `EmotionTracker.py` should focus on webcam logic, not model-loading details.
- The project has used more than one checkpoint format over time, so this file hides that complexity.

Python syntax notes used here:
- `class Inferencer:` defines a class named `Inferencer`.
- `self.SomeValue = ...` stores data on the current object so other methods can reuse it.
- `with torch.no_grad():` tells PyTorch not to store gradient information during inference.
- `return A, B` returns more than one value as a tuple.
"""

# Import `os` so we can check whether checkpoint paths exist.
import os

# Import `torch` for loading models, moving tensors to GPU or CPU, and running inference.
import torch

# Import torchvision transforms for resizing, tensor conversion, and normalization.
import torchvision.transforms as transforms

# Import `Image` so OpenCV arrays can be converted into PIL images before transforms are applied.
from PIL import Image

# Import `cv2` because face crops come from OpenCV webcam frames in BGR format.
import cv2

# Import `timm` so we can rebuild ConvNeXt when loading the newer checkpoint format.
import timm


# Store the fixed class order used by the project.
# The model outputs only an index like `0` or `5`, so we need a stable mapping to emotion labels.
ClassNames = [
    "sad",
    "disgust",
    "anger",
    "contempt",
    "fear",
    "happy",
    "surprise",
    "neutral",
]

# Store the ConvNeXt model name used in training.
ModelName = "timm/convnextv2_tiny.fcmae_ft_in1k"

# Store the image size expected by the classifier.
ImageSize = 224

# Store ImageNet normalization used by the newer clean training code.
ImageNetMean = (0.485, 0.456, 0.406)

# Store ImageNet standard deviation used by the newer clean training code.
ImageNetStd = (0.229, 0.224, 0.225)

# Store the old normalization used by the earlier professor-style training code.
LegacyMean = (0.5, 0.5, 0.5)

# Store the old standard deviation used by the earlier professor-style training code.
LegacyStd = (0.5, 0.5, 0.5)


# Define the inference class used by `EmotionTracker.py`.
class Inferencer:
    """
    Load one emotion model and predict one emotion for each face crop.

    What this class stores:
    - `self.Device`: the selected runtime device, either CUDA or CPU.
    - `self.Model`: the loaded PyTorch model.
    - `self.ClassNames`: the label order for the loaded checkpoint.
    - `self.Transform`: the preprocessing pipeline that must match training.

    Why this class is useful:
    - The model should be loaded once and then reused for every webcam frame.
    - The rest of the app only needs `Predict(...)`, not the lower-level model logic.
    """

    # `__init__` is the Python constructor and is called automatically when the object is created.
    def __init__(self, ModelPath):
        """
        Create the inferencer and load the checkpoint.

        Parameters:
        - `ModelPath`: path to the trained checkpoint file.

        How this works:
        - Choose CUDA if available, otherwise CPU.
        - Load the checkpoint.
        - Read metadata such as class names and normalization style.
        - Build the transform that matches the checkpoint.
        """

        # Choose CUDA if PyTorch can see a GPU; otherwise choose CPU.
        self.Device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load the checkpoint and unpack the returned values into object fields.
        self.Model, self.ClassNames, self.Normalization, self.ImageSize = self.LoadModel(ModelPath)

        # Build the preprocessing pipeline using the checkpoint metadata.
        self.Transform = self.BuildTransform(self.Normalization, self.ImageSize)

    # Define a helper that builds the image transform used before inference.
    def BuildTransform(self, Normalization, Size):
        """
        Build the image preprocessing pipeline.

        Parameters:
        - `Normalization`: either `"imagenet"` or `"legacy"`.
        - `Size`: target square image size.

        Why:
        - The preprocessing used at inference time must match the preprocessing used in training.
        """

        # If the checkpoint says it used ImageNet normalization, use that pair of values.
        if Normalization == "imagenet":
            Mean = ImageNetMean
            Std = ImageNetStd

        # Otherwise fall back to the old professor-style normalization.
        else:
            Mean = LegacyMean
            Std = LegacyStd

        # Return a composed transform that resizes, converts to tensor, and normalizes the image.
        return transforms.Compose([
            transforms.Resize((Size, Size)),
            transforms.ToTensor(),
            transforms.Normalize(Mean, Std),
        ])

    # Define a helper that loads either checkpoint style used in this project.
    def LoadModel(self, ModelPath):
        """
        Load a checkpoint and return a ready-to-use model plus metadata.

        Supported formats:
        - old full model object created with `torch.save(model, path)`
        - new dictionary checkpoint containing `model_state_dict`
        """

        # Stop immediately if the checkpoint file does not exist.
        if not os.path.exists(ModelPath):
            raise FileNotFoundError(f"Model checkpoint not found: {ModelPath}")

        # Load the checkpoint onto the current runtime device.
        Checkpoint = torch.load(ModelPath, map_location=self.Device, weights_only=False)

        # Handle the old format where the entire model object was saved directly.
        if isinstance(Checkpoint, torch.nn.Module):
            Model = Checkpoint
            LoadedClassNames = list(ClassNames)
            LoadedNormalization = "legacy"
            LoadedImageSize = ImageSize

        # Handle the newer format where only state dictionaries and metadata were saved.
        elif isinstance(Checkpoint, dict) and "model_state_dict" in Checkpoint:
            LoadedClassNames = Checkpoint.get("class_names", ClassNames)
            LoadedNormalization = Checkpoint.get("normalization", "imagenet")
            LoadedImageSize = Checkpoint.get("image_size", ImageSize)
            LoadedModelName = Checkpoint.get("model_name", ModelName)

            Model = timm.create_model(
                LoadedModelName,
                pretrained=False,
                num_classes=len(LoadedClassNames),
            )

            Model.load_state_dict(Checkpoint["model_state_dict"])

        # If neither format matches, stop with a clear error.
        else:
            raise ValueError("Unsupported checkpoint format.")

        # Move the model to the selected device.
        Model = Model.to(self.Device)

        # Put the model into evaluation mode so dropout and batch norm behave correctly.
        Model.eval()

        # Return the ready model and the metadata needed by the rest of the class.
        return Model, list(LoadedClassNames), LoadedNormalization, LoadedImageSize

    # Define a helper that converts one OpenCV face crop into a model-ready tensor.
    def PreprocessImage(self, ImageData):
        """
        Convert one OpenCV image into a normalized PyTorch batch tensor.

        Parameters:
        - `ImageData`: one face crop in OpenCV BGR format.

        Why:
        - The model expects RGB tensors with shape `[1, C, H, W]`.
        """

        # If the caller passed `None`, stop with a clear error.
        if ImageData is None:
            raise ValueError("Input image is None.")

        # If the image array is empty, stop with a clear error.
        if ImageData.size == 0:
            raise ValueError("Input image is empty.")

        # Convert the OpenCV BGR image into RGB because PIL and most PyTorch image models expect RGB.
        ImageData = cv2.cvtColor(ImageData, cv2.COLOR_BGR2RGB)

        # Convert the NumPy array into a PIL image because torchvision transforms work cleanly with PIL.
        ImageData = Image.fromarray(ImageData)

        # Apply resize, tensor conversion, and normalization.
        ImageData = self.Transform(ImageData)

        # Add a batch dimension at the front so shape changes from `[C, H, W]` to `[1, C, H, W]`.
        ImageData = ImageData.unsqueeze(0)

        # Move the tensor to the selected device and return it.
        return ImageData.to(self.Device)

    # Define the main prediction method used by the rest of the project.
    def Predict(self, ImageData):
        """
        Predict one class index and one confidence value for a face crop.

        Parameters:
        - `ImageData`: one OpenCV face crop.

        Returns:
        - predicted class index
        - predicted class confidence
        """

        # Convert the input image into a model-ready tensor batch.
        ImageTensor = self.PreprocessImage(ImageData)

        # Tell PyTorch not to store gradients because inference does not need backpropagation.
        with torch.no_grad():

            # Run the classifier and get raw class scores, also called logits.
            Output = self.Model(ImageTensor)

            # Convert logits into probabilities that sum to 1 across classes.
            Probabilities = torch.nn.functional.softmax(Output, dim=1)

            # Pick the class index with the highest probability.
            PredictedClass = torch.argmax(Probabilities, dim=1).item()

            # Read the confidence value for that predicted class.
            Confidence = Probabilities[0][PredictedClass].item()

        # Return both values to the caller.
        return PredictedClass, Confidence

    # Define a convenience method that directly returns the emotion label instead of only the index.
    def PredictLabel(self, ImageData):
        """
        Predict one human-readable emotion label and one confidence value.
        """

        # First get the predicted class index and its confidence.
        PredictedClass, Confidence = self.Predict(ImageData)

        # Convert the class index into the corresponding emotion label.
        Label = self.ClassNames[PredictedClass]

        # Return the label and confidence.
        return Label, Confidence


# This block only runs if someone executes `Inference.py` directly from the terminal.
if __name__ == "__main__":

    # Set a default local checkpoint path for a quick manual test.
    ModelPath = "Modelweights/convnextv2/checkpoints/3.pt"

    # Create the inferencer object.
    InferencerObject = Inferencer(ModelPath)

    # Pick one example test image.
    ImagePath = "emotion_recognition_CNN/test_images/surprise/ffhq_24.png"

    # Read the image with OpenCV.
    ImageData = cv2.imread(ImagePath)

    # Run prediction.
    PredictedClass, Confidence = InferencerObject.Predict(ImageData)

    # Print the numeric class index.
    print(f"Predicted class: {PredictedClass}")

    # Print the human-readable class name.
    print(f"Predicted label: {InferencerObject.ClassNames[PredictedClass]}")

    # Print the confidence value.
    print(f"Confidence: {Confidence:.2f}")
