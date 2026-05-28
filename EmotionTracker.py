"""
Webcam emotion-tracking layer.

What this file does:
1. Open the webcam in a background thread.
2. Run the YOLO face detector on each frame.
3. Choose the largest detected face.
4. Crop that face and send it to `Inference.py`.
5. Smooth recent predictions so one noisy frame does not dominate.
6. Keep one live snapshot of the current stable emotion.
7. Collect emotion samples while the user is answering a question.
8. Summarize that captured answer window into one simple dictionary.

Why this file exists:
- The main app should ask questions and handle voice, not camera-loop details.
- Running the webcam in the background lets emotion tracking continue while the user is speaking.

Python syntax notes used here:
- `threading.Thread(...)` creates a background thread.
- `with self.Lock:` protects shared state so two threads do not change it at the same time.
- `deque(maxlen=N)` keeps only the newest `N` items, which is useful for smoothing.
"""

# Import `time` so we can timestamp samples and measure capture duration.
import time

# Import `threading` so the webcam can run in the background while the main app waits for user input.
import threading

# Import `multiprocessing` so macOS can show OpenCV preview frames outside the camera thread.
import multiprocessing

# Import queue exceptions used by the preview frame queue.
import queue

# Import `Counter` for majority voting and `deque` for rolling smoothing history.
from collections import Counter, deque

# Import OpenCV for webcam access and on-screen preview drawing.
import cv2

# Import YOLO from ultralytics for face detection.
from ultralytics import YOLO

# Import the classifier helper that turns one face crop into one emotion prediction.
from Inference import Inferencer

# Import the configuration helper so this file can read paths and runtime settings.
from config import Config


# Define a small preview process for OpenCV display.
def PreviewLoop(FrameQueue, StopEvent):
    """
    Show camera preview frames in a separate process.

    Why:
    - On macOS, OpenCV GUI calls can fail when they run inside a background thread.
    - Keeping `imshow` here lets the camera tracker keep its background thread safely.
    """

    # Keep showing frames until the parent asks the preview to stop.
    while not StopEvent.is_set():
        try:
            Frame = FrameQueue.get(timeout=0.1)
        except queue.Empty:
            continue

        try:
            cv2.imshow("Emotion Tracker", Frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                StopEvent.set()
                break
        except cv2.error as Error:
            print(f"OpenCV preview unavailable: {Error}")
            StopEvent.set()
            break

    cv2.destroyAllWindows()


# Define the tracker class used by the main application.
class EmotionTracker:
    """
    Background webcam tracker for facial emotion recognition.

    What this class stores:
    - model paths
    - webcam settings
    - the live smoothed emotion snapshot
    - a per-question capture buffer
    - the background thread and stop signal

    Why this class is useful:
    - The rest of the app only needs a few high-level actions:
      `Start`, `Stop`, `Snapshot`, `CaptureBegin`, and `CaptureEnd`.
    """

    # `__init__` is the constructor called when the object is created.
    def __init__(
        self,
        CheckpointPath=None,
        YoloWeightsPath=None,
        CameraIndex=0,
        Display=None,
        SmoothingWindow=15,
    ):
        """
        Create the tracker and load the face detector plus emotion classifier.

        Parameters:
        - `CheckpointPath`: optional classifier checkpoint path.
        - `YoloWeightsPath`: optional YOLO face-detector weight path.
        - `CameraIndex`: webcam device index.
        - `Display`: whether to show the OpenCV preview window.
        - `SmoothingWindow`: how many recent predictions to keep for smoothing.
        """

        # Create a config object so this file can read values from `config.yml` and `.env`.
        ConfigObject = Config()

        # Resolve the emotion checkpoint path by checking the direct argument first and config second.
        self.CheckpointPath = ConfigObject.ResolvePath(
            CheckpointPath or ConfigObject.Get("emotion.checkpointpath"),
            "Modelweights/convnextv2/checkpoints/best.pt",
        )

        # Resolve the YOLO face-detector weight path in the same way.
        self.YoloWeightsPath = ConfigObject.ResolvePath(
            YoloWeightsPath or ConfigObject.Get("emotion.yoloweightspath"),
            "Modelweights/Yolo/yolov8n-face.pt",
        )

        # Read the camera index from config unless the caller provided one directly.
        self.CameraIndex = int(ConfigObject.Get("emotion.cameraindex", CameraIndex))

        # Read whether the OpenCV preview window should be shown.
        if Display is None:
            self.Display = bool(ConfigObject.Get("emotion.display", True))
        else:
            self.Display = bool(Display)

        # Read the smoothing window size.
        self.SmoothingWindow = int(ConfigObject.Get("emotion.smoothingwindow", SmoothingWindow))

        # Load the YOLO face detector once during startup.
        self.FaceModel = YOLO(self.YoloWeightsPath)

        # Load the emotion classifier once during startup.
        self.Inferencer = Inferencer(self.CheckpointPath)

        # Store the background-thread running flag.
        self.Running = False

        # Create a stop event that lets the main thread tell the webcam loop to exit.
        self.StopEvent = threading.Event()

        # Create the thread field and set it to `None` until `Start()` is called.
        self.Thread = None

        # Store preview-process state. The process keeps OpenCV GUI calls off the camera thread.
        self.PreviewProcess = None
        self.PreviewQueue = None
        self.PreviewStopEvent = None
        self.PreviewContext = multiprocessing.get_context("spawn")

        # Create a lock because the main thread and camera thread share state.
        self.Lock = threading.Lock()

        # Create a deque that stores the most recent labels and confidences for smoothing.
        self.Recent = deque(maxlen=self.SmoothingWindow)

        # Store whether the tracker is currently collecting samples for one answer.
        self.CaptureActive = False

        # Store the captured samples for the current question.
        self.CaptureBuffer = []

        # Store the start time for the current capture window.
        self.CaptureStartedAt = None

        # Store the current question key for the active capture window.
        self.CaptureQuestionKey = None

        # Store the live smoothed emotion snapshot used by the rest of the app.
        self.Latest = {
            "latestemotion": "neutral",
            "stableemotion": "neutral",
            "avgconfidence": 0.0,
            "samplecount": 0,
            "facedetected": False,
            "timestamp": None,
        }

        # Store the latest annotated frame so GUI callers can embed the preview.
        self.LatestFrame = None

    # Define a helper that starts the preview process.
    def StartPreview(self):
        """
        Start the OpenCV preview process when display mode is enabled.
        """

        # If preview is disabled, do nothing.
        if not self.Display:
            return

        # If a preview process is already alive, do nothing.
        if self.PreviewProcess is not None and self.PreviewProcess.is_alive():
            return

        try:
            self.PreviewQueue = self.PreviewContext.Queue(maxsize=2)
            self.PreviewStopEvent = self.PreviewContext.Event()
            self.PreviewProcess = self.PreviewContext.Process(
                target=PreviewLoop,
                args=(self.PreviewQueue, self.PreviewStopEvent),
                daemon=True,
            )
            self.PreviewProcess.start()
        except Exception as Error:
            print(f"Could not start OpenCV preview: {Error}")
            self.Display = False

    # Define a helper that stops the preview process.
    def StopPreview(self):
        """
        Stop the OpenCV preview process.
        """

        # Signal the preview process to exit.
        if self.PreviewStopEvent is not None:
            self.PreviewStopEvent.set()

        # Give the preview process a short chance to shut down cleanly.
        if self.PreviewProcess is not None:
            self.PreviewProcess.join(timeout=2)

            # If it is still alive, terminate it so the app can exit cleanly.
            if self.PreviewProcess.is_alive():
                self.PreviewProcess.terminate()
                self.PreviewProcess.join(timeout=1)

        # Close the queue handles if they exist.
        if self.PreviewQueue is not None:
            self.PreviewQueue.close()
            self.PreviewQueue.join_thread()

        self.PreviewProcess = None
        self.PreviewQueue = None
        self.PreviewStopEvent = None

    # Define a helper that sends one frame to the preview process.
    def SendPreviewFrame(self, Frame):
        """
        Send the newest annotated frame to the preview window.
        """

        # If preview is disabled or unavailable, do nothing.
        if not self.Display or self.PreviewQueue is None:
            return

        # If the preview process stopped itself, stop trying to send frames.
        if self.PreviewStopEvent is not None and self.PreviewStopEvent.is_set():
            self.Display = False
            return

        # Keep only the latest frames so emotion tracking is not slowed by display.
        try:
            self.PreviewQueue.put_nowait(Frame)
        except queue.Full:
            try:
                self.PreviewQueue.get_nowait()
                self.PreviewQueue.put_nowait(Frame)
            except queue.Empty:
                pass
        except Exception as Error:
            print(f"OpenCV preview disabled: {Error}")
            self.Display = False

    # Define a helper that starts the background webcam thread.
    def Start(self):
        """
        Start the webcam loop in the background.
        """

        # If the tracker is already running, do nothing.
        if self.Running:
            return

        # Mark the tracker as running.
        self.Running = True

        # Clear any old stop signal from a previous run.
        self.StopEvent.clear()

        # Start the optional OpenCV preview before the camera thread begins sending frames.
        self.StartPreview()

        # Create the background thread and tell it to run `LoopRun`.
        self.Thread = threading.Thread(target=self.LoopRun, daemon=True)

        # Start the background thread.
        self.Thread.start()

    # Define a helper that stops the background webcam thread.
    def Stop(self):
        """
        Stop the webcam loop and close any OpenCV windows.
        """

        # Mark the tracker as no longer running.
        self.Running = False

        # Set the stop event so the webcam loop exits.
        self.StopEvent.set()

        # If a background thread exists, wait a short time for it to finish.
        if self.Thread is not None:
            self.Thread.join(timeout=2)

        # Stop the optional preview process.
        self.StopPreview()

        # Close all OpenCV windows.
        cv2.destroyAllWindows()

    # Define a helper that returns a copy of the current live emotion snapshot.
    def Snapshot(self):
        """
        Return the current smoothed emotion snapshot.
        """

        # Lock shared state while reading the latest snapshot.
        with self.Lock:

            # Return a copy so callers do not accidentally mutate the internal dictionary.
            return dict(self.Latest)

    # Define a helper that returns the latest annotated webcam frame.
    def GetPreviewFrame(self):
        """
        Return a copy of the latest annotated preview frame.
        """

        # Lock shared state while reading the latest frame.
        with self.Lock:

            # If no frame has been captured yet, return `None`.
            if self.LatestFrame is None:
                return None

            # Return a copy so GUI callers can resize or convert it safely.
            return self.LatestFrame.copy()

    # Define a helper that starts collecting samples for one question.
    def CaptureBegin(self, QuestionKey=None):
        """
        Start the answer-window capture.
        """

        # Lock shared state because the webcam thread may write at the same time.
        with self.Lock:

            # Turn capture mode on.
            self.CaptureActive = True

            # Clear any old samples from the previous question.
            self.CaptureBuffer = []

            # Store the current time so duration can be computed later.
            self.CaptureStartedAt = time.time()

            # Store the current question key.
            self.CaptureQuestionKey = QuestionKey

    # Define a helper that creates a safe no-signal summary.
    def BuildEmptySummary(self, QuestionKey, DurationSec):
        """
        Build a fallback summary when no face samples were captured.
        """

        # Get the current live snapshot so the fallback still contains the latest known emotion.
        SnapshotData = self.Snapshot()

        # Return a summary dictionary with the same keys used in normal capture summaries.
        return {
            "questionkey": QuestionKey,
            "dominantemotion": SnapshotData.get("stableemotion", "neutral"),
            "latestemotion": SnapshotData.get("latestemotion", "neutral"),
            "avgconfidence": float(SnapshotData.get("avgconfidence", 0.0)),
            "samplecount": 0,
            "durationsec": round(DurationSec, 2),
            "labeldistribution": {},
            "nosignal": True,
        }

    # Define a helper that turns captured records into one compact summary.
    def BuildSummary(self, QuestionKey, Records, DurationSec):
        """
        Turn the capture buffer into one per-answer emotion summary.
        """

        # If no records were captured, return the fallback no-signal summary.
        if not Records:
            return self.BuildEmptySummary(QuestionKey, DurationSec)

        # Build a list of all captured labels.
        Labels = [Row["label"] for Row in Records]

        # Build a list of all captured confidences.
        Confidences = [Row["confidence"] for Row in Records]

        # Count how often each label appeared.
        LabelCounter = Counter(Labels)

        # Pick the most common label as the dominant emotion for the answer window.
        DominantEmotion = LabelCounter.most_common(1)[0][0]

        # Compute the average confidence across all captured samples.
        AverageConfidence = sum(Confidences) / len(Confidences)

        # Return the compact summary dictionary used by the rest of the app.
        return {
            "questionkey": QuestionKey,
            "dominantemotion": DominantEmotion,
            "latestemotion": Labels[-1],
            "avgconfidence": round(AverageConfidence, 4),
            "samplecount": len(Records),
            "durationsec": round(DurationSec, 2),
            "labeldistribution": dict(LabelCounter),
            "nosignal": False,
        }

    # Define a helper that ends the current capture window and returns one summary dictionary.
    def CaptureEnd(self):
        """
        Stop the current answer-window capture and summarize it.
        """

        # Lock shared state while moving the capture buffer out of the shared object.
        with self.Lock:

            # Turn capture mode off.
            self.CaptureActive = False

            # Copy the records so processing can continue safely after the lock is released.
            Records = list(self.CaptureBuffer)

            # Copy the question key.
            QuestionKey = self.CaptureQuestionKey

            # Copy the start time.
            StartedAt = self.CaptureStartedAt

            # Reset capture storage for the next question.
            self.CaptureBuffer = []
            self.CaptureStartedAt = None
            self.CaptureQuestionKey = None

        # Start with zero duration.
        DurationSec = 0.0

        # If we have a real start time, compute how long the capture window lasted.
        if StartedAt is not None:
            DurationSec = max(0.0, time.time() - StartedAt)

        # Build and return the final summary dictionary.
        return self.BuildSummary(QuestionKey, Records, DurationSec)

    # Define a helper that chooses the largest face box from a YOLO result.
    def SelectFace(self, Frame, Results):
        """
        Pick the largest detected face and return a cropped face image plus box coordinates.
        """

        # Loop through YOLO results for the current frame.
        for Result in Results:

            # Convert bounding boxes into a NumPy array on the CPU.
            Boxes = Result.boxes.xyxy.cpu().numpy()

            # If there are no detected faces in this result, continue to the next result.
            if len(Boxes) == 0:
                continue

            # Pick the largest face by comparing box areas.
            Box = max(
                Boxes,
                key=lambda Value: max(0, Value[2] - Value[0]) * max(0, Value[3] - Value[1]),
            )

            # Convert the box coordinates into integers.
            X1, Y1, X2, Y2 = map(int, Box[:4])

            # Clamp the box to the visible image boundaries.
            X1 = max(0, X1)
            Y1 = max(0, Y1)
            X2 = min(Frame.shape[1], X2)
            Y2 = min(Frame.shape[0], Y2)

            # Crop the face from the full frame.
            FaceImage = Frame[Y1:Y2, X1:X2]

            # If the crop is valid and not empty, return it immediately.
            if FaceImage.size > 0:
                return FaceImage, (X1, Y1, X2, Y2)

        # If no usable face was found, return `None` values.
        return None, None

    # Define the background webcam loop.
    def LoopRun(self):
        """
        Background camera loop that continuously detects faces and predicts emotion.

        Full runtime flow inside this method:
        1. Open the webcam.
        2. Read one frame at a time.
        3. Detect the largest face.
        4. Predict one emotion label and confidence.
        5. Smooth recent labels with majority voting.
        6. Update the live snapshot.
        7. If a capture window is active, store this sample in the answer buffer.
        8. Draw the preview window if display mode is enabled.
        """

        # Open the webcam using the configured camera index.
        Camera = cv2.VideoCapture(self.CameraIndex)

        # If the camera cannot be opened, stop the tracker cleanly.
        if not Camera.isOpened():
            print("Could not open webcam.")
            self.Running = False
            self.StopEvent.set()
            return

        # Use `try/finally` so the camera is released even if an error happens.
        try:

            # Keep looping until the main thread asks the tracker to stop.
            while not self.StopEvent.is_set():

                # Read one frame from the webcam.
                Ok, Frame = Camera.read()

                # If a frame could not be read, skip this loop iteration and try again.
                if not Ok:
                    continue

                # Create a copy for drawing labels and boxes.
                DisplayFrame = Frame.copy()

                # Run the face detector on the frame.
                Results = self.FaceModel(Frame, verbose=False)

                # Select the largest face crop from the detector output.
                FaceImage, Box = self.SelectFace(Frame, Results)

                # If a face was found, run emotion classification.
                if FaceImage is not None:

                    # Predict the class index and confidence for the face crop.
                    ClassIndex, Confidence = self.Inferencer.Predict(FaceImage)

                    # Convert the class index into the corresponding emotion label.
                    Label = self.Inferencer.ClassNames[ClassIndex]

                    # Build one sample dictionary for the current frame.
                    Row = {
                        "label": Label,
                        "confidence": float(Confidence),
                        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    }

                    # Lock shared state before updating rolling history and capture buffers.
                    with self.Lock:

                        # Add this frame's prediction to the smoothing history.
                        self.Recent.append(Row)

                        # Extract recent labels only.
                        RecentLabels = [Item["label"] for Item in self.Recent]

                        # Extract recent confidences only.
                        RecentConfidences = [Item["confidence"] for Item in self.Recent]

                        # Use majority voting to get a more stable label.
                        StableEmotion = Counter(RecentLabels).most_common(1)[0][0]

                        # Average recent confidences so the live snapshot is less noisy.
                        AverageConfidence = sum(RecentConfidences) / len(RecentConfidences)

                        # Update the live snapshot used by the rest of the app.
                        self.Latest = {
                            "latestemotion": Label,
                            "stableemotion": StableEmotion,
                            "avgconfidence": round(AverageConfidence, 4),
                            "samplecount": len(self.Recent),
                            "facedetected": True,
                            "timestamp": Row["timestamp"],
                        }

                        # If the app is currently collecting one answer window, add this sample to that buffer.
                        if self.CaptureActive:
                            self.CaptureBuffer.append(Row)

                    # Draw the current face box and stable emotion label.
                    if Box is not None:
                        X1, Y1, X2, Y2 = Box
                        cv2.rectangle(DisplayFrame, (X1, Y1), (X2, Y2), (0, 255, 0), 2)
                        cv2.putText(
                            DisplayFrame,
                            f"{StableEmotion} ({AverageConfidence:.2f})",
                            (X1, max(20, Y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 255, 0),
                            2,
                        )

                # If no face was found, keep the previous snapshot but mark that no face is currently visible.
                else:

                    # Lock shared state before changing the live snapshot.
                    with self.Lock:
                        self.Latest["facedetected"] = False
                        self.Latest["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")

                    # Show a small status line in the preview.
                    SnapshotData = self.Snapshot()
                    cv2.putText(
                        DisplayFrame,
                        f"No face detected | last={SnapshotData['stableemotion']}",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 200, 255),
                        2,
                    )

                # Store the latest annotated frame for GUI preview embedding.
                with self.Lock:
                    self.LatestFrame = DisplayFrame.copy()

                # If display mode is enabled, show the preview frame.
                if self.Display:
                    self.SendPreviewFrame(DisplayFrame)

        # Use `finally` so cleanup always happens.
        finally:

            # Release the camera device.
            Camera.release()

            # Mark the tracker as stopped.
            self.Running = False
