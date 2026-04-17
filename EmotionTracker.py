"""
Webcam facial emotion tracking layer.

Step-by-step role of this file:
1. Load the YOLO face detector.
2. Load the trained PyTorch emotion classifier through `Inferencer`.
3. Open the webcam in a background thread.
4. Detect the largest face in each frame.
5. Crop that face and classify its emotion.
6. Smooth recent emotion predictions with a rolling majority vote.
7. Keep a live global emotion snapshot for adaptive question wording.
8. Capture emotion samples during each question-answer window.
9. Summarize the captured samples into dominant emotion, confidence, and label distribution.

Why this file exists:
- The main journaling app should not directly manage OpenCV, YOLO, threading, or model inference.
- Emotion tracking runs continuously while the user is answering questions.
- Per-question capture lets the system connect a specific answer with the user's facial emotion during that answer.

How it connects to the full pipeline:
- `JournalAssistBot.py` creates `EmotionTracker`.
- `Start()` launches the webcam loop.
- `Snapshot()` gives the current stable emotion before each question.
- `Capturebegin(...)` starts collecting emotion samples for one answer.
- `Captureend()` returns an emotion summary for `ScoreEngine.py`.
- `Stop()` shuts down the webcam thread and closes OpenCV windows.
"""

# Import os so we can build absolute file paths safely.
import os
# Import cv2 for webcam capture and drawing on frames.
import cv2
# Import time so we can timestamp captures and compute duration.
import time
# Import threading because the webcam should run in the background.
import threading
# Import Counter for majority-vote emotion smoothing and deque for a short rolling history.
from collections import Counter, deque
# Import YOLO for face detection.
from ultralytics import YOLO
# Import your existing emotion classifier wrapper.
from Inference import Inferencer
from config import Config

# Define the label order used by your current trained checkpoint.
# This order must match the order used during training, because the model returns a class index.
EMOTIONLABELS = [
    "sad",
    "disgust",
    "anger",
    "contempt",
    "fear",
    "happy",
    "surprise",
    "neutral",
]


# This class owns the webcam loop, face detection, emotion prediction,
# smoothing, and per-question emotion capture.
class EmotionTracker:
    """
    Owns webcam capture, face detection, emotion prediction, smoothing, and answer-window capture.

    Important state:
    - `latest`: most recent smoothed global emotion snapshot.
    - `recent`: rolling window used to stabilize predictions.
    - `capturebuffer`: per-question emotion samples collected while the user answers.
    - `thread`: background webcam loop so the terminal can still wait for input.
    """

    def __init__(
        self,
        checkpointpath=None,
        yoloweightspath=None,
        cameraindex=0,
        display=True,
        smoothingwindow=15,
        config=None
    ):
        """
        Initialize models, settings, thread state, and capture state.

        Parameters:
        - checkpointpath: optional path to the emotion classifier checkpoint.
        - yoloweightspath: optional path to YOLO face weights.
        - cameraindex: webcam device index.
        - display: whether to show the OpenCV preview window.
        - smoothingwindow: number of recent predictions used for majority voting.
        - config: optional `Config` object for testing or dependency injection.

        Why:
        - Loading models once at startup avoids reloading them for every frame.
        - Initializing shared state here keeps the webcam thread predictable.
        """

        # If no Config object was passed, create one from `config.py`.
        if config is None:
            config = Config()

        # Get the folder that contains this file.
        # We use it so the code works regardless of the current terminal folder.
        basedir = os.path.dirname(os.path.abspath(__file__))

        # Build the default path to the runtime emotion checkpoint.
        defaultcheckpoint = os.path.join(
            basedir, "Modelweights", "convnextv2", "checkpoints", "3.pt"
        )

        # Build the default path to the runtime YOLO face detector weights.
        defaultyolo = os.path.join(
            basedir, "Modelweights", "Yolo", "yolov8n-face.pt"
        )

        # Choose the checkpoint path in this priority order:
        # 1. value passed directly into the class
        # 2. value from env
        # 3. default project path
        # Choose the emotion checkpoint path from direct argument, YAML config, or default.
        self.checkpointpath = (
            checkpointpath
            or config.Get("emotion.checkpointpath")
            or defaultcheckpoint
        )

        # Choose the YOLO weights path from direct argument, YAML config, or default.
        self.yoloweightspath = (
            yoloweightspath
            or config.Get("emotion.yoloweightspath")
            or defaultyolo
        )

        # Store the webcam index.
        self.cameraindex = config.Get("emotion.cameraindex", cameraindex)

        # Store whether we want to show the webcam preview window.
        self.display = config.Get("emotion.display", display)

        # Load the face detector once during startup.
        self.facemodel = YOLO(self.yoloweightspath)

        # Load the emotion classifier once during startup.
        self.inferencer = Inferencer(self.checkpointpath)

        # Track whether the background loop should keep running.
        self.running = False

        # Use an event so the loop can stop cleanly across threads.
        self.stopevent = threading.Event()

        # This will hold the background thread object.
        self.thread = None

        # Use a lock because the main app and the webcam thread share state.
        self.lock = threading.Lock()

        # Keep a short rolling history of recent predictions for smoothing.
        self.recent = deque(maxlen=config.Get("emotion.smoothingwindow", smoothingwindow))

        # These fields track whether we are currently capturing emotion for a question.
        self.captureactive = False
        self.capturebuffer = []
        self.capturestartedat = None
        self.capturequestionkey = None

        # This dictionary stores the most recent global emotion snapshot.
        self.latest = {
            "latestemotion": "neutral",
            "stableemotion": "neutral",
            "avgconfidence": 0.0,
            "samplecount": 0,
            "facedetected": False,
            "timestamp": None,
        }

    def Start(self):
        """
        Start the webcam loop in a background thread.

        Why:
        - The main thread must remain free for terminal input and LLM calls.
        - The webcam loop needs to keep collecting emotion while the user answers.

        How:
        - Set the running flag.
        - Clear any old stop event.
        - Create and start a daemon thread targeting `Looprun`.
        """

        # If already running, do nothing.
        if self.running:
            return

        # Mark the tracker as running.
        self.running = True

        # Clear any old stop signal.
        self.stopevent.clear()

        # Create the background thread and tell it to run Looprun.
        self.thread = threading.Thread(target=self.Looprun, daemon=True)

        # Actually start the thread.
        self.thread.start()

    def Stop(self):
        """
        Stop webcam tracking and close OpenCV windows.

        Why:
        - The camera device must be released cleanly.
        - OpenCV GUI windows should close when the app exits.
        """

        # Mark the tracker as not running.
        self.running = False

        # Set the stop event so the loop exits quickly.
        self.stopevent.set()

        # If a thread exists, wait briefly for it to finish.
        if self.thread is not None:
            self.thread.join(timeout=2)

        # Close all OpenCV windows from the main/control thread.
        cv2.destroyAllWindows()

    def Snapshot(self):
        """
        Return the latest global emotion snapshot.

        Why:
        - `JournalAssistBot.py` uses this before asking a question.
        - Returning a copy prevents outside code from mutating internal tracker state.
        """

        # Lock shared state while reading it.
        with self.lock:
            # Return a copy so callers cannot accidentally mutate internal state.
            return dict(self.latest)

    def Capturebegin(self, questionkey=None):
        """
        Start collecting emotion samples for one answer window.

        Parameters:
        - questionkey: domain key such as `workstudy`, `social`, or `stress`.

        Why:
        - We want emotion over the answer period, not just one random frame.
        """

        # Lock shared state because the webcam thread may be writing at the same time.
        with self.lock:
            # Turn capture mode on.
            self.captureactive = True

            # Clear any old samples from a previous question.
            self.capturebuffer = []

            # Store the capture start time.
            self.capturestartedat = time.time()

            # Store the current question key.
            self.capturequestionkey = questionkey

    def Captureend(self):
        """
        Stop collecting answer-window emotion samples and summarize them.

        Returns:
        - question key
        - dominant emotion
        - latest emotion
        - average confidence
        - sample count
        - capture duration
        - label distribution
        - no-signal flag

        Why:
        - `ScoreEngine.py` needs one compact emotion summary per answer.

        How:
        - Copy and clear the capture buffer under a lock.
        - Count labels to find the dominant emotion.
        - Average confidence values.
        - Return a no-signal fallback if no samples were captured.
        """

        # Lock shared state while moving the capture buffer out.
        with self.lock:
            # Turn capture mode off.
            self.captureactive = False

            # Copy the buffer so we can safely process it after releasing the lock.
            records = list(self.capturebuffer)

            # Copy the start time and question key.
            startedat = self.capturestartedat
            questionkey = self.capturequestionkey

            # Reset capture state for the next question.
            self.capturebuffer = []
            self.capturestartedat = None
            self.capturequestionkey = None

        # Default duration is zero until we compute it.
        durationsec = 0.0

        # If we had a valid start time, compute the capture duration.
        if startedat is not None:
            durationsec = max(0.0, time.time() - startedat)

        # If no samples were captured, return a no-signal summary.
        if not records:
            # Use the latest global snapshot as a fallback signal.
            snap = self.Snapshot()

            # Return the no-signal summary in the same structure as normal summaries.
            return {
                "questionkey": questionkey,
                "dominantemotion": snap["stableemotion"],
                "latestemotion": snap["latestemotion"],
                "avgconfidence": snap["avgconfidence"],
                "samplecount": 0,
                "durationsec": round(durationsec, 2),
                "labeldistribution": {},
                "nosignal": True,
            }

        # Extract just the labels from the captured records.
        labels = [row["label"] for row in records]

        # Extract just the confidence scores.
        confidences = [row["confidence"] for row in records]

        # Count how often each label appeared.
        labelcounter = Counter(labels)

        # Choose the most common label as the dominant emotion for this answer.
        dominantemotion = labelcounter.most_common(1)[0][0]

        # Compute the average confidence for this capture window.
        avgconfidence = sum(confidences) / len(confidences)

        # Build a simple label distribution like {"sad": 0.6, "neutral": 0.4}.
        labeldistribution = {
            label: round(count / len(records), 3)
            for label, count in labelcounter.items()
        }

        # Return the summarized capture result.
        return {
            "questionkey": questionkey,
            "dominantemotion": dominantemotion,
            "latestemotion": labels[-1],
            "avgconfidence": avgconfidence,
            "samplecount": len(records),
            "durationsec": round(durationsec, 2),
            "labeldistribution": labeldistribution,
            "nosignal": False,
        }

    def Faceboxmax(self, results, frameshape):
        """
        Pick the largest detected face bounding box.

        Parameters:
        - results: YOLO detection results.
        - frameshape: shape of the camera frame.

        Why:
        - The largest face is usually the user sitting in front of the camera.
        - This avoids classifying tiny background faces or false positives.

        How:
        - Clamp each YOLO box to frame boundaries.
        - Compute box area.
        - Keep the box with the largest area.
        """

        # Start with no best box.
        bestbox = None

        # Start with zero area so any valid face is larger.
        bestarea = 0

        # Loop through YOLO results.
        for result in results:
            # Convert detected boxes to a normal NumPy array.
            boxes = result.boxes.xyxy.cpu().numpy()

            # Loop through every detected box.
            for box in boxes:
                # Convert coordinates to integers for image slicing.
                x1, y1, x2, y2 = map(int, box[:4])

                # Clamp coordinates so they remain inside the image.
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(frameshape[1], x2)
                y2 = min(frameshape[0], y2)

                # Skip invalid boxes.
                if x2 <= x1 or y2 <= y1:
                    continue

                # Compute box area.
                area = (x2 - x1) * (y2 - y1)

                # If this box is larger than the current best, keep it.
                if area > bestarea:
                    bestarea = area
                    bestbox = (x1, y1, x2, y2)

        # Return the largest detected face.
        return bestbox

    def Looprun(self):
        """
        Continuous webcam loop that runs in the background thread.

        Why:
        - Emotion detection must happen continuously while the terminal waits for answers.

        How:
        - Read frames from OpenCV.
        - Detect faces using YOLO.
        - Crop the largest face.
        - Predict emotion with the existing classifier.
        - Update smoothed global state.
        - Store samples if capture mode is active.
        - Draw preview window if enabled.
        """

        # Open the webcam.
        cap = cv2.VideoCapture(self.cameraindex)

        # If webcam opening failed, print and stop.
        if not cap.isOpened():
            print("Could not open webcam.")
            self.running = False
            return

        # Use try/finally so the camera always gets released.
        try:
            # Keep running until Stop is called or q is pressed.
            while self.running and not self.stopevent.is_set():
                # Read one frame from the webcam.
                ok, frame = cap.read()

                # If the read failed, skip this iteration.
                if not ok:
                    continue

                # Make a copy for drawing.
                displayframe = frame.copy()

                # Run face detection on the full frame.
                results = self.facemodel(frame, verbose=False)

                # Pick the largest face.
                bestbox = self.Faceboxmax(results, frame.shape)

                # Track whether a face was found in this frame.
                facedetected = False

                # If a face exists, crop it and classify emotion.
                if bestbox is not None:
                    # Unpack the best box.
                    x1, y1, x2, y2 = bestbox

                    # Crop the face region.
                    faceimg = frame[y1:y2, x1:x2]

                    # Skip empty crops.
                    if faceimg.size > 0:
                        # Predict emotion class index and confidence.
                        classidx, confidence = self.inferencer.predict(faceimg)

                        # Convert class index into a human-readable label.
                        label = EMOTIONLABELS[classidx]

                        # Mark that a face was found.
                        facedetected = True

                        # Lock shared state while updating it.
                        with self.lock:
                            # Add the new prediction into the smoothing history.
                            self.recent.append(
                                {"label": label, "confidence": float(confidence)}
                            )

                            # Extract recent labels and confidences.
                            recentlabels = [row["label"] for row in self.recent]
                            recentconf = [row["confidence"] for row in self.recent]

                            # Use majority vote for the stable emotion.
                            stableemotion = Counter(recentlabels).most_common(1)[0][0]

                            # Compute mean confidence over the smoothing window.
                            avgconfidence = sum(recentconf) / len(recentconf)

                            # Update the global snapshot.
                            self.latest = {
                                "latestemotion": label,
                                "stableemotion": stableemotion,
                                "avgconfidence": avgconfidence,
                                "samplecount": len(self.recent),
                                "facedetected": True,
                                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                            }

                            # If we are inside a question-answer window, store this sample.
                            if self.captureactive:
                                self.capturebuffer.append(
                                    {
                                        "label": label,
                                        "confidence": float(confidence),
                                        "time": time.time(),
                                    }
                                )

                        # Draw the face box and label if preview is enabled.
                        if self.display:
                            cv2.rectangle(
                                displayframe, (x1, y1), (x2, y2), (0, 255, 0), 2
                            )
                            cv2.putText(
                                displayframe,
                                f"{stableemotion}: {avgconfidence:.2f}",
                                (x1, max(20, y1 - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.8,
                                (0, 255, 0),
                                2,
                            )

                # If no face was detected in this frame, mark that in the snapshot.
                if not facedetected:
                    with self.lock:
                        self.latest["facedetected"] = False

                # If preview is enabled, draw a footer and show the frame.
                if self.display:
                    # Read a safe copy of the latest state.
                    snap = self.Snapshot()

                    # Build a short footer string.
                    footer = (
                        f"latest={snap['latestemotion']} "
                        f"stable={snap['stableemotion']} "
                        f"face={'yes' if snap['facedetected'] else 'no'}"
                    )

                    # Draw the footer.
                    cv2.putText(
                        displayframe,
                        footer,
                        (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 255),
                        2,
                    )

                    # Draw the quit help text.
                    cv2.putText(
                        displayframe,
                        "Press q in webcam window to stop",
                        (20, 60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 255),
                        2,
                    )

                    # Show the webcam window.
                    cv2.imshow("Emotion Tracker", displayframe)

                    # If q is pressed, stop the tracker.
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        self.running = False
                        self.stopevent.set()
                        break

        # Always release webcam resources.
        finally:
            cap.release()
