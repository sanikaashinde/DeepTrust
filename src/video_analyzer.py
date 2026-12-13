from pathlib import Path

from src.video_processor import VideoProcessor
from src.face_detector import FaceDetector
from src.video_predictor import VideoPredictor
from src.temporal_analyzer import TemporalAnalyzer


class VideoAnalyzer:

    def __init__(self, model):
        self.processor = VideoProcessor()
        self.face_detector = FaceDetector()
        self.predictor = VideoPredictor(model)
        self.temporal = TemporalAnalyzer()

    def analyze(self, video_path):

        video_path = Path(video_path)

        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        frames = self.processor.extract_frames(video_path)
        predictions = []

        for frame in frames:

            faces = self.face_detector.detect(frame["frame_path"])

            if not faces:
                continue

            result = self.predictor.predict_frame(
                frame["frame_path"]
            )

            result["frame_number"] = frame["frame_number"]
            result["faces_detected"] = len(faces)

            predictions.append(result)

        if not predictions:
            raise ValueError(
                "No faces detected in the extracted video frames."
            )

        summary = self.temporal.analyze(predictions)

        return {
            "summary": summary,
            "frame_predictions": predictions
        }
