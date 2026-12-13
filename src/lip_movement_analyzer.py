
import cv2
import numpy as np

class LipMovementAnalyzer:
    def __init__(self):
        self.face_detector = cv2.CascadeClassifier(
            cv2.data.haarcascades +
            "haarcascade_frontalface_default.xml"
        )

    def analyze(self, video_path, frame_interval=5):
        capture = cv2.VideoCapture(str(video_path))

        if not capture.isOpened():
            raise ValueError("Unable to open video")

        fps = capture.get(cv2.CAP_PROP_FPS)

        if fps <= 0:
            capture.release()
            raise ValueError("Invalid video frame rate")

        frame_number = 0
        measurements = []

        while capture.isOpened():
            success, frame = capture.read()

            if not success:
                break

            if frame_number % frame_interval == 0:
                gray = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2GRAY
                )

                faces = self.face_detector.detectMultiScale(
                    gray,
                    scaleFactor=1.1,
                    minNeighbors=5,
                    minSize=(60, 60)
                )

                for (x, y, width, height) in faces:
                    face = gray[y:y + height, x:x + width]

                    mouth_region = face[
                        int(height * 0.60):int(height * 0.95),
                        int(width * 0.15):int(width * 0.85)
                    ]

                    if mouth_region.size == 0:
                        continue

                    measurements.append({
                        "timestamp": frame_number / fps,
                        "mouth_intensity": float(
                            np.std(mouth_region)
                        )
                    })

            frame_number += 1

        capture.release()

        values = [
            item["mouth_intensity"]
            for item in measurements
        ]

        variation = (
            float(np.std(values))
            if len(values) > 1 else 0.0
        )

        return {
            "measurements": measurements,
            "sample_count": len(measurements),
            "mouth_intensity_variation": variation,
            "status": (
                "Measurements available"
                if measurements
                else "No face or mouth region detected"
            )
        }