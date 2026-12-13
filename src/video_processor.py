
import cv2
from pathlib import Path


class VideoProcessor:

    def __init__(self, frame_interval=30, max_frames=100):
        self.frame_interval = frame_interval
        self.max_frames = max_frames

    def extract_frames(self, video_path):

        capture = cv2.VideoCapture(str(video_path))

        if not capture.isOpened():
            raise ValueError("Unable to open video file.")

        frames = []
        frame_number = 0

        output_dir = Path("outputs/video_frames")
        output_dir.mkdir(parents=True, exist_ok=True)

        try:
            while capture.isOpened() and len(frames) < self.max_frames:

                success, frame = capture.read()

                if not success:
                    break

                if frame_number % self.frame_interval == 0:

                    frame_path = output_dir / f"frame_{frame_number}.jpg"

                    saved = cv2.imwrite(str(frame_path), frame)

                    if saved:
                        frames.append({
                            "frame_number": frame_number,
                            "frame_path": str(frame_path)
                        })

                frame_number += 1

        finally:
            capture.release()

        if not frames:
            raise ValueError("No video frames could be extracted.")

        return frames
