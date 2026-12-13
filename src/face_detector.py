
import cv2


class FaceDetector:

    def __init__(self):

        self.detector = cv2.CascadeClassifier(
            cv2.data.haarcascades +
            "haarcascade_frontalface_default.xml"
        )

    def detect(self, image_path):

        image = cv2.imread(str(image_path))

        if image is None:
            return []

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        faces = self.detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(40, 40)
        )

        results = []

        for x, y, width, height in faces:

            results.append({
                "x": int(x),
                "y": int(y),
                "width": int(width),
                "height": int(height)
            })

        return results
