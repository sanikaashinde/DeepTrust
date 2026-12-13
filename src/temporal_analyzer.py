class TemporalAnalyzer:

    def analyze(self, predictions):

        if not predictions:
            raise ValueError("No frame predictions available")

        fake_scores = [
            float(item["fake_probability"])
            for item in predictions
        ]

        average_fake = sum(fake_scores) / len(fake_scores)
        variation = max(fake_scores) - min(fake_scores)

        fake_frames = sum(score >= 0.5 for score in fake_scores)
        total_frames = len(fake_scores)
        fake_ratio = fake_frames / total_frames

        prediction = "Fake" if average_fake >= 0.5 else "Real"

        return {
            "video_prediction": prediction,
            "average_fake_probability": round(average_fake, 4),
            "temporal_variation": round(variation, 4),
            "fake_frame_ratio": round(fake_ratio, 4),
            "total_frames_analyzed": total_frames
        }
