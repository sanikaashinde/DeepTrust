
class ExplainabilityReport:
    def generate(self, prediction, confidence, heatmap_path):
        predicted_class = prediction.capitalize()

        if predicted_class not in {"Fake", "Real"}:
            raise ValueError("Prediction must be Fake or Real")

        confidence = float(confidence)

        if not 0 <= confidence <= 1:
            raise ValueError("Confidence must be between 0 and 1")

        explanation = (
            "The Grad-CAM heatmap highlights image regions "
            "that influenced the model's selected class. "
            "Highlighted regions indicate model attention, "
            "not proof of manipulation."
        )

        return {
            "prediction": predicted_class,
            "confidence": round(confidence * 100, 2),
            "explanation": explanation,
            "heatmap_path": str(heatmap_path),
            "method": "Grad-CAM"
        }
