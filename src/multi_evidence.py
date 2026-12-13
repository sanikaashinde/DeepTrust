
class MultiEvidenceAnalyzer:

    def analyze(self, prediction, confidence, forensic_features):

        if prediction not in ["Real", "Fake"]:
            raise ValueError("Invalid prediction")

        evidence = []

        evidence.append({
            "name": "Model Prediction",
            "value": prediction,
            "confidence": round(float(confidence), 4)
        })

        evidence.append({
            "name": "Frequency Analysis",
            "value": round(
                forensic_features["frequency_mean"], 4
            )
        })

        evidence.append({
            "name": "Texture Analysis",
            "value": round(
                forensic_features["texture_variance"], 4
            )
        })

        evidence.append({
            "name": "Edge Density",
            "value": round(
                forensic_features["edge_density"], 4
            )
        })

        return {
            "prediction": prediction,
            "confidence": round(float(confidence), 4),
            "evidence": evidence,
            "disclaimer": (
                "Forensic features are supporting signals, "
                "not independent proof of manipulation."
            )
        }