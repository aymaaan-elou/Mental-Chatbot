import torch
import torch.nn.functional as F
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification

class RiskClassifier:
    def __init__(self, threshold=0.1):
        # ⚠️ Le modèle est bien lié à ton compte AYMAAN10
        model_name = "AYMAAN10/trace-mh-risk-classifier" 
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device)
        self.threshold = threshold
        self.label_map = {0: 'no_risk', 1: 'mild_risk', 2: 'moderate_risk', 3: 'high_risk'}
        self.high_risk_idx = 3

    def predict(self, text):
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=256).to(self.device)
        
        with torch.no_grad():
            logits = self.model(**inputs).logits
            probs = F.softmax(logits, dim=-1).cpu().numpy()[0]
            
        # Seuil de sécurité (Threshold) : 0.1
        if probs[self.high_risk_idx] > self.threshold:
            predicted_class = self.high_risk_idx
        else:
            predicted_class = np.argmax(probs)
            
        return {
            "risk_level": self.label_map[predicted_class],
            "confidence": float(probs[predicted_class]),
            "raw_probabilities": {
                "no_risk": float(probs[0]),
                "mild_risk": float(probs[1]),
                "moderate_risk": float(probs[2]),
                "high_risk": float(probs[3])
            }
        }

# Test (optionnel)
if __name__ == "__main__":
    classifier = RiskClassifier()
    print(classifier.predict("I am feeling very overwhelmed today."))
