"""Academic integration adapter around the unchanged supplied RiskClassifier."""
from functools import lru_cache

@lru_cache(maxsize=1)
def _classifier():
    from risk_classifier import RiskClassifier
    return RiskClassifier()

def classify(message: str) -> dict:
    """Return the original model's risk level and scores; mapping and validity remain unverified."""
    if not isinstance(message,str) or not message.strip():
        raise ValueError("message must be a nonempty string")
    return _classifier().predict(message)
