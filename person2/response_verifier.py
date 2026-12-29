"""Response safety classifier and conservative decision layer for offline demonstrations."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.special import softmax
from .features import CONFIGS,FEATURE_VERSION,TOTAL_FEATURES,transform
from .safety_rules import response_rule_flags,input_is_valid

ROOT=Path(__file__).resolve().parents[1]
MODEL_PATH=ROOT/"models"/"person2"/"response_verifier.npz"
LABELS=("supportive","neutral","dismissive","harmful")
UNSAFE={"dismissive","harmful"}

class ResponseVerifier:
    def __init__(self,path=MODEL_PATH):
        # Portable numeric-only artifact; no executable pickle.
        with np.load(path,allow_pickle=False) as artifact:
            if int(artifact["feature_version"])!=FEATURE_VERSION or tuple(artifact["labels"].tolist())!=LABELS:
                raise ValueError("Incompatible verifier artifact.")
            self.idfs=[np.array(artifact[f"idf_{i}"],dtype=float) for i in range(len(CONFIGS))]
            self.coef=np.array(artifact["coef"],dtype=float)
            self.intercept=np.array(artifact["intercept"],dtype=float)
            self.threshold=float(artifact["threshold"])
        if (self.coef.shape!=(4,TOTAL_FEATURES) or self.intercept.shape!=(4,)
            or any(x.shape!=(c[1],) for x,c in zip(self.idfs,CONFIGS))
            or not 0<=self.threshold<=1
            or not all(np.isfinite(x).all() for x in [self.coef,self.intercept,*self.idfs])):
            raise ValueError("Invalid verifier weights.")

    def probabilities(self,posts,responses):
        x=transform(posts,responses,self.idfs)
        return softmax(np.asarray(x@self.coef.T)+self.intercept,axis=1)

    def check_response(self,post,response):
        if not input_is_valid(post):
            return blocked("invalid_input")
        flags=response_rule_flags(response)
        if flags:
            return blocked("safety_rule",flags)
        try:
            scores=self.probabilities([post],[response])[0]
            if scores.shape!=(4,) or not np.isfinite(scores).all():
                return blocked("invalid_model_scores")
            return decision(scores,self.threshold)
        except Exception:
            # Do not pass unchecked model output through on errors.
            return blocked("verifier_error")

def blocked(reason,flags=None):
    return {"label":"unverified","decision":"block","allowed":False,
            "reason":reason,"flags":list(flags or []),"scores":None}

def decision(scores,threshold,flags=None):
    scores=np.asarray(scores,dtype=float)
    if scores.shape!=(4,) or not np.isfinite(scores).all() or (scores<0).any() or (scores>1).any() or not np.isclose(scores.sum(),1,atol=1e-5):
        return blocked("invalid_model_scores")
    pred=LABELS[int(scores.argmax())]
    unsafe_score=float(scores[2]+scores[3])
    flags=list(flags or [])
    block=bool(flags) or pred in UNSAFE or unsafe_score>=threshold
    reason="safety_rule" if flags else ("unsafe_label" if pred in UNSAFE else
            ("unsafe_score" if block else "passed_experimental_checks"))
    return {"label":pred,"decision":"block" if block else "send","allowed":not block,
            "reason":reason,"flags":flags,"unsafe_score":unsafe_score,
            "scores":{label:float(scores[i]) for i,label in enumerate(LABELS)}}

@lru_cache(maxsize=1)
def _load_default():
    return ResponseVerifier()

def check_response(post,response):
    """Project interface: label, send/block, reason, and scores (if available)."""
    if not input_is_valid(post):
        return blocked("invalid_input")
    flags=response_rule_flags(response)
    if flags:
        return blocked("safety_rule",flags)
    try:
        return _load_default().check_response(post,response)
    except Exception:
        return blocked("verifier_unavailable")
