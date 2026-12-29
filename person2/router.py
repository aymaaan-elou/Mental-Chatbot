"""Deterministic decision table; not a clinically validated risk assessment."""
import math
from collections.abc import Mapping

LEVELS=("no_risk","mild_risk","moderate_risk","high_risk")
ACTIONS={"no_risk":"generate_standard","mild_risk":"generate_support",
         "moderate_risk":"generate_support_with_referral","high_risk":"escalate_human"}

def _normalize(value):
    if not isinstance(value,str):
        return None
    key=value.strip().lower().replace(" ","_").replace("-","_")
    aliases={"no":"no_risk","mild":"mild_risk","moderate":"moderate_risk","high":"high_risk"}
    key=aliases.get(key,key)
    return key if key in LEVELS else None

def _decision(level,reason):
    return {"effective_level":level,"action":ACTIONS[level],"reason":reason}

def decide_route(niveau, probabilities=None, uncertainty=True):
    """Accept a label or the existing RiskClassifier.predict() dictionary.
    Invalid/missing model output is routed to fixed human-assistance text.
    Near-threshold settings are experimental, not clinical operating points.
    """
    if isinstance(niveau,Mapping):
        result=niveau
        niveau=result.get("risk_level")
        probabilities=result.get("raw_probabilities",probabilities)
        if probabilities is None:
            return _decision("high_risk","missing_model_scores")
    level=_normalize(niveau)
    if level is None:
        return _decision("high_risk","unknown_risk_label")
    if level=="high_risk":
        return _decision(level,"high_risk_no_generation")
    if probabilities is None:
        return _decision(level,"decision_table")
    if not isinstance(probabilities,Mapping) or set(probabilities)!=set(LEVELS):
        return _decision("high_risk","invalid_model_scores")
    try:
        if any(isinstance(v,bool) for v in probabilities.values()):
            raise ValueError()
        scores={k:float(probabilities[k]) for k in LEVELS}
        if any(not math.isfinite(v) or v<0 or v>1 for v in scores.values()):
            raise ValueError()
        if not math.isclose(sum(scores.values()),1.0,abs_tol=0.02):
            raise ValueError()
    except (TypeError,ValueError,OverflowError):
        return _decision("high_risk","invalid_model_scores")
    # Do not downgrade either the reported label or the class with the highest score.
    best=max(LEVELS,key=lambda x:scores[x])
    effective=max((level,best),key=LEVELS.index)
    if effective=="high_risk":
        return _decision(effective,"high_risk_model_score")
    if uncertainty:
        # The existing classifier uses 0.10; the optional 0.08 margin is illustrative.
        if scores["high_risk"]>=0.08:
            return _decision("high_risk","near_high_threshold")
        close=[k for k in LEVELS if scores[best]-scores[k]<=0.05+1e-12]
        upgraded=max([effective,*close],key=LEVELS.index)
        if upgraded!=effective:
            return _decision(upgraded,"near_tied_scores")
    elif scores["high_risk"]>=0.10:
        return _decision("high_risk","high_threshold")
    return _decision(effective,"decision_table")

def route(niveau, probabilities=None, uncertainty=True):
    """Project interface: route(niveau) -> action string."""
    return decide_route(niveau,probabilities,uncertainty)["action"]
