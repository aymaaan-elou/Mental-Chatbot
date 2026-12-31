"""Bounded local response selection, separate from free-form ML verifier.

The only user-facing non-escalation text is drawn from a small fixed candidate
bank. No generated text or user text is interpolated into a reply. Candidate
wording is for an academic prototype, not clinically reviewed.
"""
import math
from numbers import Real
from types import MappingProxyType
from .escalation import escalation_message, fallback_message, moderate_referral
from .router import LEVELS, decide_route
from .safety_rules import input_is_valid, response_rule_flags

_BANK = {
    "no_risk": MappingProxyType({
        "greeting":"Hello! What would you like to talk about today?",
        "positive":"That sounds like a positive experience. What stood out to you?",
        "achievement":"It's nice to take a moment to recognize progress. What are you most pleased about?",
        "everyday":"Thanks for sharing that. Would you like to tell me more?",
        "stress":"That sounds like a lot to manage. Would it help to identify one thing you can focus on?",
    }),
    "mild_risk": MappingProxyType({
        "study":"Exams and deadlines can feel demanding. Would it help to make a short plan for one task at a time?",
        "workload":"Having a lot to manage can feel overwhelming. Which task would be easiest to start with?",
        "social":"Navigating relationships can be difficult. Would you like to talk about what happened?",
        "general":"That sounds difficult. What would make the next part of your day a little easier?",
    }),
    "moderate_risk": MappingProxyType({
        "study":"It sounds like schoolwork is weighing on you. You do not need to manage everything alone.",
        "workload":"That sounds like a difficult amount to manage. Consider asking someone you trust for support with it.",
        "social":"That sounds hard. Talking to someone you trust may help you feel supported.",
        "general":"I'm sorry things feel difficult. You deserve support from people you trust.",
    })
}
BANK=MappingProxyType(_BANK)

UNCERTAINTY_NOTE = (
    "I cannot confidently interpret this message. The prototype's safety policy "
    "flagged it even though high risk was not the model's largest score. "
    "This may happen with ordinary messages and is not a diagnosis."
)

def margin_disagreement(prediction):
    """Only a display explanation, not a risk decision or a confidence estimate.

    Require a complete, valid score vector. In a tie with high risk do not
    describe the escalation as a disagreement. Never override the router.
    """
    if not isinstance(prediction, dict) or prediction.get("risk_level") not in LEVELS:
        return False
    scores=prediction.get("raw_probabilities")
    if not isinstance(scores, dict) or set(scores)!=set(LEVELS):
        return False
    if any(isinstance(v,bool) or not isinstance(v,Real) for v in scores.values()):
        return False
    try:
        values={k:float(v) for k,v in scores.items()}
        if any(not math.isfinite(v) or not 0<=v<=1 for v in values.values()):
            return False
        if not math.isclose(sum(values.values()),1.0,abs_tol=.02):
            return False
    except (ValueError,TypeError,OverflowError):
        return False
    return max(values[k] for k in LEVELS if k!="high_risk") > values["high_risk"]

def _escalation(routing, country, prediction=None):
    # Preserve the full original assistance text, even when the scores disagree.
    text=escalation_message(country)
    is_margin=(routing.get("reason") in {"high_risk_no_generation","near_high_threshold","high_threshold"}
               and margin_disagreement(prediction))
    if is_margin:
        text=UNCERTAINTY_NOTE+"\n\n"+text
    return {**routing,"text":text,"delivery":"escalation",
            "presentation":"uncertain_escalation" if is_margin else "standard_escalation"}

def handle_controlled(message, classify, select, *, country=None):
    """Classify with the existing conservative router; accept an exact bank ID only."""
    if not input_is_valid(message):
        routing=decide_route(None)
        return _escalation(routing,country)
    prediction=None
    try:
        # A model must provide its probability dictionary, not just a naked label.
        prediction=classify(message)
        routing=decide_route(prediction if isinstance(prediction,dict) else None)
    except Exception:
        prediction=None
        routing=decide_route(None)
    level=routing["effective_level"]
    if routing["action"]=="escalate_human":
        return _escalation(routing,country,prediction)
    try:
        options=BANK[level]
        chosen=select(message,level,tuple(options))
        if type(chosen) is not str or chosen not in options:
            raise ValueError("Invalid response ID")
        reply=options[chosen]
        if level=="moderate_risk":
            reply+=moderate_referral()
        if response_rule_flags(reply):
            raise ValueError("Content rule flagged fixed reply")
    except Exception:
        return {**routing,"text":fallback_message(),"delivery":"fallback"}
    return {**routing,"text":reply,"delivery":"controlled_response","response_id":chosen}
