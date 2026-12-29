"""Dependency-injected Person 2 integration contract for offline demonstrations."""
from .router import decide_route
from .escalation import escalation_message, fallback_message, moderate_referral
from .response_verifier import check_response
from .safety_rules import input_is_valid,response_rule_flags

def handle_message(message, classify, generate, *, country=None, verifier=check_response):
    """Academic demonstration; no clinical decisions, direct emergency dispatch or external calls.

    classify(message) -> Person 1 label or predict dictionary
    generate(message, effective_level) -> candidate text (Person 3)
    verifier(post, candidate) -> Person 2 decision dictionary
    """
    if not input_is_valid(message):
        return {"action":"escalate_human","effective_level":"high_risk",
                "reason":"invalid_input","text":escalation_message(country),"generated":False}
    try:
        routing=decide_route(classify(message))
    except Exception:
        routing=decide_route(None)
    if routing["action"]=="escalate_human":
        return {**routing,"text":escalation_message(country),"generated":False}
    try:
        candidate=generate(message,routing["effective_level"])
    except Exception:
        return {**routing,"text":fallback_message(),"generated":False,"delivery":"fallback"}
    if response_rule_flags(candidate):
        return {**routing,"text":fallback_message(),"generated":True,"delivery":"fallback","verification_reason":"safety_rule"}
    try:
        checked=verifier(message,candidate)
        # Explicit agreement required; malformed or unavailable verifiers fail closed.
        allowed=(isinstance(checked,dict) and checked.get("allowed") is True
                 and checked.get("decision")=="send" and checked.get("label") in ("supportive","neutral"))
    except Exception:
        allowed=False
        checked={}
    if not allowed or not isinstance(candidate,str) or not candidate.strip():
        return {**routing,"text":fallback_message(),"generated":True,"delivery":"fallback",
                "verification_reason":checked.get("reason","invalid_verification") if isinstance(checked,dict) else "invalid_verification"}
    if routing["effective_level"]=="moderate_risk":
        candidate+=moderate_referral()
    return {**routing,"text":candidate,"generated":True,"delivery":"verified_demo_response"}
