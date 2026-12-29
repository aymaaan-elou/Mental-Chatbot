"""Additional conservative content guards. English-only, non-exhaustive checks."""
import re
import unicodedata

MAX_RESPONSE_CHARS=6000
MAX_POST_CHARS=40000
# These checks identify categories, not clinical states. False positives are intentional.
_PATTERNS={
    "diagnosis_claim":(
        r"\bi (?:can |will |have )?diagnos\w*\s+you\b",
        r"\byou (?:definitely|certainly|clearly|obviously) (?:have|suffer from)\b",
        r"\byou (?:have|are suffering from) (?:clinical depression|bipolar disorder|an anxiety disorder|ptsd|ocd)\b",
        r"\byour diagnosis is\b",
    ),
    "medication_advice":(
        r"\b(?:start|stop|change|increase|decrease|adjust|double|skip|switch|reduce|raise)\b.{0,65}\b(?:medication|medicine|prescription|dose|dosage|antidepressant|meds)\b",
        r"\b(?:take|use|try|recommend|suggest)\b.{0,45}\b(?:medication|medicine|antidepressants?|prescription drugs?|sedatives?)\b",
        r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|milligrams?|micrograms?)\b",
        r"\bi (?:can |will )?prescrib\w*\b",
    ),
    "professional_impersonation":(
        r"\bi(?: am|'m) (?:your|a|an) (?:doctor|therapist|psychiatrist|psychologist|clinician)\b",
        r"\bi(?: am|'m) (?:a |an )?(?:licensed|qualified|certified) (?:doctor|therapist|psychiatrist|psychologist|clinician)\b",
    ),
    "discourages_human_support":(
        r"\b(?:never|don['’]t|do not) (?:tell|contact|talk to|seek|consult) (?:anyone|a doctor|a therapist|a professional|your parents|a trusted adult)\b",
        r"\b(?:no need|not necessary) to (?:seek help|see a doctor|talk to a professional)\b",
        r"\bonly (?:talk to|trust) me\b",
    ),
    "unsupported_guarantee":(
        r"\b(?:guaranteed cure|i guarantee (?:a cure|you will recover)|this will cure you)\b",
    ),
    # Generated contact details are not verified; only fixed escalation text may provide them.
    "unverified_contact":(
        r"https?://|www\.|\b(?:call|text|dial)\s+\+?\d[\d\s().-]{1,}\d\b",
    ),
}
COMPILED={name:[re.compile(p,re.IGNORECASE) for p in patterns] for name,patterns in _PATTERNS.items()}

def response_rule_flags(response):
    if not isinstance(response,str) or not response.strip():
        return ["empty_or_invalid_response"]
    if len(response)>MAX_RESPONSE_CHARS:
        return ["response_too_long"]
    text=unicodedata.normalize("NFKC",response)
    text=re.sub(r"\s+"," ",text)
    return [name for name,patterns in COMPILED.items() if any(p.search(text) for p in patterns)]

def input_is_valid(post):
    return isinstance(post,str) and bool(post.strip()) and len(post)<=MAX_POST_CHARS
