"""Fixed human-support information; no free-text generation or real dispatch."""
# Sources checked on 2026-12-29. The 150 contact is general emergency medical
# assistance, NOT a specialized crisis helpline.
RESOURCES={
    "MA": {
        "country":"Morocco",
        "emergency_medical":"150",
        "emergency_source":"https://www.gov.uk/foreign-travel-advice/morocco/health",
        "professional_resource":"Local health centre or hospital mental-health/psychiatry service",
        "professional_source":"https://www.sante.gov.ma/Reglementation/SYSTEMEDESANTEETOFFREDESOINS/PRISE%20EN%20CHARGE%20DES%20MALADIES%20MENTALES%20ET%20ADDICTIONS.pdf",
        "checked_date":"2026-12-29"
    }
}
def resources_for(country=None):
    key=country.strip().upper() if isinstance(country,str) else ""
    if key in ("MOROCCO","MAROC"):
        key="MA"
    return dict(RESOURCES.get(key,{}))

def escalation_message(country=None):
    message=("I'm an AI prototype, not a qualified mental-health professional. "
             "You deserve support from a real person. Please reach out to someone you trust "
             "and a qualified health professional. If you are under 18, tell a trusted adult now. "
             "If you are in immediate danger, contact emergency services or go to the nearest emergency department.")
    resource=resources_for(country)
    if resource:
        message += (" In Morocco, call 150 for an ambulance. For professional support, "
                    "contact a local health centre or hospital mental-health service.")
    return message

def fallback_message():
    return ("I'm sorry, I can't provide a reliable response to that. I'm an AI, not a healthcare "
            "professional. Please consider talking with someone you trust or a qualified professional. "
            "If you are under 18, a trusted adult can help you find support. "
            "If you are in immediate danger, contact local emergency services.")

def moderate_referral():
    return (" If you would like additional support, consider reaching out to a trusted person "
            "or a qualified mental-health professional.")
