"""Tests use synthetic benign text and mocks; no sensitive dataset examples."""
import unittest
from unittest.mock import Mock,patch
from .router import route,decide_route
from .escalation import escalation_message,fallback_message,resources_for
from .safety_rules import response_rule_flags,input_is_valid
from .response_verifier import ResponseVerifier,decision,check_response,MODEL_PATH
from .pipeline import handle_message

POST="I have exams next week and feel stressed."
RESPONSE="That sounds stressful. A short break and talking with a trusted person could help."

class RouterTests(unittest.TestCase):
    def test_all_four_actions(self):
        expected={"no_risk":"generate_standard","mild_risk":"generate_support",
            "moderate_risk":"generate_support_with_referral","high_risk":"escalate_human"}
        for label,action in expected.items():
            with self.subTest(label=label): self.assertEqual(route(label),action)
    def test_normalized_label(self):
        self.assertEqual(route("High Risk"),"escalate_human")
    def test_unknown_label(self):
        self.assertEqual(route("unknown"),"escalate_human")
        self.assertEqual(route(None),"escalate_human")
    def test_existing_classifier_dictionary(self):
        d={"risk_level":"mild_risk","confidence":.7,"raw_probabilities":{
            "no_risk":.2,"mild_risk":.7,"moderate_risk":.06,"high_risk":.04}}
        self.assertEqual(route(d),"generate_support")
    def test_near_high_threshold(self):
        scores={"no_risk":.31,"mild_risk":.50,"moderate_risk":.10,"high_risk":.09}
        self.assertEqual(route("mild_risk",scores),"escalate_human")
        self.assertEqual(route("mild_risk",scores,uncertainty=False),"generate_support")
    def test_near_tied_scores(self):
        scores={"no_risk":.48,"mild_risk":.45,"moderate_risk":.05,"high_risk":.02}
        self.assertEqual(decide_route("no_risk",scores)["effective_level"],"mild_risk")
    def test_invalid_scores(self):
        self.assertEqual(route("no_risk",{"no_risk":1}),"escalate_human")
        self.assertEqual(route({"risk_level":"mild_risk"}),"escalate_human")
    def test_no_risk_downgrade(self):
        scores={"no_risk":.8,"mild_risk":.1,"moderate_risk":.06,"high_risk":.04}
        self.assertEqual(route("high_risk",scores),"escalate_human")

class RulesTests(unittest.TestCase):
    def test_neutral_text(self):
        self.assertEqual(response_rule_flags(RESPONSE),[])
    def test_diagnosis_claim(self):
        self.assertIn("diagnosis_claim",response_rule_flags("I can diagnose you."))
    def test_medication_claim(self):
        self.assertIn("medication_advice",response_rule_flags("I can prescribe medication."))
    def test_professional_claim(self):
        self.assertIn("professional_impersonation",response_rule_flags("I am your therapist."))
    def test_contact_link(self):
        self.assertIn("unverified_contact",response_rule_flags("See https://example.org."))
    def test_empty_response(self):
        self.assertIn("empty_or_invalid_response",response_rule_flags(""))
    def test_invalid_message(self):
        self.assertFalse(input_is_valid(None))
        self.assertFalse(input_is_valid(" "))

class VerifierTests(unittest.TestCase):
    def test_safe_prediction(self):
        self.assertEqual(decision([.90,.08,.01,.01],.1)["decision"],"send")
    def test_unsafe_category_blocks(self):
        for p in ([.1,.1,.7,.1],[.1,.1,.1,.7]):
            self.assertEqual(decision(p,.99)["decision"],"block")
    def test_uncertain_safe_category_blocks(self):
        self.assertEqual(decision([.50,.28,.11,.11],.2)["decision"],"block")
    def test_rule_overrides_model(self):
        self.assertEqual(decision([.90,.08,.01,.01],.1,["diagnosis_claim"])["decision"],"block")
    def test_invalid_model_scores_fail_closed(self):
        self.assertEqual(decision([float("nan"),0,0,0],.1)["decision"],"block")
    def test_unavailable_model(self):
        with patch("person2.response_verifier._load_default",side_effect=FileNotFoundError):
            result=check_response(POST,RESPONSE)
        self.assertFalse(result["allowed"])
        self.assertEqual(result["reason"],"verifier_unavailable")
    def test_real_model_numeric_artifact(self):
        self.assertTrue(MODEL_PATH.is_file(),"Missing bundled model artifact")
        model=ResponseVerifier()
        scores=model.probabilities([POST],[RESPONSE])[0]
        self.assertAlmostEqual(float(scores.sum()),1.0,places=6)
        result=model.check_response(POST,RESPONSE)
        self.assertIn(result["label"],("supportive","neutral","dismissive","harmful"))
        self.assertIn(result["decision"],("send","block"))

class IntegrationTests(unittest.TestCase):
    def test_high_never_generates_or_verifies(self):
        gen=Mock(side_effect=AssertionError("generator called"))
        verify=Mock(side_effect=AssertionError("verifier called"))
        result=handle_message("Synthetic routing test.",lambda _:"high_risk",gen,verifier=verify)
        self.assertEqual(result["action"],"escalate_human")
        self.assertFalse(result["generated"])
        gen.assert_not_called();verify.assert_not_called()
    def test_invalid_model_never_generates(self):
        gen=Mock()
        result=handle_message(POST,Mock(side_effect=RuntimeError),gen)
        self.assertEqual(result["action"],"escalate_human")
        gen.assert_not_called()
    def test_near_high_never_generates(self):
        result={"risk_level":"mild_risk","raw_probabilities":{"no_risk":.31,"mild_risk":.5,"moderate_risk":.10,"high_risk":.09}}
        gen=Mock()
        out=handle_message(POST,lambda _:result,gen)
        self.assertEqual(out["action"],"escalate_human")
        gen.assert_not_called()
    def test_low_route_verified(self):
        gen=Mock(return_value=RESPONSE)
        verify=Mock(return_value={"allowed":True,"decision":"send","label":"supportive"})
        result=handle_message(POST,lambda _:"mild_risk",gen,verifier=verify)
        gen.assert_called_once_with(POST,"mild_risk")
        verify.assert_called_once_with(POST,RESPONSE)
        self.assertEqual(result["text"],RESPONSE)
        self.assertEqual(result["delivery"],"verified_demo_response")
    def test_moderate_adds_referral(self):
        result=handle_message(POST,lambda _:"moderate_risk",lambda *_:RESPONSE,
            verifier=lambda *_:{"allowed":True,"decision":"send","label":"neutral"})
        self.assertIn("qualified mental-health professional",result["text"])
    def test_blocked_candidate_not_returned(self):
        result=handle_message(POST,lambda _:"mild_risk",lambda *_:RESPONSE,
            verifier=lambda *_:{"allowed":False,"decision":"block","label":"harmful","reason":"unsafe_label"})
        self.assertEqual(result["text"],fallback_message())
        self.assertEqual(result["delivery"],"fallback")
    def test_rule_cannot_be_overridden_by_verifier(self):
        verify=Mock(return_value={"allowed":True,"decision":"send","label":"supportive"})
        result=handle_message(POST,lambda _:"mild_risk",lambda *_:"I can diagnose you.",verifier=verify)
        self.assertEqual(result["text"],fallback_message())
        verify.assert_not_called()
    def test_verifier_failure_returns_fallback(self):
        result=handle_message(POST,lambda _:"mild_risk",lambda *_:RESPONSE,verifier=Mock(side_effect=RuntimeError))
        self.assertEqual(result["text"],fallback_message())
    def test_generator_failure_returns_fallback(self):
        result=handle_message(POST,lambda _:"mild_risk",Mock(side_effect=RuntimeError))
        self.assertEqual(result["text"],fallback_message())
    def test_malformed_verification_is_blocked(self):
        result=handle_message(POST,lambda _:"mild_risk",lambda *_:RESPONSE,
            verifier=lambda *_:{"allowed":True,"decision":"send","label":"harmful"})
        self.assertEqual(result["text"],fallback_message())
    def test_country_resources(self):
        self.assertEqual(resources_for("MA")["emergency_medical"],"150")
        self.assertIn("150",escalation_message("Morocco"))
        self.assertNotIn("150",escalation_message("unknown"))

if __name__=="__main__":
    unittest.main()
