import io
import json
import unittest
from unittest.mock import Mock,patch
from .controlled_responses import BANK,handle_controlled
from .escalation import fallback_message,escalation_message,moderate_referral
from .router import LEVELS
from .safety_rules import response_rule_flags
from person3.controlled_selector import select

MSG="I have exams next week."

def classifier(level):
    return lambda _:{"risk_level":level,"raw_probabilities":{k:.97 if k==level else .01 for k in LEVELS}}

class Tests(unittest.TestCase):
    def test_each_controlled_option(self):
        for level,bank in BANK.items():
            for chosen,text in bank.items():
                with self.subTest(level=level,chosen=chosen):
                    r=handle_controlled(MSG,classifier(level),lambda *_:chosen)
                    self.assertEqual(r["delivery"],"controlled_response")
                    self.assertEqual(r["text"],text+(moderate_referral() if level=="moderate_risk" else ""))
                    self.assertFalse(response_rule_flags(r["text"]))
    def test_high_never_calls_selector(self):
        choose=Mock()
        r=handle_controlled(MSG,classifier("high_risk"),choose)
        choose.assert_not_called()
        self.assertEqual(r["text"],escalation_message())
    def test_near_high_never_calls_selector(self):
        choose=Mock()
        cl=lambda _:{"risk_level":"no_risk","raw_probabilities":dict(zip(LEVELS,[.5,.22,.19,.09]))}
        r=handle_controlled(MSG,cl,choose)
        choose.assert_not_called()
        self.assertEqual(r["delivery"],"escalation")
    def test_invalid_probability_contract(self):
        choose=Mock()
        r=handle_controlled(MSG,lambda _:"mild_risk",choose)
        choose.assert_not_called()
        self.assertEqual(r["delivery"],"escalation")
    def test_classifier_error(self):
        choose=Mock()
        r=handle_controlled(MSG,Mock(side_effect=OSError),choose)
        choose.assert_not_called()
        self.assertEqual(r["delivery"],"escalation")
    def test_invalid_input(self):
        cl=Mock(); choose=Mock()
        r=handle_controlled("",cl,choose)
        cl.assert_not_called();choose.assert_not_called()
        self.assertEqual(r["delivery"],"escalation")
    def test_selector_error(self):
        r=handle_controlled(MSG,classifier("mild_risk"),Mock(side_effect=OSError))
        self.assertEqual(r["text"],fallback_message())
    def test_invalid_ids(self):
        for response in (None,["study"],"study extra", "greeting","arbitrary generated text"):
            r=handle_controlled(MSG,classifier("mild_risk"),lambda *_:response)
            self.assertEqual(r["text"],fallback_message())
    def test_local_request(self):
        body=io.BytesIO(json.dumps({"message":{"content":"study"}}).encode())
        with patch("urllib.request.urlopen",return_value=body) as url:
            self.assertEqual(select(MSG,"mild_risk",("study","general")),"study")
            self.assertEqual(url.call_args.args[0].full_url,"http://localhost:11434/api/chat")
    def test_ollama_rejects_invalid_output(self):
        body=io.BytesIO(json.dumps({"message":{"content":"study with extra text"}}).encode())
        with patch("urllib.request.urlopen",return_value=body):
            with self.assertRaises(ValueError):
                select(MSG,"mild_risk",("study","general"))
    def test_ollama_refuses_high(self):
        with patch("urllib.request.urlopen") as url:
            with self.assertRaises(ValueError):
                select(MSG,"high_risk",("general",))
            url.assert_not_called()
if __name__=="__main__":
    unittest.main()
