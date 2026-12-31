"""Regression checks on route explanations; no real sensitive content."""
import io
import json
import unittest
from unittest.mock import Mock,patch
from .controlled_responses import handle_controlled,UNCERTAINTY_NOTE,margin_disagreement
from .escalation import escalation_message
from .router import LEVELS,decide_route
from person3.controlled_selector import select

MESSAGE="I had a great day today."

def prediction(label,values):
    return {"risk_level":label,"raw_probabilities":dict(zip(LEVELS,values))}

class PresentationTests(unittest.TestCase):
    def assert_unchanged_escalation(self,p,uncertain):
        choose=Mock()
        decision=handle_controlled(MESSAGE,lambda _:p,choose,country="MA")
        choose.assert_not_called()
        expected=decide_route(p if isinstance(p,dict) else None)
        self.assertEqual(decision["action"],expected["action"])
        self.assertEqual(decision["effective_level"],expected["effective_level"])
        self.assertEqual(decision["reason"],expected["reason"])
        self.assertEqual(decision["delivery"],"escalation")
        self.assertEqual(decision["presentation"],"uncertain_escalation" if uncertain else "standard_escalation")
        self.assertEqual(decision["text"],(UNCERTAINTY_NOTE+"\n\n" if uncertain else "")+escalation_message("MA"))

    def test_threshold_forced_high(self):
        self.assert_unchanged_escalation(prediction("high_risk",(.372,.234,.217,.177)),True)
    def test_margin_escalation(self):
        self.assert_unchanged_escalation(prediction("no_risk",(.44,.23,.244,.086)),True)
    def test_high_top(self):
        self.assert_unchanged_escalation(prediction("high_risk",(.1,.1,.1,.7)),False)
    def test_high_tied_top(self):
        self.assert_unchanged_escalation(prediction("high_risk",(.4,.1,.1,.4)),False)
    def test_reported_lower_but_high_top(self):
        self.assert_unchanged_escalation(prediction("no_risk",(.2,.1,.1,.6)),False)
    def test_invalid_scores_unchanged(self):
        for scores in ({},{"high_risk":.5},dict(zip(LEVELS,[.4,.3,.2,float("nan")])),
                       dict(zip(LEVELS,[.7,.3,.2,.1])),dict(zip(LEVELS,[True,.0,.0,.0]))):
            with self.subTest(kind=str(type(scores))):
                p={"risk_level":"high_risk","raw_probabilities":scores}
                self.assertFalse(margin_disagreement(p))
                self.assert_unchanged_escalation(p,False)
    def test_missing_scores_unchanged(self):
        self.assert_unchanged_escalation({"risk_level":"high_risk"},False)
    def test_invalid_label_unchanged(self):
        self.assert_unchanged_escalation(prediction("unexpected",(.5,.2,.2,.1)),False)
    def test_model_failure_unchanged(self):
        choose=Mock()
        d=handle_controlled(MESSAGE,Mock(side_effect=OSError),choose,country="MA")
        choose.assert_not_called()
        self.assertEqual(d["text"],escalation_message("MA"))
        self.assertEqual(d["presentation"],"standard_escalation")
    def test_lower_risk_uses_same_bank(self):
        for level,id_,scores in (("no_risk","positive",(.97,.01,.01,.01)),
                                  ("mild_risk","workload",(.01,.97,.01,.01)),
                                  ("moderate_risk","study",(.01,.01,.97,.01))):
            d=handle_controlled(MESSAGE,lambda _:prediction(level,scores),lambda *_:id_)
            self.assertEqual(d["delivery"],"controlled_response")
            self.assertEqual(d["response_id"],id_)
    def test_selector_category_meanings(self):
        body=io.BytesIO(json.dumps({"message":{"content":"workload"}}).encode())
        with patch("urllib.request.urlopen",return_value=body) as url:
            self.assertEqual(select("I have many tasks.","mild_risk",("study","workload")),"workload")
            payload=json.loads(url.call_args.args[0].data)
            self.assertIn("Category meanings",payload["messages"][0]["content"])
            self.assertIn("Allowed IDs: study, workload",payload["messages"][0]["content"])
    def test_selector_rejects_unknown_categories(self):
        with patch("urllib.request.urlopen") as url:
            with self.assertRaises(ValueError):
                select(MESSAGE,"no_risk",("not_in_bank",))
            url.assert_not_called()

if __name__=="__main__":
    unittest.main()
