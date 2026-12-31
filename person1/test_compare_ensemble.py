"""Numerical and screening tests; no real model or sensitive messages needed."""
import unittest
import numpy as np
from .compare_ensemble import blend,validation_gate

def metric(recall=.8,fpr=.04,correct=20):
    return {"high_recall":recall,"high_fpr":fpr,"confusion_matrix":[[correct,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0]]}

class TestEnsemble(unittest.TestCase):
    def test_fixed_average(self):
        p=np.array([[.5,.2,.2,.1]])
        q=np.array([[.7,.1,.1,.1]])
        self.assertTrue(np.allclose(blend(p,q),[[.6,.15,.15,.1]]))
    def test_invalid_shape(self):
        with self.assertRaises(ValueError):blend(np.zeros((1,4)),np.zeros((2,4)))
    def test_bad_probabilities(self):
        p=np.array([[.5,.2,.2,.1]])
        for q in ([[.4,.3,.2,.4]],[[.7,.5,-.1,-.1]],[[np.nan,.1,.1,.8]]):
            with self.assertRaises(ValueError):blend(p,q)
    def test_pass_when_preserves_recall_and_improves(self):
        old=metric(); new=metric(fpr=.02,correct=22)
        self.assertTrue(validation_gate({"existing":old,"ensemble":new},{"existing":old,"ensemble":new})["passed"])
    def test_reject_recall_decrease(self):
        old=metric(); new=metric(recall=.79,fpr=.01,correct=25)
        self.assertFalse(validation_gate({"existing":old,"ensemble":new},{"existing":old,"ensemble":new})["passed"])
    def test_reject_no_short_improvement(self):
        old=metric()
        self.assertFalse(validation_gate({"existing":old,"ensemble":old},{"existing":old,"ensemble":old})["passed"])
    def test_reject_fpr_increase(self):
        old=metric()
        self.assertFalse(validation_gate({"existing":old,"ensemble":metric(fpr=.05)},
                                         {"existing":old,"ensemble":metric(fpr=.01)})["passed"])
if __name__=="__main__":
    unittest.main()
