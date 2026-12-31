"""Technical fixtures only: arbitrary labels on mundane toy strings, not risk annotations."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from .evaluate_reviewed_short import read_reviewed,verify_no_overlap,head_probabilities,load_head,MODEL,LABELS
from .short_risk_data import key

class TestReviewed(unittest.TestCase):
    def fixture(self):
        return pd.DataFrame({"record_id":["a","b","c","d"],
                "post":["A paper notebook.","A blue pencil.","A square clock.","A wooden chair."],
                "risk_label":list(LABELS),"source_group":["g1","g2","g3","g4"],"review_status":["approved"]*4})
    def read(self,d):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"fixture.csv"
            d.to_csv(p,index=False)
            return read_reviewed(p)
    def test_valid_metadata(self):
        self.assertEqual(len(self.read(self.fixture())),4)
    def test_pending_rejected(self):
        d=self.fixture();d.loc[0,"review_status"]="pending"
        with self.assertRaises(ValueError):self.read(d)
    def test_missing_class_rejected(self):
        with self.assertRaises(ValueError):self.read(self.fixture().iloc[:3])
    def test_duplicate_message_rejected(self):
        d=self.fixture();d.loc[1,"post"]=d.loc[0,"post"].upper()
        with self.assertRaises(ValueError):self.read(d)
    def test_overlapping_prior_text_rejected(self):
        with self.assertRaises(ValueError):
            verify_no_overlap(self.fixture(),{key("A paper notebook.")},set())
    def test_overlapping_prior_group_rejected(self):
        with self.assertRaises(ValueError):
            verify_no_overlap(self.fixture(),set(),{"g2"})
    def test_new_set_passes_exact_check(self):
        verify_no_overlap(self.fixture(),{key("A yellow pen.")},{"x"})
    def test_numeric_head(self):
        x=np.zeros((2,3))
        p=head_probabilities(x,(np.zeros(3),np.ones(3),np.zeros((4,3)),np.zeros(4)))
        self.assertTrue(np.allclose(p,.25))
    def test_head_revision(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"head.npz"
            np.savez(p,encoder=MODEL,revision="test-revision",labels=np.asarray(LABELS),
                     mean=np.zeros(3),scale=np.ones(3),coef=np.zeros((4,3)),intercept=np.zeros(4))
            self.assertEqual(len(load_head(p,"test-revision")),4)
            with self.assertRaises(ValueError):load_head(p,"wrong")
if __name__=="__main__":
    unittest.main()
