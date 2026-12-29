import unittest
import numpy as np
import pandas as pd
from .common import predict, metrics, probabilities, fit_temperature, select_threshold, partition_validation

class TestEvaluation(unittest.TestCase):
    def test_original_threshold(self):
        p=np.array([[0.55,0.15,0.18,0.12],[0.6,0.1,0.2,0.1]])
        self.assertEqual(predict(p,0.1).tolist(),[3,0])
        self.assertEqual(predict(p).tolist(),[0,0])
    def test_metrics(self):
        r=metrics(np.array([3,3,0,1]),np.array([3,1,3,1]))
        self.assertEqual(r["high_recall"],0.5)
        self.assertEqual(r["high_fnr"],0.5)
        self.assertEqual(r["high_fpr"],0.5)
    def test_temperature_probabilities(self):
        logits=np.array([[4.,1.,0.,0.],[0.,0.,1.,4.],[0.,4.,0.,0.]])
        t=fit_temperature(logits,np.array([0,3,2]))
        self.assertGreater(t,0)
        self.assertTrue(np.allclose(probabilities(logits,t).sum(axis=1),1))
    def test_threshold_budget(self):
        p=np.array([[0.1,0.1,0.1,0.7],[0.6,0.1,0.1,0.2],
                    [0.8,0.08,0.1,0.02],[0.1,0.8,0.08,0.02]])
        policy,_=select_threshold(p,np.array([3,3,0,1]),0.25)
        self.assertTrue(policy["constraint_met"])
        self.assertEqual(policy["high_recall"],1)
        self.assertLessEqual(policy["high_fpr"],0.25)
    def test_validation_groups(self):
        df=pd.DataFrame({"source_url":[f"group_{i}" for i in range(8) for _ in range(4)],
            "risk_label":["no_risk","mild_risk","moderate_risk","high_risk"]*8})
        cal,sel=partition_validation(df)
        self.assertFalse(set(df.iloc[cal].source_url)&set(df.iloc[sel].source_url))

if __name__=="__main__":
    unittest.main()
