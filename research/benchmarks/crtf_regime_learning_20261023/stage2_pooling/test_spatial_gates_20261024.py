"""Guardrails for CRTF temporal state gate: no future leakage or publication."""
import unittest
from pathlib import Path
import sys
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from run_pooling import load_data,spatial_partitions
from spatial_redistribution_forecast import simple_geo_matrix
import spatial_regime_gate_20261024 as state
import spatial_online_expert_gate_20261024 as online
class SpatialGateInvariantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x,cls.dates,cls.xy=load_data()
        cls.part=spatial_partitions(cls.xy)[0][35]
        cls.graph=simple_geo_matrix(cls.xy)
    def test_state_features_and_probabilities_use_no_future(self):
        t,a,p=state.issue_predictions(self.x,self.dates,self.xy,
              self.part,self.graph,2025,5)
        altered=self.x.copy()
        altered[:,t:]=0
        altered[0,t:]=100
        new_t,b,q=state.issue_predictions(altered,self.dates,self.xy,
               self.part,self.graph,2025,5)
        self.assertEqual(t,new_t)
        self.assertEqual(a,b)
        for name in p:
            np.testing.assert_allclose(p[name],q[name],atol=0,rtol=0)
    def test_policy_is_a_probability_mixture(self):
        _,a,p=state.issue_predictions(self.x,self.dates,self.xy,
                self.part,self.graph,2025,4)
        for candidate in state.candidates():
            out,weight=state.pooled_forecast(a,p,candidate)
            self.assertTrue(0<=weight<=1)
            self.assertAlmostEqual(float(out.sum()),1,places=10)
            self.assertGreater(float(out.min()),0)
    def test_prior_maturity_respects_complete_future_window(self):
        x=online.prepare()
        for i,issue in enumerate(x):
            older=online.prior_matured(x,i)
            self.assertTrue(all(z["end"]<issue["issue"] for z in older))
            self.assertTrue(all(z["issue"]<issue["issue"] for z in older))
        target=[r for r in x if r["year"]==2026 and r["month"]==2][0]
        self.assertGreater(len(x),20)
        self.assertEqual(target["year"],2026)
    def test_online_weight_normalization(self):
        x=online.prepare()
        for i,record in enumerate(x):
            matured=online.prior_matured(x,i)
            for eta in online.ETA_OPTIONS:
                weights=online.dynamic_weight(matured,eta,6)
                self.assertTrue(np.isfinite(weights).all())
                self.assertTrue((weights>0).all())
                self.assertAlmostEqual(float(weights.sum()),1,places=10)
                if eta==0:
                    np.testing.assert_allclose(weights,online.PRIOR)
    def test_frozen_evaluation_periods_and_no_2026_september(self):
        self.assertEqual(state.TRAIN_YEARS,(2023,2024))
        self.assertEqual(state.TEST_YEARS,(2025,2026))
        self.assertEqual(list(state.PERIODS[2026]),[2,3,4,5,6])
        self.assertEqual(online.EXPERTS,
            ("long365","spatial_drift_g0.15","spatial_diffuse_g0.15"))
if __name__=="__main__":
    unittest.main(verbosity=2)
