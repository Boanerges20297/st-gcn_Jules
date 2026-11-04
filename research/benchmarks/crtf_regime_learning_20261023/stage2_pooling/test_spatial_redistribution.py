"""Deterministic invariants for spatial redistribution experiments."""
import json
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from spatial_redistribution_forecast import (
    HERE,load_data,simple_geo_matrix,forecasts,loss
)
class SpatialRedistributionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x,cls.dates,cls.xy=load_data()
        cls.t=int(np.where(cls.dates==pd.Timestamp("2025-05-01"))[0][0])
        cls.W=simple_geo_matrix(cls.xy)
    def test_probabilities_sum_one(self):
        q=forecasts(self.x,self.t,self.xy,self.W)
        self.assertGreaterEqual(len(q),10)
        for name,p in q.items():
            self.assertEqual(len(p),121,name)
            self.assertTrue(np.all(np.isfinite(p)),name)
            self.assertGreater(float(p.min()),0,name)
            self.assertAlmostEqual(float(p.sum()),1,places=10,msg=name)
    def test_all_future_changes_leave_predictions_unchanged(self):
        original=forecasts(self.x,self.t,self.xy,self.W)
        broken=self.x.copy()
        broken[:,self.t+1:self.t+120]=0
        broken[0,self.t+1:self.t+120]=50
        new=forecasts(broken,self.t,self.xy,self.W)
        for name in original:
            np.testing.assert_allclose(original[name],new[name],atol=0,rtol=0)
    def test_no_direct_future_information_at_issue_day(self):
        original=forecasts(self.x,self.t,self.xy,self.W)
        altered=self.x.copy()
        altered[:,self.t]=1000
        new=forecasts(altered,self.t,self.xy,self.W)
        for name in original:
            np.testing.assert_allclose(original[name],new[name],atol=0,rtol=0)
    def test_neighborhood_transport_is_mass_conserving(self):
        self.assertTrue(np.allclose(self.W.sum(axis=0),1,atol=1e-10))
        q=forecasts(self.x,self.t,self.xy,self.W)
        self.assertGreater(
          np.max(np.abs(q["spatial_drift_g0.15"]-q["reverse_drift_g0.15"])),1e-10)
    def test_no_2025_or_2026_hyperparameter_tuning(self):
        p=json.loads((HERE/"spatial_redistribution_protocol.json").read_text(encoding="utf-8"))
        self.assertEqual(p["tune_years"],[2023,2024])
        self.assertEqual(p["test_year"],2025)
        stress=pd.read_csv(HERE/"spatial_redistribution_2026_partial_stress.csv")
        self.assertEqual(set(stress.month),{2,3,4,5,6})
        self.assertTrue((stress.CVLI_city_future60>0).all())
    def test_2025_long365_better_each_issue_than_drift(self):
        d=pd.read_csv(HERE/"spatial_redistribution_2025_monthly_gains.csv")
        pair=d[d.method.isin(["long365","spatial_drift_g0.15"])]
        pivot=pair.pivot(index="month",columns="method",values="negloglik_per_cvli")
        self.assertEqual(len(pivot),7)
        self.assertTrue((pivot.long365<pivot["spatial_drift_g0.15"]).all())
if __name__=="__main__":
    unittest.main(verbosity=2)
