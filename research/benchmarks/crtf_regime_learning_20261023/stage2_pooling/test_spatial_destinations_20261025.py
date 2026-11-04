"""Integrity checks for CVLI destination-share research only."""
from __future__ import annotations
import json
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from run_pooling import load_data,spatial_partitions
from spatial_redistribution_forecast import simple_geo_matrix
from spatial_destination_capture_20261025 import (
    HERE,OUT,DATES,PARTITIONS,aggregation,chosen_indices,candidate_gain_predictions)
class SpatialDestinationsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x,cls.dates,cls.xy=load_data()
        cls.index={str(d.date()):i for i,d in enumerate(cls.dates)}
        cls.labels,_=spatial_partitions(cls.xy)
        cls.W=simple_geo_matrix(cls.xy)
    def test_2025_2026_target_windows_disjoint(self):
        for y,issues in DATES.items():
            windows=[]
            for dt in issues:
                t=self.index[dt]
                first,last=self.dates[t+30],self.dates[t+89]
                self.assertLessEqual(last,pd.Timestamp("2026-08-31"))
                self.assertTrue(all(first>b or last<a for a,b in windows))
                windows.append((first,last))
            self.assertEqual(len(windows),4 if y==2025 else 3)
    def test_all_models_only_use_past(self):
        t=self.index["2026-04-02"]
        original=candidate_gain_predictions(self.x,t,self.xy,self.W)
        modified=self.x.copy()
        modified[:,t:]=0
        modified[0,t:]=100
        changed=candidate_gain_predictions(modified,t,self.xy,self.W)
        for name in original:
            self.assertEqual(len(original[name]),121)
            self.assertAlmostEqual(float(original[name].sum()),1,places=10)
            self.assertTrue((original[name]>0).all())
            np.testing.assert_allclose(original[name],changed[name],rtol=0,atol=0)
    def test_outputs_are_complete_and_not_biased_by_future_oracle(self):
        x=pd.read_csv(OUT/"destination_capture_by_issue.csv")
        self.assertEqual(len(x),7*len(PARTITIONS)*6)
        self.assertTrue(x.capture_positive_share_gain.between(0,1).all())
        self.assertTrue(x.selected_groups_with_true_gain_fraction.between(0,1).all())
        self.assertTrue((x.capture_positive_share_gain<=x.oracle_topk_capture+1e-9).all())
        for k,topk in PARTITIONS:
            v=x[x.k_groups==k]
            self.assertEqual(set(v.selected_topk),{topk})
            self.assertTrue(np.allclose(v.expected_random_capture,topk/k,atol=.02))
    def test_documented_sparse_persistence_cases(self):
        x=pd.read_csv(OUT/"destination_persistence_year_summary.csv")
        base=x[(x.n_groups==35)&(x.method=="directional_gain")]
        self.assertEqual(int(base[base.year==2025].up_strict61.iloc[0]),4)
        self.assertEqual(int(base[base.year==2026].up_strict61.iloc[0]),1)
        self.assertEqual(int(base[base.year==2025].up_strict61_topk_hits.iloc[0]),1)
        self.assertEqual(int(base[base.year==2026].up_strict61_topk_hits.iloc[0]),1)
        self.assertTrue((x.up_two30>=x.up_strict61).all())
    def test_reverse_control_blocks_directional_claim(self):
        x=pd.read_csv(OUT/"destination_capture_year_summary.csv")
        q=x[(x.year==2026)&(x.k_groups==35)].set_index("method")
        forward=q.loc["directional_gain","captured_share_gain"]
        reverse=q.loc["reversed_direction_gain","captured_share_gain"]
        self.assertLess(abs(forward-reverse),.02)
if __name__=="__main__":
    unittest.main(verbosity=2)
