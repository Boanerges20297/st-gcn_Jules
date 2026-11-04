"""Integrity tests: matched-year spatial redistribution and onset audit."""
import unittest
import numpy as np
import pandas as pd
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from run_pooling import load_data,spatial_partitions
class SpatialOnsetIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw,cls.dates,cls.xy=load_data()
        cls.matched=pd.read_csv(HERE/"matched_jan_aug_spatial_shift_permutation.csv")
        cls.ytd=pd.read_csv(HERE/"spatial_year_to_date_point_in_time_evidence.csv")
        cls.online=pd.read_csv(HERE/"spatial_online_gate_all_issues.csv")
        cls.policies=pd.read_csv(HERE/"spatial_gate_locked_2025_2026_results.csv")
    def test_full_year_counts_match_tensor(self):
        ts=self.dates
        mask25=(ts.year==2025)&(ts.month<=8)
        mask26=(ts.year==2026)&(ts.month<=8)
        self.assertEqual(int(self.raw[:,mask25].sum()),522)
        self.assertEqual(int(self.raw[:,mask26].sum()),199)
        summary=self.matched.query("reference_year == 2025 and units == 12")
        self.assertEqual(len(summary),1)
        self.assertEqual(int(summary.iloc[0].comparison_city_cvli_jan_aug),199)
    def test_spatial_shift_surpasses_conditional_null(self):
        for scale in (12,20,35,60,121):
            result=self.matched.query("reference_year==2025 and units==@scale").iloc[0]
            self.assertGreater(result.observed_spatial_tv,result.null_tv_p95)
            self.assertLess(result.p_conditional_permutation,.01)
            self.assertLess(result.q_bh_all_20,.05)
    def test_ytd_features_stop_before_issue(self):
        for year,month in ((2026,4),(2026,5),(2026,9),(2025,5)):
            o=self.ytd.query("year==@year and issue_month==@month and scale==12").iloc[0]
            this=(self.dates.year==year)&(self.dates.month<month)
            prev=(self.dates.year==year-1)&(self.dates.month<month)
            ids=spatial_partitions(self.xy)[0][12]
            older=np.bincount(ids,weights=self.raw[:,prev].sum(axis=1),minlength=12)
            newer=np.bincount(ids,weights=self.raw[:,this].sum(axis=1),minlength=12)
            tv=.5*np.abs(older/older.sum()-newer/newer.sum()).sum()
            self.assertAlmostEqual(o.observed_tv,tv,places=12)
            self.assertEqual(int(newer.sum()),int(o.this_year_cvli))
            self.assertEqual(int(older.sum()),int(o.prior_year_cvli))
    def test_expected_2026_first_onset(self):
        geo12=self.ytd.query("year==2026 and scale==12").set_index("issue_month")
        self.assertGreater(geo12.loc[3,"empirical_p"],.05)
        self.assertLess(geo12.loc[4,"empirical_p"],.05)
        self.assertLess(geo12.loc[5,"empirical_p"],.05)
        self.assertLess(geo12.loc[9,"empirical_p"],.001)
    def test_online_gate_uses_only_matured_cases(self):
        self.assertTrue((self.online.matured_issue_count>=0).all())
        row=self.online.query("year==2026 and month==2").iloc[0]
        self.assertEqual(row.matured_issue_count,21)
        self.assertEqual(round(row.weight_long365,3),.75)
        self.assertEqual(round(row.weight_drift,3),.125)
        self.assertEqual(round(row.weight_diffuse,3),.125)
    def test_previous_tuning_not_using_2026(self):
        self.assertEqual(len(self.policies.query("year==2025 and method=='long365'")),7)
        self.assertEqual(len(self.policies.query("year==2026 and method=='long365'")),5)
        self.assertTrue(self.policies.weight.ge(0).all())
        self.assertTrue(self.policies.weight.le(1).all())
if __name__=="__main__":
    unittest.main(verbosity=2)
