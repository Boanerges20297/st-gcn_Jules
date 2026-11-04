"""Regression checks for historical year-over-year standardized targets."""
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
class RollingYOYInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.city=pd.read_csv(HERE/"city_yoy_monthly_deviations.csv")
        cls.years=pd.read_csv(HERE/"city_yoy_jan_aug_all_years.csv")
        cls.target_city=pd.read_csv(HERE/"city_yoy_learning_targets_2024_2026.csv")
        cls.years_local=pd.read_csv(HERE/"territorial_jan_aug_yoy_reference.csv")
        cls.target_local=pd.read_csv(HERE/"neighborhood_yoy_learning_targets_2024_2026.csv")
    def test_same_month_yoy(self):
        x=self.city
        self.assertEqual(len(x),44)
        self.assertEqual(set(x[x.year==2026].month),set(range(1,9)))
        self.assertTrue(np.allclose(x.yoy_signed_pct,
            100*(x.current_count/x.prior_count-1)))
    def test_no_2026_future_in_2026_reference(self):
        ref=self.city[(self.city.year<=2025)&(self.city.month<=8)].yoy_absolute_pct.mean()
        x=self.target_city[self.target_city.year==2026]
        self.assertEqual(len(x),8)
        self.assertTrue(np.allclose(x.past_mean_abs_yoy_reference_pct,ref))
        self.assertTrue(np.allclose(x.normalized_signed_deviation,x.raw_year_change_pct/ref))
    def test_local_reference_is_previous_years_only(self):
        s=self.target_local
        self.assertEqual(len(s),363)
        for year in (2024,2025,2026):
            history=self.years_local[self.years_local.year_pair.str[-4:].astype(int)<year]
            reference=history.mean_abs_log_share_change.mean()
            subset=s[s.label_year==year]
            self.assertEqual(len(subset),121)
            self.assertTrue(np.allclose(subset.past_reference_mean_abs_log_share,reference))
            self.assertTrue((subset.label_available_after==f"{year}-08-31").all())
        self.assertTrue(np.isfinite(s.normalized_signed_change).all())
    def test_2025_reference_not_contaminated_by_2025(self):
        past=self.city[(self.city.year<=2024)&(self.city.month<=8)]
        a=self.target_city[self.target_city.year==2025]
        self.assertAlmostEqual(a.past_mean_abs_yoy_reference_pct.iloc[0],
                               past.yoy_absolute_pct.mean(),places=9)
if __name__=="__main__":
    unittest.main(verbosity=2)
