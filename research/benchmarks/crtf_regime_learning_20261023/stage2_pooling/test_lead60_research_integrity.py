"""Integrity checks on frozen out-of-time lead60 experiment outputs."""
import json
import unittest
from pathlib import Path
import pandas as pd
import numpy as np
BASE=Path(__file__).resolve().parent
class Lead60ResearchIntegrity(unittest.TestCase):
    def test_replay_21_issues_and_16_positives(self):
        x=pd.read_csv(BASE/"lead60_replay/operational_lead60_method_by_cutoff.csv")
        self.assertEqual(len(x),21*2*7)
        self.assertEqual(x[["year","month"]].drop_duplicates().shape[0],21)
        self.assertEqual(x.method.nunique(),7)
        self.assertEqual(x.direction.nunique(),2)
        for d,want in (("alta",9),("queda",7)):
            sub=x[(x.direction==d)&(x.method=="recency120")]
            self.assertEqual(sub.positive_city.sum(),want)
            self.assertEqual(sub.positive_in_pool.sum(),want)
    def test_2025_chronology(self):
        info=json.loads((BASE/"continuous_lead60_metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(info["train_years"],[2023,2024])
        self.assertEqual(info["holdout_year"],2025)
        self.assertEqual(info["n_rows"],1260)
        self.assertEqual(info["holdout_rows"],420)
        self.assertEqual(info["holdout_hard_episodes"],7)
        self.assertTrue(info["STGAT_weights_frozen"])
        self.assertTrue(info["no_git_commit_or_push"])
    def test_ablation_does_not_overclaim(self):
        frame=pd.read_csv(BASE/"continuous_lead60_2025_ablation.csv").set_index("model")
        self.assertEqual(len(frame),5)
        historical=frame.loc["historical_only"]
        all_inputs=frame.loc["all_inputs"]
        self.assertTrue(np.isfinite(frame.mae).all())
        self.assertLess(all_inputs.mae,historical.mae)
        self.assertGreaterEqual(historical.directional_top10_hits_2025,
                                all_inputs.directional_top10_hits_2025)
    def test_2025_error_by_month(self):
        frame=pd.read_csv(BASE/"continuous_lead60_2025_error_by_month.csv")
        self.assertEqual(list(frame.month),[4,5,6,7,8,9,10])
        self.assertTrue(np.allclose(frame.historical_only_mae-frame.all_features_mae,
            frame.mae_improvement_from_neural_and_poisson))
if __name__=="__main__":unittest.main(verbosity=2)
