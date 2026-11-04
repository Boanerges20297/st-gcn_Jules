"""Integrity checks for spatial gate, neighbor models and independent windows."""
from pathlib import Path
import json
import unittest
import numpy as np
import pandas as pd
import adaptive_spatial_gate as gate
import neighbor_share_learning as neigh
from spatial_redistribution_forecast import load_data,simple_geo_matrix,forecasts
ROOT=Path(__file__).resolve().parent
class GateAndNeighborsIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x,cls.dates,cls.xy=load_data()
        cls.idx={str(t.date()):i for i,t in enumerate(cls.dates)}
        cls.W=simple_geo_matrix(cls.xy)
        cls.gates=json.loads((ROOT/"adaptive_spatial_gate/gate_protocol_and_fits.json").read_text(encoding="utf-8"))
        cls.neighbors=json.loads((ROOT/"spatial_neighbor_learning/neighbor_protocol_and_fits.json").read_text(encoding="utf-8"))
    def test_no_future_leakage_all_spatial_inputs(self):
        t=self.idx["2025-06-01"]
        old=forecasts(self.x,t,self.xy,self.W)
        h=gate.historical_instability(self.x,t)
        shuffled=np.random.default_rng(neigh.SEED).permutation(121)
        base,f=neigh.features(self.x,t,self.W,shuffled)
        contaminated=self.x.copy()
        contaminated[:,t:]=0
        contaminated[0,t:]=100
        new=forecasts(contaminated,t,self.xy,self.W)
        h2=gate.historical_instability(contaminated,t)
        base2,f2=neigh.features(contaminated,t,self.W,shuffled)
        for name in old:
            np.testing.assert_array_equal(old[name],new[name])
        np.testing.assert_array_equal(f,f2)
        np.testing.assert_array_equal(base,base2)
        self.assertEqual(h,h2)
    def test_gate_training_excludes_2025_and_2026(self):
        self.assertEqual(len(self.gates["models_2023_2024"]),6)
        for m in self.gates["models_2023_2024"]:
            self.assertEqual(m["n_training_issuances"],14)
            self.assertGreaterEqual(m["slope"],0)
            self.assertTrue(m["fit_success"])
        for m in self.gates["models_2023_only"]:
            self.assertEqual(m["n_training_issuances"],7)
    def test_gate_weights_and_mass(self):
        t=self.idx["2025-06-01"]
        old=forecasts(self.x,t,self.xy,self.W)
        f=gate.historical_instability(self.x,t)
        item={"long":old["long365"],
              "hist_instability_tv":f,
              "choices":{"drift":old["spatial_drift_g0.15"],
                         "diffusion":old["spatial_diffuse_g0.15"],
                         "reverse_direction_control":old["reverse_drift_g0.15"]}}
        for m in self.gates["models_2023_2024"]:
            q,w=gate.predict(item,m)
            self.assertGreater(w,0)
            self.assertLess(w,1)
            self.assertTrue(np.all(q>0))
            self.assertAlmostEqual(float(q.sum()),1.,places=10)
    def test_neighbor_geometry_preserves_mass_and_is_not_identity(self):
        W=neigh.neighborhood_kernel(self.W)
        self.assertTrue(np.allclose(W.sum(axis=1),1))
        self.assertTrue(np.all(np.diag(W)==0))
        t=self.idx["2025-06-01"]
        shuffle=np.random.default_rng(neigh.SEED).permutation(121)
        b,f=neigh.features(self.x,t,self.W,shuffle)
        self.assertEqual(f.shape,(121,3))
        self.assertGreater(float(np.linalg.norm(f[:,1]-f[:,2])),1)
        self.assertAlmostEqual(float(b.sum()),1.,places=10)
    def test_neighbor_training_excludes_2025_and_2026(self):
        for m in self.neighbors["models_fit2023_2024"].values():
            self.assertEqual(m["n_train_issues"],14)
            self.assertTrue(m["fit_success"])
        for m in self.neighbors["models_fit2023"].values():
            self.assertEqual(m["n_train_issues"],7)
    def test_disjoint_future_targets_really_do_not_overlap(self):
        data=pd.read_csv(ROOT/"spatial_disjoint_sensitivity/disjoint_2025_2026_monthly.csv")
        data=data[data.model=="historic365"]
        self.assertEqual(data.groupby("year").size().to_dict(),{2025:4,2026:3})
        for year,records in data.groupby("year"):
            prev=None
            for r in records.sort_values("target_start").itertuples(index=False):
                start=pd.Timestamp(r.target_start);end=pd.Timestamp(r.target_end)
                self.assertEqual((end-start).days+1,60)
                if prev is not None:self.assertGreater(start,prev)
                prev=end
                if year==2026:self.assertLessEqual(end,pd.Timestamp("2026-08-31"))
    def test_2026_directional_better_in_3_of_3_disjoint_windows(self):
        a=pd.read_csv(ROOT/"spatial_disjoint_sensitivity/disjoint_2025_2026_monthly.csv")
        d=a[a.model=="directional"]
        self.assertTrue((d[d.year==2026].gain_vs_history>0).all())
        self.assertTrue((d[d.year==2025].gain_vs_history<0).all())
    def test_negative_neighbor_control_present_in_holdout(self):
        a=pd.read_csv(ROOT/"spatial_neighbor_learning/neighbor_monthly_scores.csv")
        self.assertIn("local_plus_shuffled_neighbors",set(a.model))
        self.assertIn("local_plus_neighbors",set(a.model))
        self.assertEqual(a[a.year==2026].month.nunique(),5)
    def test_randomized_direction_controls_include_disjoint_periods(self):
        q=ROOT/"spatial_direction_falsification"
        r=ROOT/"spatial_direction_falsification_disjoint"
        a=pd.read_csv(q/"per_issue_random_angle_control.csv")
        b=pd.read_csv(r/"per_issue_random_angle_control.csv")
        self.assertEqual(a.groupby("year").size().to_dict(),{2025:7,2026:5})
        self.assertEqual(b.groupby("year").size().to_dict(),{2025:4,2026:3})
        for f in (a,b):
            self.assertTrue(np.isfinite(f.direction_loss).all())
            self.assertTrue(np.isfinite(f.null_random_direction_mean_nll).all())
            self.assertTrue(f.rank_true_direction_among_random_percent.between(0,100).all())
            self.assertTrue(np.allclose(f.directional_gain_over_random_mean,
                             f.null_random_direction_mean_nll-f.direction_loss))
    def test_random_direction_script_has_identical_model_strength(self):
        from random_direction_falsification import forecasts_for_angles
        t=self.idx["2026-05-01"]
        momentum,orientation=forecasts_for_angles(self.x,t,self.xy)
        raw=forecasts(self.x,t,self.xy,self.W)["spatial_drift_g0.15"]
        from spatial_redistribution_forecast import normalize
        adjusted=normalize(.85*momentum+
                 .15*(simple_geo_matrix(self.xy,orientation)@momentum))
        np.testing.assert_allclose(adjusted,raw,atol=1e-12)
if __name__=="__main__":
    unittest.main(verbosity=2)
