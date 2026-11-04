"""Invariant tests for the descriptive regime detector (no forecasting)."""
from __future__ import annotations
import sys
import unittest
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from regime_detector import detect_regime,detect_at
from synthetic_curves import synthesize
class DetectorInvariants(unittest.TestCase):
    def test_persistent_up(self):
        city=np.repeat(100,180)
        local=np.concatenate([np.repeat(4,90),np.repeat(6,90)])
        r=detect_regime(local,city)
        self.assertEqual("novo_regime_alto",r.regime)
        self.assertEqual("alta",r.direction)
        self.assertGreater(r.share_change_pct,20)
        self.assertTrue(r.persistent)
        self.assertLess(r.corrected_p,.05)
    def test_persistent_down(self):
        city=np.repeat(100,180)
        local=np.concatenate([np.repeat(5,90),np.repeat(2,90)])
        r=detect_regime(local,city)
        self.assertEqual("novo_regime_baixo",r.regime)
        self.assertEqual("queda",r.direction)
        self.assertLess(r.share_change_pct,-20)
        self.assertTrue(r.persistent)
    def test_one_day_spike_is_not_new_regime(self):
        city=np.repeat(100,180)
        local=np.repeat(4,180)
        local[110]=65
        r=detect_regime(local,city)
        self.assertNotIn(r.regime,("novo_regime_alto","novo_regime_baixo"))
        self.assertIn(r.regime,("pico_ou_reversao","sem_ruptura_demonstrada"))
        self.assertFalse(r.persistent)
    def test_citywide_growth_is_not_local_growth(self):
        city=np.concatenate([np.repeat(100,90),np.repeat(200,90)])
        local=np.concatenate([np.repeat(4,90),np.repeat(8,90)])
        r=detect_regime(local,city)
        self.assertEqual("sem_ruptura_demonstrada",r.regime)
        self.assertGreater(r.absolute_change_pct,50)
        self.assertLess(abs(r.share_change_pct),5)
        self.assertGreater(r.citywide_change_pct,50)
    def test_sparse_100pct_not_automatically_confident(self):
        x,e,_=synthesize("territorio_raro_dobra",seed=16)
        r=detect_regime(x,e)
        self.assertNotIn(r.regime,("novo_regime_alto","novo_regime_baixo"))
        self.assertGreater(r.share_change_pct,20)
        self.assertGreaterEqual(r.corrected_p,.05)
    def test_prefix_invariance_to_future(self):
        x,e,_=synthesize("alta_50pct",seed=35)
        without_future=detect_at(x,e,180)
        future_x=np.concatenate([x,np.repeat(20,50)])
        future_e=np.concatenate([e,np.repeat(100,50)])
        with_future=detect_at(future_x,future_e,180)
        self.assertEqual(without_future,with_future)
        self.assertNotEqual(with_future,detect_regime(future_x,future_e))
    def test_zero_city_exposure_is_inconclusive(self):
        x=np.zeros(180,dtype=int)
        r=detect_regime(x,x)
        self.assertEqual("dados_insuficientes",r.regime)
        self.assertIsNone(r.candidate_cut_day)
    def test_counts_are_consistent(self):
        with self.assertRaises(ValueError):
            detect_regime([2]*180,[1]*180)
        with self.assertRaises(ValueError):
            detect_regime([1]*180,[-1]*180)
        with self.assertRaises(ValueError):
            detect_regime([1]*40,[2]*40)
        with self.assertRaises(ValueError):
            detect_at([1]*180,[2]*180,181)
    def test_shape_features_are_past_only(self):
        x,e,_=synthesize("transicao_gradual_alta",seed=17)
        r=detect_regime(x,e)
        self.assertEqual(len(r.monthly_shape_ratios),5)
        self.assertTrue(np.isfinite(r.monthly_shape_slope_pct))
        self.assertEqual("subida_persistente",r.shape_type)
    def test_reversal_to_original_level_not_new_low(self):
        city=np.repeat(100,180)
        local=np.concatenate([np.repeat(4,60),np.repeat(8,60),np.repeat(4,60)])
        r=detect_regime(local,city)
        self.assertEqual("retorno_ao_patamar_anterior",r.regime)
        self.assertEqual("recuperacao_ou_retorno",r.shape_type)
    def test_weak_relative_growth_does_not_imply_certainty(self):
        city=np.repeat(3,180)
        local=np.zeros(180,dtype=int)
        local[:90:30]=1
        local[90::20]=1
        r=detect_regime(local,city)
        self.assertNotIn(r.regime,("novo_regime_alto","novo_regime_baixo"))
    def test_bh_correction_territory_multiplicity(self):
        from run_experiment import bh_adjust
        q=bh_adjust([.001,.02,.5,1])
        np.testing.assert_allclose(q,[.004,.04,2/3,1],atol=1e-12)
    def test_negative_20pct_is_exactly_threshold(self):
        from regime_detector import _direction
        self.assertEqual("alta",_direction(1.20))
        self.assertEqual("queda",_direction(.80))
        self.assertEqual("sem_mudanca_relevante",_direction(1.19))
        self.assertEqual("sem_mudanca_relevante",_direction(.81))
if __name__=="__main__":
    unittest.main(verbosity=2)
