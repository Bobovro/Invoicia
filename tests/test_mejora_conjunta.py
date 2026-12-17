import unittest

import numpy as np
import pandas as pd

from credito.mejora_conjunta import (
    contexto_excluido, medidas, mejor_corte, mezclas, por_cupo, priorizar, restricciones,
)


class MejoraConjunta(unittest.TestCase):
    def test_ponderaciones(self):
        opciones = list(mezclas())
        self.assertEqual(len(set(opciones)), 34)
        self.assertNotIn((4, 0, 0, 0), opciones)
        self.assertTrue(all(sum(w) == 4 and min(w) >= 0 for w in opciones))

    def test_corte_no_divide_empates(self):
        y = np.array([0, 1, 0, 1]*2)
        base = medidas(y[:4], np.array([.15, .15, .30, .30]), .19)
        p = np.array([.12, .61, .12, .61]*2)
        corte, margen = mejor_corte(y, p, np.arange(8)<4, [base, base])
        self.assertEqual(corte, .61)
        self.assertAlmostEqual(margen, .5)

    def test_filtro_detecta_perdidas_sin_redondeo(self):
        y = np.array([0, 1, 0, 1])
        base = medidas(y, np.array([.15, .15, .30, .30]), .19)
        self.assertFalse(restricciones(y, base, base))
        cambio = dict(base, precision=base['precision']-1e-9, fp=base['fp']+1, brier=base['brier']-.01)
        self.assertEqual(restricciones(y, base, cambio), ['precision', 'fp'])

    def test_exclusion_de_la_etiqueta_y_respaldo_sin_proveedor(self):
        d = pd.DataFrame({'SUPPLIER_ID':[1]*99+[2], 'BRANCH_ID':[4]*100}, index=np.arange(300,400))
        y = np.arange(100)%2
        original, mapa = contexto_excluido(d, y)
        y[4] = 1-y[4]
        otro, _ = contexto_excluido(d, y)
        pd.testing.assert_series_equal(original.iloc[4], otro.iloc[4])
        self.assertNotIn('2', mapa['proveedor'])
        self.assertEqual(original.iloc[-1].SOPORTE_PROVEEDOR, 0)
        self.assertTrue(np.isfinite(original.values).all())

    def test_mismo_cupo_mejor_seleccion(self):
        y = np.array([0, 1, 0, 1])
        p = np.array([.6, .6, .6, .4])
        self.assertEqual(priorizar(p, 2).tolist(), [True, True, False, False])
        base = por_cupo(y, p, 2)
        nuevo = por_cupo(y, np.array([.2, .9, .1, .8]), 2)
        for campo in ['recall', 'accuracy', 'f1', 'precision']:
            self.assertGreater(nuevo[campo], base[campo])
        self.assertEqual(nuevo['vp']-base['vp'], base['fp']-nuevo['fp'])
        with self.assertRaises(ValueError):
            priorizar(p, 5)
