import json
import unittest

import numpy as np
import pandas as pd

from credito.datos import CUENTAS_PRIMARIAS, MORA, VENCIDAS_PRIMARIAS, entradas_modelo
from credito.modelo_portable import calibrar_probabilidad
from credito.modelos import Modelo, Preparador, metricas


class MetricasTests(unittest.TestCase):
    def test_ejemplo_conocido(self):
        m = metricas([0,0,1,1], [.1,.4,.35,.8])
        self.assertAlmostEqual(m['roc_auc'], .75)
        self.assertAlmostEqual(m['ap'], 5/6)
        self.assertAlmostEqual(m['brier'], (.01+.16+.65**2+.04)/4)

    def test_empates_no_dependen_del_orden(self):
        y = np.array([0,1,0,1,0,1])
        p = np.array([.2,.2,.4,.4,.7,.7])
        original = metricas(y,p)
        self.assertAlmostEqual(original['roc_auc'], .5)
        self.assertAlmostEqual(original['ap'], .5)
        self.assertEqual(original, metricas(y[::-1],p[::-1]))

    def test_auc_contra_comparaciones_independientes(self):
        rng = np.random.default_rng(42)
        y = np.array([0]*30+[1]*20)
        p = rng.integers(0,5,len(y))/5
        esperado = np.mean([(a>b)+.5*(a==b) for a in p[y==1] for b in p[y==0]])
        self.assertAlmostEqual(metricas(y,p)['roc_auc'], esperado)


class ModelosTests(unittest.TestCase):
    def test_proporcion_de_cuentas_preserva_ceros_y_faltantes(self):
        datos = pd.DataFrame({
            'LTV': [80, 80, 80], 'PERFORM_CNS_SCORE': [700, 0, 700],
            'EMPLOYMENT_TYPE': ['Salaried'] * 3, MORA: [1, 0, 0],
            CUENTAS_PRIMARIAS: [4, 0, np.nan], VENCIDAS_PRIMARIAS: [1, 0, 1],
        })
        columnas = [CUENTAS_PRIMARIAS, VENCIDAS_PRIMARIAS, 'PROPORCION_PRIMARIAS_VENCIDAS']
        preparado = entradas_modelo(datos, columnas)
        np.testing.assert_allclose(preparado['PROPORCION_PRIMARIAS_VENCIDAS'], [.25, 0, np.nan])

    def test_calibrador_reproduce_identidad_y_conserva_orden(self):
        probabilidades = np.array([.10, .20, .65])
        np.testing.assert_allclose(
            calibrar_probabilidad(probabilidades, {'pendiente': 1, 'intercepto': 0}), probabilidades
        )
        ajustadas = calibrar_probabilidad(probabilidades, {'pendiente': .8, 'intercepto': -.2})
        self.assertTrue((np.diff(ajustadas) > 0).all())

    def test_logistica_aprende_y_se_serializa(self):
        x = np.arange(-3,3,.05).reshape(-1,1)
        y = (x[:,0]>0).astype(int)
        modelo = Modelo('logistica').fit(x,y)
        probabilidades = modelo.predict_proba(x)
        self.assertGreater(metricas(y,probabilidades)['roc_auc'], .99)
        self.assertLess(probabilidades[0], .1)
        self.assertGreater(probabilidades[-1], .9)
        copia = Modelo.from_dict(json.loads(json.dumps(modelo.to_dict())))
        np.testing.assert_allclose(copia.predict_proba(x), probabilidades)

    def test_bayes_aprende(self):
        x = np.array([[-2.],[-1.8],[-1.5],[1.5],[1.8],[2.]])
        y = np.array([0,0,0,1,1,1])
        p = Modelo('bayes').fit(x,y).predict_proba(x)
        self.assertTrue((p[:3]<.5).all() and (p[3:]>.5).all())

    def test_preparacion_aprende_solo_del_entrenamiento(self):
        frame = pd.DataFrame({'LTV':[60.,80.,np.nan], 'PERFORM_CNS_SCORE':[0.,600.,700.], MORA:[0.,1.,2.], 'EMPLOYMENT_TYPE':['Salaried',None,'Self employed']})
        prep = Preparador().fit(frame)
        self.assertEqual(prep.medianas[0],70.)
        antes = prep.to_dict()
        externo = frame.copy()
        externo['LTV'] = [100.,99.,np.nan]
        self.assertTrue(np.isfinite(prep.transform(externo)).all())
        self.assertEqual(antes,prep.to_dict())
        copia = Preparador.from_dict(json.loads(json.dumps(antes)))
        np.testing.assert_allclose(prep.transform(frame), copia.transform(frame))


if __name__ == '__main__':
    unittest.main()
