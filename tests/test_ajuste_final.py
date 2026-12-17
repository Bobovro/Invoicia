"""Controles del escenario de octubre y del historial por proveedor."""
import unittest
import numpy as np
import pandas as pd
from credito.ajuste_final import ajustar_proveedores, candidatos_corte, MINIMO
from credito.comparacion import evaluar
from credito.datos import ROOT
from credito.modelo_portable import predecir_portable
from credito.servicios import ENTRADA_EJEMPLO
import json


class AjusteFinalTests(unittest.TestCase):
    def test_proveedor_con_poco_historial_y_sin_autofiltracion(self):
        ids = pd.Series([1]*100 + [2]*(MINIMO-1) + [3]*MINIMO)
        y = np.arange(len(ids)) % 3 == 0
        tasa, mapa = ajustar_proveedores(ids,y,35)
        self.assertEqual(set(mapa['tasas']), {'1','3'})
        y[0] = not y[0]
        nueva,_ = ajustar_proveedores(ids,y,35)
        self.assertEqual(tasa[0],nueva[0])

    def test_empates_en_umbral(self):
        p = np.array([.21,.18,.21,.31,.08,.18])
        y = np.array([1,0,0,1,0,1])
        t = candidatos_corte(y,p)
        self.assertEqual(len(t),4)
        for _,fila in t.iterrows():
            r = evaluar(y,p,fila.umbral)
            for campo in t.columns:
                self.assertAlmostEqual(fila[campo],r[campo])

    def test_pages_sin_historial_y_metricas(self):
        s = (ROOT/'pages/datos.js').read_text(encoding='utf8')
        demo = json.loads(s.split('window.INVOICIA = ',1)[1].strip().rstrip(';'))
        modelo = demo['modelo']
        self.assertIn('SUPPLIER_ID',demo['campos_formulario'])
        self.assertIn(str(ENTRADA_EJEMPLO['SUPPLIER_ID']),modelo['proveedores']['tasas'])
        filas = pd.DataFrame([ENTRADA_EJEMPLO | {'SUPPLIER_ID':v} for v in (0,999999)])
        sin = predecir_portable(modelo,filas)
        np.testing.assert_allclose(sin,predecir_portable(modelo,filas.drop(columns='SUPPLIER_ID')))
        self.assertEqual(sin[0],sin[1])
        m = demo['informe']['metricas_validacion']
        self.assertAlmostEqual(m['f1'],2*m['precision']*m['recall']/(m['precision']+m['recall']))
        self.assertGreater(demo['informe']['alternativas_octubre']['0.75']['recall'],m['recall'])
