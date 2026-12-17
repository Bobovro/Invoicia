"""Pruebas del formulario y del modelo publicado. Sin datos reales de solicitantes."""
import json
import shutil
import subprocess
import unittest

import numpy as np
import pandas as pd

from credito.datos import (ACTIVAS, COSTO, CUENTAS_PRIMARIAS, EMPLEOS, FABRICANTE,
                           MONTO, MORA, ROOT, VENCIDAS_PRIMARIAS, entradas_modelo)
from credito.modelo_portable import predecir_portable
from credito.servicios import ENTRADA_EJEMPLO, ServicioModeloPortable, SolicitudCredito


class IntegralTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        texto = (ROOT / 'pages/datos.js').read_text(encoding='utf8')
        cls.demo = json.loads(texto.split('window.INVOICIA = ', 1)[1].strip().rstrip(';'))

    def test_variables_vehiculo(self):
        df = pd.DataFrame([ENTRADA_EJEMPLO])
        x = entradas_modelo(df, self.demo['modelo']['columnas'])
        self.assertAlmostEqual(x.DIFERENCIA_LTV.iloc[0], 82 - 100 * 55000 / 70000)
        self.assertAlmostEqual(x.DIFERENCIA_MONTO.iloc[0], 2400)
        self.assertEqual(x.FAB_86.iloc[0], 1)
        self.assertEqual(x.filter(regex='^FAB_').sum(axis=1).iloc[0], 1)

    def test_sucursal_desconocida_y_ausencia_de_autofiltracion(self):
        from credito.variables_avanzadas import aplicar_sucursal, preparar_sucursal
        ids = pd.Series([1, 2, 3, 1, 2] * 5)
        etiquetas = np.arange(len(ids)) % 2
        tasas, mapa = preparar_sucursal(ids, etiquetas)
        etiquetas[0] = 1 - etiquetas[0]
        otras, _ = preparar_sucursal(ids, etiquetas)
        self.assertEqual(tasas[0], otras[0])
        self.assertAlmostEqual(aplicar_sucursal(pd.Series([999]), mapa)[0], mapa['media'])

    def test_limites_del_formulario(self):
        for kw in [{'secundarias': 0, 'vencidas_sec': 1}, {'costo': 0}, {'cuentas_primarias': 2, 'activas': 3}, {'nuevas': 2.5}]:
            with self.assertRaises(ValueError):
                SolicitudCredito(82, 650, 'Salaried', 1, True, **kw)

    def test_ficha_y_clasificacion(self):
        servicio = ServicioModeloPortable(self.demo['modelo'], self.demo['informe'])
        self.assertIn(FABRICANTE, servicio.campos_ampliados)
        with self.assertRaises(ValueError):
            servicio.evaluar(SolicitudCredito(82, 650, 'Salaried', 1, True))
        casos = [SolicitudCredito(82,650,'Salaried',1,True,1,24,55000,3,1,70000,86,2,1,2600,85000,34000,16,0,0,67),
                 SolicitudCredito(55,820,'Salaried',0,True,0,90,42000,6,0,80000,45,2,0,2200,95000,23000,48,0,0,0)]
        resultados = [servicio.evaluar(c) for c in casos]
        self.assertEqual([r.bajo_umbral for r in resultados], [False, True])
        for r in resultados:
            self.assertTrue(r.tramo['desde'] <= r.probabilidad <= r.tramo['hasta'])
            self.assertEqual(r.bajo_umbral, r.probabilidad < r.umbral)
        self.assertEqual(sum(t['n'] for t in self.demo['informe']['calibracion_octubre']), 98364)

    @unittest.skipUnless(shutil.which('node'), 'Requiere Node.js')
    def test_paridad_pages(self):
        rng = np.random.default_rng(42)
        filas = []
        for i in range(120):
            total = int(rng.integers(0, 10))
            filas.append(ENTRADA_EJEMPLO | {
                'SUPPLIER_ID': [0,18166,18532,999999][i%4],
                'BRANCH_ID': [0,67,2,9,15][i%5], 'PRI_CURRENT_BALANCE': int(rng.integers(-400, 150000)),
                'SEC_NO_OF_ACCTS': i%5, 'SEC_OVERDUE_ACCTS': min(i%5,1), 'AVERAGE_ACCT_AGE_MONTHS': i%20,
                'LTV': float(rng.uniform(30,95)), MONTO: int(rng.integers(15000,90000)),
                COSTO: int(rng.integers(95000,140000)), FABRICANTE: [45,86,120,999][i%4],
                'PERFORM_CNS_SCORE': [0,11,650,820,411][i%5], MORA: i%4,
                'EMPLOYMENT_TYPE': list(EMPLEOS)[i%3], CUENTAS_PRIMARIAS: total,
                VENCIDAS_PRIMARIAS: min(total, i%3), ACTIVAS: min(total, i%5),
            })
        js = (ROOT / 'pages/modelo.js').read_text(encoding='utf8') + """
const fs = require('node:fs');
global.window = {};
require('./pages/datos.js');
const casos = JSON.parse(fs.readFileSync(0, 'utf8'));
console.log(JSON.stringify(casos.map(f => predecirModelo(window.INVOICIA.modelo, {
  ltv:f.LTV, empleo:f.EMPLOYMENT_TYPE, puntaje:f.PERFORM_CNS_SCORE,
  mora:f.DELINQUENT_ACCTS_IN_LAST_SIX_MONTHS, ampliada:f
}))));
"""
        resultado = subprocess.run(['node','-e',js], input=json.dumps(filas), cwd=ROOT,
                                   check=True, capture_output=True, encoding='utf8')
        p = predecir_portable(self.demo['modelo'], pd.DataFrame(filas))
        np.testing.assert_allclose(p, json.loads(resultado.stdout), atol=1e-12, rtol=0)
