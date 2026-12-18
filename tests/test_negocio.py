"""Comprueba escenarios, equivalencia de la web y el formulario Dash con el servicio activo."""
import json
import unittest
import numpy as np
from credito.datos import ROOT, TARGET, cargar_datos
from credito.analitica import SEGMENTOS, PERIODOS, datos_historico
from credito.servicios import ServicioModeloComparado
from credito.negocio import escenarios_locales, presentar, elegir_escenario
from credito.tablero import crear_app


class PruebasNegocio(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.servicio = ServicioModeloComparado(ROOT/'artifacts', ROOT/'train.csv')
        cls.train, _ = cargar_datos()
        cls.app = crear_app(servicio=cls.servicio)
        cls.client = cls.app.server.test_client()
        cls.web = json.loads((ROOT/'pages/datos.js').read_text(encoding='utf8').split('window.INVOICIA = ', 1)[1].strip().rstrip(';'))

    def test_montos_en_cada_filtro(self):
        for periodo in PERIODOS:
            d = self.train if periodo == 'todos' else self.train[self.train.MES.eq(periodo)]
            for segmento in SEGMENTOS:
                with self.subTest(periodo=periodo, segmento=segmento):
                    ind, t = datos_historico(self.train, periodo, segmento)
                    self.assertEqual(t.monto.sum(), d.DISBURSED_AMOUNT.sum())
                    self.assertAlmostEqual(t.participacion_monto.sum(), 1)
                    self.assertAlmostEqual(ind['ticket'], d.DISBURSED_AMOUNT.mean())
                    np.testing.assert_allclose(t.ticket*t.n, t.monto)
                    self.assertEqual(ind, self.web['periodos'][periodo][segmento]['indicadores'])

    def test_escenarios_de_octubre(self):
        datos = escenarios_locales(self.train, self.servicio, ROOT)
        self.assertEqual(json.loads(json.dumps(presentar(datos))), self.web['riesgos'])
        octubre = self.train[self.train.MES.eq('2018-10')]
        self.assertEqual(datos['total'], octubre.DISBURSED_AMOUNT.sum())
        self.assertEqual(len(datos['reglas']), 9)
        for r in datos['reglas']:
            self.assertEqual(r['creditos']+r['detectados']+r['falsas'], len(octubre))
            self.assertEqual(r['detectados']+r['pendientes'], octubre[TARGET].sum())
            self.assertAlmostEqual(r['fraccion_monto'], r['monto']/datos['total'])
        activa = datos['reglas'][datos['activa']]
        self.assertEqual((activa['creditos'], activa['monto']), (52306, 2754172695))
        self.assertEqual(datos['reglas'][-1]['creditos'], 78692)
        self.assertIsNone(datos['reglas'][0]['precision'])

    def invocar(self, inicio, cambio, valores):
        key = next(k for k in self.app.callback_map if k.startswith(inicio))
        callback = self.app.callback_map[key]
        def salida(o):
            return dict(id=o.component_id, property=o.component_property)
        out = callback['output']
        cuerpo = dict(output=key, changedPropIds=[cambio],
                      outputs=[salida(o) for o in out] if isinstance(out, list) else salida(out))
        for k in ['inputs','state']:
            cuerpo[k] = [dict(item, value=valores[item['id']]) for item in callback[k]]
        respuesta = self.client.post('/_dash-update-component', json=cuerpo)
        self.assertEqual(respuesta.status_code, 200)
        return respuesta.get_json()['response']

    def test_regla_interactiva(self):
        for i in range(len(self.web['riesgos']['reglas'])):
            r = self.invocar('..resumen-regla.', 'regla.value', {'regla':i})
            self.assertEqual(r[f'fila-regla-{i}']['className'], 'seleccionada')
            self.assertIn(self.web['riesgos']['reglas'][i]['barras'][1][1], json.dumps(r))

    def test_ejemplo_real_y_cambio_de_mora(self):
        valores = dict(ejemplo=1, evaluar=1, puntaje=None)
        ejemplo = self.invocar('..ltv.', 'ejemplo.n_clicks', valores)
        valores.update({k:v['value'] for k,v in ejemplo.items()})
        valores['puntaje'] = self.invocar('..puntaje.', 'ejemplo.n_clicks', valores)['puntaje']['value']
        def evaluar(**cambios):
            r = self.invocar('resultado.children', 'evaluar.n_clicks', valores | cambios)
            return json.dumps(r, ensure_ascii=False)
        ejemplo = evaluar()
        self.assertIn('Revisión prioritaria', ejemplo)
        self.assertIn('32,78 %', ejemplo)
        self.assertNotIn('Rechazado', ejemplo)
        self.assertIn('26,61 %', evaluar(mora=0))
        self.assertIn('Completa', evaluar(BRANCH_ID=None))
        self.assertIn('Completa', evaluar(MANUFACTURER_ID=None))

    def test_demo_sin_archivo_de_entrenamiento(self):
        from credito.demo import cargar_demo
        from credito.respuestas import prioridades
        historico, servicio = cargar_demo(ROOT/'artifacts/invoicia_demo.json')
        app = crear_app(servicio=servicio, historico=historico)
        self.assertEqual(app.server.test_client().get('/_dash-layout').status_code, 200)
        for periodo in PERIODOS:
            resumen = prioridades(historico, periodo)
            self.assertEqual(resumen, self.web['prioridades'][periodo])
            r = self.invocar('prioridades.children', 'periodo.value', {'periodo': periodo})
            self.assertIn(resumen['referencia'], json.dumps(r, ensure_ascii=False))
        self.assertEqual(len(self.web['curvas']), len(self.web['riesgos']['reglas']))
        self.assertNotIn('_p', servicio.informe['negocio'])
        self.assertNotIn('_y', servicio.informe['negocio'])

    def test_calibracion_seleccion_sin_octubre(self):
        from credito.calibracion_temporal import comparar
        import pandas as pd
        fechas = pd.Series(pd.to_datetime(['2018-09-18', '2018-09-26', '2018-10-04']).repeat(6))
        p = np.tile([.08, .12, .15, .18, .32, .46], 3)
        y = np.tile([0, 1, 0, 0, 1, 0], 3)
        antes = comparar(y, p, fechas)
        y[-6:] = 1 - y[-6:]
        despues = comparar(y, p, fechas)
        self.assertEqual(antes['seleccion'], despues['seleccion'])
        self.assertEqual(antes['brier_control'], despues['brier_control'])
        self.assertNotEqual(antes['brier_octubre'], despues['brier_octubre'])

    def test_limite_de_cartera(self):
        reglas = self.web['riesgos']['reglas']
        casos = [('0', None), ('14,81', None), ('14.82', 42986), ('16,07', 52306),
                 ('16.92', 57746), ('17', 57746), ('18', 57746), ('19,03', 57746),
                 ('20', 71967), ('20,01', 78692), ('22', 85764), ('23.52', 98364), ('100', 98364)]
        for valor, n in casos:
            with self.subTest(valor=valor):
                r = self.invocar('..recomendacion.', 'limite-impago.value', {'limite-impago':valor})
                i = r['regla']['value']
                self.assertEqual(None if i is None else reglas[i]['cantidad'], n)
                self.assertAlmostEqual(r['curva']['figure']['layout']['shapes'][0]['y0'],
                                       float(valor.replace(',', '.'))/100)
                if n is not None:
                    self.assertTrue(reglas[i]['automatico'])
        for valor in ('', None, '-1', '100.01', '17,000', 'abc'):
            self.assertEqual(elegir_escenario(reglas, valor), (None, None))

    def test_presets_y_limite_exacto(self):
        for v in (15, 17, 20, 22):
            clicks = {f'limite-{k}':int(k == v) for k in (15, 17, 20, 22)}
            r = self.invocar('limite-impago.value', f'limite-{v}.n_clicks', clicks)
            self.assertEqual(r['limite-impago']['value'], str(v))
        datos = escenarios_locales(self.train, self.servicio, ROOT)
        reglas = presentar(datos)['reglas']
        for r, origen in zip(reglas, datos['reglas']):
            self.assertLessEqual(origen['pendientes']*10000, r['minimo']*origen['creditos'])
            self.assertGreater(origen['pendientes']*10000, (r['minimo']-1)*origen['creditos'])
