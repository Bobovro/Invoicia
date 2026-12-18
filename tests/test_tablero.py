import json
from io import StringIO
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from credito.analitica import SEGMENTOS, agrupar_historico
from credito.datos import MORA, ROOT, TARGET, cargar_datos, dividir_por_mes
from credito.modelos import Modelo, Preparador
from credito.servicios import ResultadoEvaluacion, ServicioBoceto, ServicioModeloLocal, SolicitudCredito, validar_solicitud
from credito.tablero import crear_app, numero, porcentaje, resumen_historico


class IntegracionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.test = cargar_datos()
        # El boceto debe funcionar aunque la carga de modelos no sea posible.
        with patch.object(Modelo, 'from_dict', side_effect=AssertionError('No cargar modelos en boceto')):
            cls.app = crear_app()
        cls.client = cls.app.server.test_client()

    def callback(self, output, outputs, inputs, changed):
        result = self.client.post('/_dash-update-component', json={'output':output, 'outputs':outputs, 'inputs':inputs, 'state':[], 'changedPropIds':[changed]})
        self.assertEqual(result.status_code,200,result.data.decode()[:500])
        return result.get_json()['response']

    def test_particion_e_inferencia_noviembre(self):
        agosto, septiembre, octubre = dividir_por_mes(self.train)
        self.assertLess(agosto.FECHA.max(),septiembre.FECHA.min())
        self.assertLess(septiembre.FECHA.max(),octubre.FECHA.min())
        self.assertNotIn(TARGET,self.test)
        bundle = json.loads((ROOT/'artifacts/modelo.json').read_text(encoding='utf-8'))
        prep, modelo = Preparador.from_dict(bundle['preparador']), Modelo.from_dict(bundle['modelo'])
        p = modelo.predict_proba(prep.transform(self.test))
        saved = pd.read_csv(ROOT/'artifacts/predicciones_test.csv')
        self.assertEqual(len(p),len(self.test))
        np.testing.assert_allclose(p,saved.prob_incumplir_primera_cuota)

    def test_indicadores_en_todos_los_filtros(self):
        for periodo in ['todos','2018-08','2018-09','2018-10']:
            esperado = self.train if periodo=='todos' else self.train.loc[self.train.MES.eq(periodo)]
            for segmento in SEGMENTOS:
                with self.subTest(periodo=periodo,segmento=segmento):
                    cards,fig,_,filas = resumen_historico(self.train,periodo,segmento)
                    self.assertEqual(cards[0].children[1].children,numero(len(esperado)))
                    self.assertEqual(cards[1].children[1].children,numero(esperado[TARGET].sum()))
                    self.assertEqual(cards[2].children[1].children,porcentaje(esperado[TARGET].mean()))
                    self.assertEqual(sum(int(str(f.children[1].children).replace('.','')) for f in filas),len(esperado))
                    self.assertTrue(len(fig.data[0].x)>0)

    def test_buro_distingue_codigos_sin_calificacion(self):
        _, tabla = agrupar_historico(self.train, 'todos', 'Historial')
        self.assertEqual(tabla.loc['Sin historial de buró', 'n'], self.train.PERFORM_CNS_SCORE.eq(0).sum())
        self.assertEqual(tabla.loc['No calificado', 'n'], self.train.PERFORM_CNS_SCORE.between(11, 18).sum())

    def formulario(self, values, changed='evaluar.n_clicks'):
        keys = [('evaluar','n_clicks'),('ltv','value'),('puntaje','value'),('empleo','value'),('mora','value'),('historial','value')]
        return self.callback('resultado.children',{'id':'resultado','property':'children'},[{'id':k,'property':prop,'value':v} for (k,prop),v in zip(keys,[1,*values])],changed)['resultado']['children']

    def test_rutas_y_boceto_por_callback(self):
        for ruta in ['/','/_dash-layout','/_dash-dependencies','/assets/style.css','/assets/marca.svg','/assets/icons/evaluacion.svg']:
            with self.client.get(ruta) as respuesta:
                self.assertEqual(respuesta.status_code,200)
        texto = json.dumps(self.formulario([82,650,'Salaried',1,'si']),ensure_ascii=False)
        self.assertIn('Modelo pendiente',texto)
        self.assertIn('Datos revisados',texto)
        self.assertNotIn('Estimación experimental',texto)
        for values in [[0,650,'Salaried',1,'si'],[82,None,'Salaried',1,'si'],[82,650.5,'Salaried',1,'si'],[82,0,'Salaried',1,'si'],[82,0,'Salaried',0,'otro']]:
            self.assertEqual(self.formulario(values)['props']['className'],'error')
        texto = json.dumps(self.formulario([82,650,'Salaried',1,'si'],'ltv.value'),ensure_ascii=False)
        self.assertIn('Completa los datos',texto)
        self.assertNotIn('Datos revisados',texto)
        self.assertIn('Modelo pendiente',json.dumps(self.formulario([82,0,'Salaried',0,'no']),ensure_ascii=False))

    def test_navegacion_y_exportacion_filtrada(self):
        key = next(k for k in self.app.callback_map if k.startswith('..vista-historico'))
        outputs = [{'id':o.component_id,'property':o.component_property} for o in self.app.callback_map[key]['output']]
        for vista in ['historico','riesgos','solicitud','datos','modelo','desconocida']:
            r = self.callback(key,outputs,[{'id':'ubicacion','property':'hash','value':'#'+vista}],'ubicacion.hash')
            activa = vista if vista in ['historico','solicitud'] else 'historico'
            for v in ['historico','solicitud']:
                self.assertEqual(r['vista-'+v]['style']['display'],'block' if v==activa else 'none')
                self.assertEqual(r['nav-'+v]['aria-current'],'page' if v==activa else None)
            self.assertNotIn('vista-datos',r)
            self.assertNotIn('vista-modelo',r)
        layout = self.client.get('/_dash-layout').get_json()
        def ids(nodo):
            if isinstance(nodo,dict):
                if 'id' in nodo.get('props',{}):
                    yield nodo['props']['id']
                for valor in nodo.values():
                    yield from ids(valor)
            elif isinstance(nodo,list):
                for valor in nodo:
                    yield from ids(valor)
        vistas = {id_ for id_ in ids(layout) if id_.startswith('vista-')}
        self.assertEqual(vistas,{'vista-historico','vista-solicitud'})
        payload = {'output':'descarga.data','outputs':{'id':'descarga','property':'data'},
            'inputs':[{'id':'exportar','property':'n_clicks','value':1}],
            'state':[{'id':'periodo','property':'value','value':'2018-09'},{'id':'segmento','property':'value','value':'Empleo'}],
            'changedPropIds':['exportar.n_clicks']}
        r = self.client.post('/_dash-update-component',json=payload)
        self.assertEqual(r.status_code,200)
        export = r.get_json()['response']['descarga']['data']
        csv = pd.read_csv(StringIO(export['content']))
        datos = self.train.loc[self.train.MES.eq('2018-09')]
        self.assertEqual(csv.n.sum(),len(datos))
        self.assertEqual(csv.incumplimientos.sum(),datos[TARGET].sum())
        self.assertAlmostEqual(float((csv.n*csv.tasa).sum()/csv.n.sum()),datos[TARGET].mean())
        self.assertEqual(set(csv.periodo),{'Septiembre 2018'})
        self.assertEqual(set(csv.dimension),{'Tipo de empleo'})

    def test_contrato_y_adaptador_explicito(self):
        solicitud = SolicitudCredito(82,650,'Salaried',1,True)
        resultado = ServicioBoceto().evaluar(solicitud)
        self.assertEqual(resultado.estado,'pendiente')
        self.assertIsNone(resultado.probabilidad)
        with self.assertRaises(ValueError):
            ResultadoEvaluacion('pendiente','',.4)
        with self.assertRaises(ValueError):
            ResultadoEvaluacion('estimado','',float('nan'))
        with self.assertRaises(ValueError):
            SolicitudCredito(82,0,'Salaried',1,True)
        servicio = ServicioModeloLocal(ROOT/'artifacts/modelo.json',ROOT/'train.csv')
        resultado = servicio.evaluar(solicitud)
        self.assertEqual(resultado.estado,'estimado')
        self.assertTrue(0<=resultado.probabilidad<=1)
        self.assertTrue(resultado.version)
        with patch('credito.servicios.sha256') as hash_falso:
            hash_falso.return_value.hexdigest.return_value = 'csv-modificado'
            with self.assertRaisesRegex(ValueError,'no corresponde'):
                ServicioModeloLocal(ROOT/'artifacts/modelo.json',ROOT/'train.csv')

    def test_vista_acepta_un_servicio_nuevo(self):
        class ServicioPrueba:
            modo = 'experimental'
            def evaluar(self, solicitud):
                self.solicitud = solicitud
                return ResultadoEvaluacion('estimado','Salida de prueba',.123,'prueba-v1')
        servicio = ServicioPrueba()
        app = crear_app(servicio=servicio)
        keys = [('evaluar','n_clicks'),('ltv','value'),('puntaje','value'),('empleo','value'),('mora','value'),('historial','value')]
        r = app.server.test_client().post('/_dash-update-component',json={
            'output':'resultado.children','outputs':{'id':'resultado','property':'children'},
            'inputs':[{'id':k,'property':p,'value':v} for (k,p),v in zip(keys,[1,82,650,'Salaried',1,'si'])],
            'state':[], 'changedPropIds':['evaluar.n_clicks']})
        self.assertEqual(r.status_code,200)
        self.assertEqual(servicio.solicitud.puntaje,650)
        texto = json.dumps(r.get_json(),ensure_ascii=False)
        self.assertIn('12,3 %',texto)
        self.assertIn('prueba-v1',texto)

    def test_historial_y_carga_de_ejemplo(self):
        output = '..puntaje.value...puntaje.disabled..'
        payload = {'output':output, 'outputs':[{'id':'puntaje','property':'value'},{'id':'puntaje','property':'disabled'}],
            'inputs':[{'id':'historial','property':'value','value':'no'},{'id':'ejemplo','property':'n_clicks','value':0}],
            'state':[{'id':'puntaje','property':'value','value':650}], 'changedPropIds':['historial.value']}
        r = self.client.post('/_dash-update-component', json=payload)
        self.assertEqual(r.status_code,200)
        self.assertEqual(r.get_json()['response']['puntaje'],{'value':0,'disabled':True})
        payload['inputs'] = [{'id':'historial','property':'value','value':'si'},{'id':'ejemplo','property':'n_clicks','value':1}]
        payload['changedPropIds'] = ['ejemplo.n_clicks']
        r = self.client.post('/_dash-update-component', json=payload)
        self.assertEqual(r.status_code,200)
        self.assertEqual(r.get_json()['response']['puntaje'],{'value':650,'disabled':False})

    def test_validacion_numeros(self):
        for valor in [None,float('nan'),float('inf'),True]:
            with self.assertRaises(ValueError):
                validar_solicitud(valor,650,'Salaried',1)
        with self.assertRaises(ValueError):
            validar_solicitud(82,650,'Salaried',-1)

    def test_clasificacion_simulada_en_el_umbral(self):
        aceptado = ResultadoEvaluacion('estimado', 'Prueba', .19, umbral=.20, bajo_umbral=True)
        self.assertTrue(aceptado.bajo_umbral)
        alerta = ResultadoEvaluacion('estimado', 'Prueba', .20, umbral=.20, bajo_umbral=False)
        self.assertFalse(alerta.bajo_umbral)
        with self.assertRaises(ValueError):
            ResultadoEvaluacion('estimado', 'Prueba', .20, umbral=.20, bajo_umbral=True)


if __name__ == '__main__':
    unittest.main()
