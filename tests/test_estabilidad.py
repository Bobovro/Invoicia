"""Pruebas de las ventanas temporales y variables del experimento local."""
import unittest
import numpy as np
import pandas as pd

from credito.estabilidad import (REF, agregar_vehiculo, elegir, intervalo_diario, referencias)


class EstabilidadTests(unittest.TestCase):
    def test_precios_sin_etiquetas_ni_grupos_pequenos(self):
        d = pd.DataFrame({'ASSET_COST':[100]*30+[999]*4, 'MANUFACTURER_ID':[45]*30+[67]*4})
        mapa = referencias(d)
        self.assertEqual(mapa,{'general':100., 'fabricante':{'45':100.}})
        datos = d.tail(1).assign(DISBURSED_AMOUNT=400,LTV=50,PRIMARY_INSTAL_AMT=90,
                                  PRI_CURRENT_BALANCE=-2)
        x = pd.DataFrame(index=datos.index)
        a = agregar_vehiculo(x,datos,mapa)
        b = agregar_vehiculo(x,datos.assign(LOAN_DEFAULT=1),mapa)
        pd.testing.assert_frame_equal(a,b)
        self.assertAlmostEqual(a.PRECIO_REL_MARCA.iloc[0],9.99,places=5)
        self.assertEqual(a.BRECHA_CON_COSTO.iloc[0],599)
        self.assertEqual(a.BRECHA_COSTO_LTV.iloc[0],499.5)

    def test_exige_dos_periodos_y_respeta_empates(self):
        y = np.array([0,1,0,1]*2)
        primera = np.arange(8)<4
        referencia = np.array([.15,.15,.3,.3]*2)
        mejor = np.array([.1,.7,.1,.7]*2)
        parcial = np.r_[mejor[:4],1-mejor[4:]]
        r = elegir(y,{REF:referencia,'mejor':mejor,'parcial':parcial},primera)
        self.assertEqual(r['admitidos'],['mejor'])
        self.assertEqual(r['candidato'],'mejor')
        self.assertEqual(r['umbrales']['mejor'],.7)

    def test_remuestreo_por_fecha(self):
        y = np.array([0,1,1,0])
        p = np.array([.1,.8,.7,.2])
        r = intervalo_diario([1,1,2,2],y,p,p)
        self.assertEqual(r['dias'],2)
        self.assertEqual(r['intervalo'],[0.,0.])

    def test_proveedor_desconocido_y_mediana(self):
        from credito.perfil_proveedor import perfil, contrastes
        datos = pd.DataFrame({'SUPPLIER_ID':[2]*30+[4], 'ASSET_COST':[100]*30+[300],
                              'LTV':[70]*31,'DISBURSED_AMOUNT':[67]*31})
        mapa = perfil(datos)
        self.assertEqual(list(mapa['medianas']), ['2'])
        fila = datos.tail(1).assign(SUPPLIER_ID=99999)
        z = contrastes(pd.DataFrame(index=fila.index),fila,mapa)
        self.assertAlmostEqual(z.PRECIO_REL_PROVEEDOR.iloc[0],3.)
        self.assertAlmostEqual(z.DIF_REL_PROVEEDOR.iloc[0],140.)

    def test_tasa_promediada_no_ve_el_resultado_propio(self):
        from credito.perfil_proveedor import promedio_excluido
        ids = pd.Series([2]*60+[4]*80)
        y = np.arange(140)%2
        estimacion = promedio_excluido(ids,y)
        y[10] = 1-y[10]
        otro = promedio_excluido(ids,y)
        self.assertEqual(estimacion[10],otro[10])
