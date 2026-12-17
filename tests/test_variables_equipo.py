"""Pruebas aisladas de fórmulas, particiones y límites. Sin archivos de solicitantes."""
import unittest
import numpy as np
import pandas as pd
from credito.variables_equipo import construir, equipo
from credito.experimento_interno import proveedor


class VariablesEquipoTests(unittest.TestCase):
    def setUp(self):
        self.d = pd.DataFrame(dict(
            PRI_NO_OF_ACCTS=[3,0,2], SEC_NO_OF_ACCTS=[1,0,0],
            PRI_ACTIVE_ACCTS=[2,0,0], SEC_ACTIVE_ACCTS=[1,0,0],
            PRI_OVERDUE_ACCTS=[1,0,1], SEC_OVERDUE_ACCTS=[0,0,0],
            PRI_CURRENT_BALANCE=[70,0,-8], SEC_CURRENT_BALANCE=[20,0,0],
            PRI_DISBURSED_AMOUNT=[100,0,0], SEC_DISBURSED_AMOUNT=[50,0,0],
            PRIMARY_INSTAL_AMT=[9,0,0], SEC_INSTAL_AMT=[1,0,0],
            ASSET_COST=[110,200,300], DISBURSED_AMOUNT=[100,100,200],
            NEW_ACCTS_IN_LAST_SIX_MONTHS=[2,0,0], NO_OF_INQUIRIES=[1,0,0],
            DELINQUENT_ACCTS_IN_LAST_SIX_MONTHS=[1,0,0]), index=[12,7,3])

    def test_formulas_y_orden(self):
        x = construir(self.d)
        self.assertEqual(x.index.tolist(),[12,7,3])
        self.assertEqual(equipo(self.d).shape[1],14)
        self.assertEqual(x.shape[1],21)
        np.testing.assert_allclose(x.loc[12].values,
            [4,3,1,90,150,10,.75,1/3,.6,.1,.5,10,1,1,.25,30,-1,0,0,0,0])

    def test_denominador_y_saldo(self):
        x = construir(self.d)
        self.assertEqual(x.loc[7,'SIN_CUENTAS'],1)
        self.assertEqual(x.loc[3,'RATIO_VENCIDAS'],0)
        self.assertEqual(x.loc[3,'VENCIDAS_SOBRE_TOTAL'],.5)
        self.assertEqual(x.loc[3,'VENCIDAS_SUPERAN_ACTIVAS'],1)
        self.assertEqual(x.loc[3,'TOTAL_SALDO'],-8)
        self.assertEqual(x.loc[3,'SIN_DESEMBOLSO_PREVIO'],1)

    def test_ignora_objetivo_e_identificador(self):
        pd.testing.assert_frame_equal(construir(self.d),
            construir(self.d.assign(UNIQUEID=[7,2,1], LOAN_DEFAULT=[0,1,1])))

    def test_proveedor_no_usa_etiqueta_propia(self):
        ids = pd.Series([1,2,1,3,4,2,5,1,2,1])
        y = np.arange(len(ids)) % 2
        fuera = pd.Series([999])
        x, nuevo = proveedor(ids, fuera, y)
        self.assertEqual(nuevo[0], y.mean())
        for i in range(len(y)):
            otro = y.copy()
            otro[i] = 1 - otro[i]
            self.assertEqual(proveedor(ids, fuera, otro)[0][i], x[i])
