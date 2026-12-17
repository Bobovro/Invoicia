"""Variables disponibles en el formulario. No se usan identificadores de personas."""
import numpy as np
import pandas as pd

from .datos import (CONSULTAS, CUENTAS_PRIMARIAS, NUEVAS, MONTO, CUOTA, LIMITE, MORA,
                    HISTORIAL_MESES, convertir_a_meses, entradas_modelo)

SALDO = 'PRI_CURRENT_BALANCE'
EDAD_CUENTAS = 'AVERAGE_ACCT_AGE_MONTHS'
SECUNDARIAS = 'SEC_NO_OF_ACCTS'
VENCIDAS_SEC = 'SEC_OVERDUE_ACCTS'
SUCURSAL = 'BRANCH_ID'
EXTRAS = {SALDO: 'Saldo primario actual', EDAD_CUENTAS: 'Antigüedad media en meses',
          SECUNDARIAS: 'Cuentas secundarias', VENCIDAS_SEC: 'Secundarias vencidas',
          SUCURSAL: 'Sucursal de origen'}
EJEMPLOS = {SALDO: 34000, EDAD_CUENTAS: 16, SECUNDARIAS: 0, VENCIDAS_SEC: 0, SUCURSAL: 67}


def matriz(frame, originales):
    x = entradas_modelo(frame, originales)
    for c in (SALDO, EDAD_CUENTAS, SECUNDARIAS, VENCIDAS_SEC):
        x[c] = (convertir_a_meses(frame['AVERAGE_ACCT_AGE']) if c == EDAD_CUENTAS and c not in frame
                else pd.to_numeric(frame[c], errors='coerce'))
    x['FRACCION_NUEVAS'] = x[NUEVAS] / (x[CUENTAS_PRIMARIAS] + x[SECUNDARIAS]).clip(lower=1)
    x['CONSULTAS_NUEVAS'] = x[CONSULTAS] / (1 + x[NUEVAS])
    x['USO_CREDITO'] = x[SALDO] / x[LIMITE].clip(lower=1)
    x['SALDO_RELATIVO'] = x[SALDO] / x[MONTO]
    x['VENCIDAS_SEC_PCT'] = x[VENCIDAS_SEC] / x[SECUNDARIAS].clip(lower=1)
    x['INTENSIDAD_MORA'] = x[MORA] / (1 + x[HISTORIAL_MESES])
    x['LTV_PUNTAJE'] = x.LTV * x.PUNTAJE_CALIFICADO
    x['CUOTA_SALDO'] = x[CUOTA] / x[SALDO].clip(lower=1)
    x['ANTIGUEDAD_RELATIVA'] = x[EDAD_CUENTAS] / x[HISTORIAL_MESES].clip(lower=1)
    columnas = list(originales) + [SALDO, EDAD_CUENTAS, SECUNDARIAS, VENCIDAS_SEC,
        'FRACCION_NUEVAS', 'CONSULTAS_NUEVAS', 'USO_CREDITO', 'SALDO_RELATIVO', 'VENCIDAS_SEC_PCT',
        'INTENSIDAD_MORA', 'LTV_PUNTAJE', 'CUOTA_SALDO', 'ANTIGUEDAD_RELATIVA']
    for nombre in ('Salaried', 'Self employed', 'Sin dato'):
        clave = 'EMPLEO_' + nombre
        x[clave] = x.EMPLOYMENT_TYPE.eq(nombre).astype(int)
        columnas.append(clave)
    return x[columnas].astype('float32')


def aplicar_sucursal(ids, mapa):
    return ids.astype(int).astype(str).map(mapa['tasas']).fillna(mapa['media']).to_numpy('float32')


def preparar_sucursal(ids, y):
    """Suavizado con 300 operaciones. Cada fila se transforma sin su propia partición."""
    from sklearn.model_selection import KFold

    def ajustar(indices):
        d = pd.DataFrame({'s': ids.iloc[indices].to_numpy(), 'y': y[indices]})
        global_ = float(d.y.mean())
        g = d.groupby('s').y.agg(['sum', 'size'])
        tasas = (g['sum'] + 300 * global_) / (g['size'] + 300)
        return {'media': global_, 'tasas': {str(k): float(v) for k, v in tasas.items()}}

    valores = np.empty(len(ids), dtype='float32')
    for a, b in KFold(5, shuffle=True, random_state=42).split(ids):
        valores[b] = aplicar_sucursal(ids.iloc[b], ajustar(a))
    return valores, ajustar(np.arange(len(ids)))
