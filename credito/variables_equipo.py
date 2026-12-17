"""Indicadores del apartado 21.2 de Modelado v6 y extensiones de Invoicia.
Se construyen fila por fila sin leer la etiqueta. No se modifican los CSV originales.
"""
import numpy as np
import pandas as pd


def dividir(a, b):
    """Convención del equipo para reproducir v6. Ver también los avisos de base cero."""
    return a.div(b.where(b.ne(0))).where(b.ne(0), 0.0)


def equipo(d):
    x = pd.DataFrame(index=d.index)
    x['TOTAL_CUENTAS'] = d.PRI_NO_OF_ACCTS + d.SEC_NO_OF_ACCTS
    x['TOTAL_ACTIVAS'] = d.PRI_ACTIVE_ACCTS + d.SEC_ACTIVE_ACCTS
    x['TOTAL_VENCIDAS'] = d.PRI_OVERDUE_ACCTS + d.SEC_OVERDUE_ACCTS
    x['TOTAL_SALDO'] = d.PRI_CURRENT_BALANCE + d.SEC_CURRENT_BALANCE
    x['TOTAL_DESEMBOLSADO_PREVIO'] = d.PRI_DISBURSED_AMOUNT + d.SEC_DISBURSED_AMOUNT
    x['TOTAL_CUOTAS'] = d.PRIMARY_INSTAL_AMT + d.SEC_INSTAL_AMT
    x['RATIO_ACTIVAS'] = dividir(x.TOTAL_ACTIVAS, x.TOTAL_CUENTAS)
    x['RATIO_VENCIDAS'] = dividir(x.TOTAL_VENCIDAS, x.TOTAL_ACTIVAS)
    x['RATIO_SALDO'] = dividir(x.TOTAL_SALDO, x.TOTAL_DESEMBOLSADO_PREVIO)
    x['RATIO_CUOTA_PRESTAMO'] = dividir(x.TOTAL_CUOTAS, d.DISBURSED_AMOUNT)
    x['RATIO_CUENTAS_NUEVAS'] = dividir(d.NEW_ACCTS_IN_LAST_SIX_MONTHS, x.TOTAL_CUENTAS)
    x['DIFERENCIA_COSTO_NETO'] = d.ASSET_COST - d.DISBURSED_AMOUNT  # PAGO_INICIAL en v6
    x['TIENE_CONSULTAS'] = (d.NO_OF_INQUIRIES > 0).astype('int8')
    x['TIENE_MORA_RECIENTE'] = (d.DELINQUENT_ACCTS_IN_LAST_SIX_MONTHS > 0).astype('int8')
    return x


def adicionales(d, x):
    if not d.index.equals(x.index):
        raise ValueError('Los indicadores deben seguir el orden de las operaciones.')
    z = pd.DataFrame(index=d.index)
    z['VENCIDAS_SOBRE_TOTAL'] = dividir(x.TOTAL_VENCIDAS, x.TOTAL_CUENTAS)
    z['SALDO_POR_ACTIVA'] = dividir(x.TOTAL_SALDO, x.TOTAL_ACTIVAS)
    z['DIF_CONSULTAS_APERTURAS'] = d.NO_OF_INQUIRIES - d.NEW_ACCTS_IN_LAST_SIX_MONTHS
    z['SIN_CUENTAS'] = x.TOTAL_CUENTAS.eq(0).astype('int8')
    z['SIN_ACTIVAS'] = x.TOTAL_ACTIVAS.eq(0).astype('int8')
    z['SIN_DESEMBOLSO_PREVIO'] = x.TOTAL_DESEMBOLSADO_PREVIO.eq(0).astype('int8')
    z['VENCIDAS_SUPERAN_ACTIVAS'] = x.TOTAL_VENCIDAS.gt(x.TOTAL_ACTIVAS).astype('int8')
    return z


def construir(d):
    x = equipo(d)
    z = adicionales(d, x)
    tabla = pd.concat([x,z], axis=1)
    if not tabla.index.equals(d.index) or not np.isfinite(tabla.to_numpy()).all():
        raise ValueError('Revisar índices, nulos y divisiones de las variables derivadas.')
    return tabla
