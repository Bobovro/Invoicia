"""Lectura, controles de calidad y partición temporal. No modifica los CSV."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TARGET = 'LOAN_DEFAULT'
MORA = 'DELINQUENT_ACCTS_IN_LAST_SIX_MONTHS'
CONSULTAS = 'NO_OF_INQUIRIES'
HISTORIAL_MESES = 'CREDIT_HISTORY_LENGTH_MONTHS'
MONTO = 'DISBURSED_AMOUNT'
CUENTAS_PRIMARIAS = 'PRI_NO_OF_ACCTS'
VENCIDAS_PRIMARIAS = 'PRI_OVERDUE_ACCTS'
COSTO = 'ASSET_COST'
ACTIVAS = 'PRI_ACTIVE_ACCTS'
NUEVAS = 'NEW_ACCTS_IN_LAST_SIX_MONTHS'
CUOTA = 'PRIMARY_INSTAL_AMT'
LIMITE = 'PRI_SANCTIONED_AMOUNT'
FABRICANTE = 'MANUFACTURER_ID'
CODIGOS_FABRICANTE = (45, 48, 49, 51, 67, 86, 120, 145)
NUMERICAS = ['LTV', 'PERFORM_CNS_SCORE', MORA]
EMPLEOS = {'Salaried': 'Asalariado', 'Self employed': 'Independiente', 'Sin dato': 'Sin dato'}
ENTRADAS_AMPLIADAS = {CONSULTAS: 'Consultas al buró', HISTORIAL_MESES: 'Historial crediticio en meses',
                      MONTO: 'Monto a desembolsar', CUENTAS_PRIMARIAS: 'Cuentas de crédito primarias',
                      VENCIDAS_PRIMARIAS: 'Cuentas primarias vencidas',
                      COSTO: 'Valor del vehículo', FABRICANTE: 'Código de fabricante',
                      ACTIVAS: 'Cuentas primarias activas', NUEVAS: 'Cuentas nuevas en 6 meses',
                      CUOTA: 'Cuota mensual primaria', LIMITE: 'Monto autorizado primario'}


def cargar_datos(carpeta=ROOT):
    carpeta = Path(carpeta)
    train = pd.read_csv(carpeta / 'train.csv')
    test = pd.read_csv(carpeta / 'test.csv')
    requeridas = {'UNIQUEID', 'DISBURSAL_DATE', 'EMPLOYMENT_TYPE', *NUMERICAS}
    for nombre, frame in [('train', train), ('test', test)]:
        if not requeridas.issubset(frame):
            raise ValueError(f'{nombre}: faltan columnas {sorted(requeridas - set(frame))}')
        if frame.UNIQUEID.isna().any() or frame.UNIQUEID.duplicated().any():
            raise ValueError(f'{nombre}: existen identificadores vacíos o repetidos.')
        frame['FECHA'] = pd.to_datetime(frame.DISBURSAL_DATE, format='%d-%m-%Y', errors='raise')
        frame['MES'] = frame.FECHA.dt.strftime('%Y-%m')
    if TARGET not in train or train[TARGET].isna().any() or set(train[TARGET].unique()) != {0, 1}:
        raise ValueError('train debe contener LOAN_DEFAULT con etiquetas 0 y 1, sin vacíos.')
    if TARGET in test:
        raise ValueError('test no debe contener la respuesta LOAN_DEFAULT.')
    if set(train.columns) - {TARGET} != set(test.columns):
        raise ValueError('Las columnas predictoras de train y test no coinciden.')
    if set(train.UNIQUEID) & set(test.UNIQUEID):
        raise ValueError('Hay identificadores compartidos entre train y test.')
    return train, test


def dividir_por_mes(train):
    esperados = {'2018-08', '2018-09', '2018-10'}
    if set(train.MES.unique()) != esperados:
        raise ValueError('Revisar la partición: se esperaban agosto, septiembre y octubre de 2018.')
    return tuple(train.loc[train.MES.eq(m)].copy() for m in sorted(esperados))


def convertir_a_meses(serie):
    partes = serie.astype('string').str.extract(r'^\s*(\d+)yrs\s+(\d+)mon\s*$')
    anios = pd.to_numeric(partes[0], errors='coerce')
    meses = pd.to_numeric(partes[1], errors='coerce')
    return (12 * anios + meses).where(meses.between(0, 11))


def estado_buro(puntaje):
    grupos = pd.Series('No calificado', index=puntaje.index)
    grupos.loc[puntaje.eq(0)] = 'Sin historial de buró'
    grupos.loc[puntaje.between(300, 890)] = 'Con calificación'
    return grupos


def preparar_campos(frame):
    """Reglas deterministas compartidas por entrenamiento y formulario."""
    out = frame[NUMERICAS + ['EMPLOYMENT_TYPE']].copy()
    for col in NUMERICAS:
        out[col] = pd.to_numeric(out[col], errors='coerce').replace([np.inf, -np.inf], np.nan)
    out['EMPLOYMENT_TYPE'] = out.EMPLOYMENT_TYPE.astype('string').str.strip().fillna('Sin dato').replace('', 'Sin dato')
    return out


def entradas_modelo(frame, columnas=()):
    datos = preparar_campos(frame)
    datos['MORA_LOG'] = np.log1p(datos[MORA].where(datos[MORA].ge(0)))
    datos['SIN_HISTORIAL_BURO'] = datos.PERFORM_CNS_SCORE.eq(0).astype(int)
    if 'PUNTAJE_CALIFICADO' in columnas:
        score = datos.PERFORM_CNS_SCORE
        datos['PUNTAJE_CALIFICADO'] = score.where(score.between(300, 890), 0)
        datos['NO_CALIFICADO'] = estado_buro(score).eq('No calificado').astype(int)

    for campo in ENTRADAS_AMPLIADAS:
        if campo not in columnas and not (campo == FABRICANTE and 'FAB_45' in columnas):
            continue
        if campo == HISTORIAL_MESES and campo not in frame and 'CREDIT_HISTORY_LENGTH' in frame:
            datos[campo] = convertir_a_meses(frame['CREDIT_HISTORY_LENGTH'])
        else:
            datos[campo] = pd.to_numeric(frame.reindex(columns=[campo])[campo], errors='coerce')
        datos[campo] = datos[campo].where(datos[campo].ge(0) & np.isfinite(datos[campo]))
    if 'PROPORCION_PRIMARIAS_VENCIDAS' in columnas:
        total, vencidas = datos[CUENTAS_PRIMARIAS], datos[VENCIDAS_PRIMARIAS]
        datos['PROPORCION_PRIMARIAS_VENCIDAS'] = (
            vencidas.div(total.where(total.gt(0))).clip(0, 1).where(total.ne(0), 0)
        )
    if 'FAB_45' in columnas:
        for codigo in CODIGOS_FABRICANTE:
            datos[f'FAB_{codigo}'] = datos[FABRICANTE].eq(codigo).astype(int)
    if 'DIFERENCIA_LTV' in columnas:
        # El LTV reportado y el desembolso neto no son equivalentes.
        datos['DIFERENCIA_LTV'] = datos.LTV - 100 * datos[MONTO] / datos[COSTO].where(datos[COSTO].gt(0))
        datos['DIFERENCIA_MONTO'] = datos.LTV * datos[COSTO] / 100 - datos[MONTO]
    if 'CUOTA_RELATIVA' in columnas:
        datos['CUOTA_RELATIVA'] = datos[CUOTA] / datos[MONTO].where(datos[MONTO].gt(0))
        datos['ACTIVAS_RELATIVAS'] = datos[ACTIVAS] / datos[CUENTAS_PRIMARIAS].clip(lower=1)
    return datos


def perfil_calidad(train, test):
    resultado = {}
    for name, frame in [('train', train), ('test', test)]:
        originales = frame.drop(columns=['FECHA', 'MES'])
        resultado[name] = {
            'filas': len(frame), 'columnas': len(originales.columns),
            'desde': frame.FECHA.min().date().isoformat(), 'hasta': frame.FECHA.max().date().isoformat(),
            'faltantes': {c: int(v) for c, v in originales.isna().sum().items() if v},
            'constantes': [c for c in originales if originales[c].nunique(dropna=False) == 1],
            'valores_negativos': {c: int((originales[c] < 0).sum()) for c in originales.select_dtypes('number') if (originales[c] < 0).any()},
        }
    diff = train.LTV - 100 * train.DISBURSED_AMOUNT / train.ASSET_COST
    resultado['ltv'] = {'diferencia_mediana_pp': float(diff.median()), 'advertencia': 'LTV no coincide exactamente con desembolso / costo. Confirmar definición antes de recalcularlo.'}
    resultado['tratamiento'] = {
        'empleo': 'Vacíos y texto vacío se conservan como Sin dato.',
        'numericas': 'Conversión a número; imputación por mediana aprendida solo con entrenamiento.',
        'score_cero': 'Se conserva y se añade indicador sin historial de buró.',
        'mora': 'Se usa log(1 + número de cuentas), sin eliminar observaciones.',
        'excluidas': 'Identificadores, fecha y demás campos no entran en este modelo inicial. Su incorporación queda pendiente de evaluar y justificar.',
    }
    return resultado
