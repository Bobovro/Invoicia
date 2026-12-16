"""Lectura, controles de calidad y partición temporal. No modifica los CSV."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TARGET = 'LOAN_DEFAULT'
MORA = 'DELINQUENT_ACCTS_IN_LAST_SIX_MONTHS'
NUMERICAS = ['LTV', 'PERFORM_CNS_SCORE', MORA]
EMPLEOS = {'Salaried': 'Asalariado', 'Self employed': 'Independiente', 'Sin dato': 'Sin dato'}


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


def preparar_campos(frame):
    """Reglas deterministas compartidas por entrenamiento y formulario."""
    out = frame[NUMERICAS + ['EMPLOYMENT_TYPE']].copy()
    for col in NUMERICAS:
        out[col] = pd.to_numeric(out[col], errors='coerce').replace([np.inf, -np.inf], np.nan)
    out['EMPLOYMENT_TYPE'] = out.EMPLOYMENT_TYPE.astype('string').str.strip().fillna('Sin dato').replace('', 'Sin dato')
    return out


def entradas_modelo(frame):
    datos = preparar_campos(frame)
    datos['MORA_LOG'] = np.log1p(datos[MORA].where(datos[MORA].ge(0)))
    datos['SIN_HISTORIAL_BURO'] = datos.PERFORM_CNS_SCORE.eq(0).astype(int)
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
