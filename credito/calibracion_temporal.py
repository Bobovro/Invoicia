"""Auditoría temporal reproducible. No sustituye automáticamente el modelo activo."""
import json

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from .datos import ROOT, TARGET
from .modelo_portable import huella


def comparar(y, p, fechas):
    ajuste = (fechas < '2018-09-25')
    control = fechas.between('2018-09-25', '2018-09-30')
    octubre = fechas.dt.month == 10
    x = logit(np.clip(p, 1e-10, 1 - 1e-10))
    y_fit = y[ajuste]
    delta = brentq(lambda d: expit(x[ajuste] + d).mean() - y_fit.mean(), -35, 35)
    lr = LogisticRegression(C=100).fit(x[ajuste, None], y_fit)
    iso = IsotonicRegression(out_of_bounds='clip').fit(p[ajuste], y_fit)
    variantes = {'Original': p, 'Intercepto': expit(x + delta),
                 'Sigmoide': lr.predict_proba(x[:, None])[:, 1], 'Isotónica': iso.predict(p)}
    def medir(mascara):
        return {nombre: float(np.mean((pred[mascara] - y[mascara])**2))
                for nombre, pred in variantes.items()}
    criterios = medir(control)
    elegido = min(criterios, key=criterios.get)
    return dict(seleccion=elegido, brier_control=criterios, brier_octubre=medir(octubre),
                muestras=[int(m.sum()) for m in (ajuste, control, octubre)])


def auditar():
    ruta = ROOT / 'artifacts' / 'final'
    meta = json.loads((ruta / 'ajuste.json').read_text(encoding='utf8'))
    informe = json.loads((ROOT / 'artifacts/evaluacion_comparacion.json').read_text(encoding='utf8'))
    ganador = informe['estudio_final']['ganador']
    if (huella(ROOT / 'train.csv') != meta['train'] or meta['train'] != informe['train_sha256']
            or huella(ruta / 'predicciones.npz') != meta['predicciones']
            or meta['paquetes'][list(meta['plan']).index(ganador)] != informe['modelo_sha256']):
        raise ValueError('Las predicciones no corresponden al conjunto o al modelo activo.')
    df = pd.read_csv(ROOT / 'train.csv', usecols=['DISBURSAL_DATE', TARGET])
    fechas = pd.to_datetime(df.DISBURSAL_DATE, format='%d-%m-%Y')
    muestra = fechas >= '2018-09-16'
    with np.load(ruta / 'predicciones.npz') as archivo:
        return comparar(df.loc[muestra, TARGET].to_numpy(), archivo[ganador], fechas[muestra])


if __name__ == '__main__':
    print(json.dumps(auditar(), indent=2, ensure_ascii=False))
