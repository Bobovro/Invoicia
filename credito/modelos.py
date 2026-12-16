"""Modelos de referencia explícitos en NumPy, serializados como JSON.

Regresión logística con regularización L2 ajustada por Newton y Gaussian Naive
Bayes. Son una base académica pequeña; no sustituyen la comparación posterior
con modelos de árboles ni una validación para uso real.
"""
import numpy as np

from .datos import EMPLEOS, MORA, NUMERICAS, preparar_campos


def sigmoid(z):
    return np.exp(-np.logaddexp(0, -np.asarray(z, dtype=float)))


class Preparador:
    def fit(self, frame):
        data = preparar_campos(frame)
        self.medianas = data[NUMERICAS].median().to_numpy(float)
        if not np.isfinite(self.medianas).all():
            raise ValueError('Una variable numérica no tiene valores válidos para imputar.')
        valores = self._base(data)
        self.media = valores.mean(axis=0)
        self.escala = valores.std(axis=0)
        self.escala[self.escala < 1e-8] = 1
        return self

    def _base(self, data):
        raw = data[NUMERICAS].to_numpy(float)
        raw = np.where(np.isnan(raw), self.medianas, raw)
        ltv, score, mora = raw.T
        if (mora < 0).any():
            raise ValueError('El número de cuentas en mora no puede ser negativo.')
        empleo = data.EMPLOYMENT_TYPE.to_numpy()
        return np.column_stack([ltv, score, np.log1p(mora), (score == 0).astype(float),
                                *[(empleo == e).astype(float) for e in EMPLEOS]])

    def transform(self, frame):
        return (self._base(preparar_campos(frame)) - self.media) / self.escala

    def to_dict(self):
        return {k: getattr(self, k).tolist() for k in ['medianas', 'media', 'escala']}

    @classmethod
    def from_dict(cls, data):
        obj = cls()
        for k, v in data.items():
            setattr(obj, k, np.array(v, dtype=float))
        return obj


class Modelo:
    def __init__(self, tipo='logistica', regularizacion=1.0):
        self.tipo = tipo
        self.regularizacion = regularizacion

    def fit(self, x, y):
        y = np.asarray(y, dtype=float)
        if self.tipo == 'logistica':
            a = np.column_stack([np.ones(len(x)), x])
            w = np.zeros(a.shape[1])
            penalizacion = np.eye(len(w)) * self.regularizacion / len(y)
            penalizacion[0, 0] = 0
            def perdida(coef):
                z = a @ coef
                return np.mean(np.logaddexp(0, z) - y*z) + .5*coef @ penalizacion @ coef
            for _ in range(60):
                p = sigmoid(a @ w)
                grad = a.T @ (p-y) / len(y) + penalizacion @ w
                if np.max(np.abs(grad)) < 1e-7:
                    break
                hess = (a.T * np.maximum(p*(1-p), 1e-8)) @ a / len(y) + penalizacion
                paso = np.linalg.solve(hess + np.eye(len(w))*1e-9, grad)
                tasa = 1.0
                actual = perdida(w)
                while tasa > 1e-8 and perdida(w-tasa*paso) > actual:
                    tasa *= .5
                w -= tasa * paso
            self.parametros = {'coeficientes': w.tolist()}
        elif self.tipo == 'bayes':
            # Suavizado común evita varianzas nulas en categorías poco frecuentes.
            suavizado = max(float(np.var(x, axis=0).max())*1e-3, 1e-6)
            self.parametros = {
                'medias': [x[y == c].mean(axis=0).tolist() for c in [0, 1]],
                'varianzas': [(x[y == c].var(axis=0)+suavizado).tolist() for c in [0, 1]],
                'prior': float(y.mean()),
            }
        else:
            raise ValueError(f'Modelo desconocido: {self.tipo}')
        return self

    def predict_proba(self, x):
        if self.tipo == 'logistica':
            w = np.array(self.parametros['coeficientes'])
            return sigmoid(w[0] + x @ w[1:])
        medias = np.array(self.parametros['medias'])
        var = np.array(self.parametros['varianzas'])
        prior = self.parametros['prior']
        scores = [-.5*np.sum(np.log(2*np.pi*var[c])+(x-medias[c])**2/var[c], axis=1) + np.log([1-prior, prior][c]) for c in [0, 1]]
        return sigmoid(scores[1]-scores[0])

    def to_dict(self):
        return {'tipo': self.tipo, 'regularizacion': self.regularizacion, 'parametros': self.parametros}

    @classmethod
    def from_dict(cls, data):
        obj = cls(data['tipo'], data['regularizacion'])
        obj.parametros = data['parametros']
        return obj


def metricas(y, p):
    """ROC AUC con empates, AP por umbrales y errores de probabilidades."""
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=float)
    if len(y) != len(p) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Predicciones inválidas.')
    positivos, negativos = y.sum(), (1-y).sum()
    if positivos == 0 or negativos == 0:
        raise ValueError('Se necesitan ambas clases para calcular ROC AUC.')
    orden = np.argsort(p, kind='stable')
    valores, inicio, n = np.unique(p[orden], return_index=True, return_counts=True)
    del valores
    rangos = np.repeat(inicio + (n+1)/2, n)
    auc = (np.sum(rangos*y[orden])-positivos*(positivos+1)/2)/(positivos*negativos)
    orden = np.argsort(-p, kind='stable')
    acumulados = np.cumsum(y[orden])
    fin = np.r_[np.flatnonzero(np.diff(p[orden])), len(p)-1]
    tp = acumulados[fin]
    ap = np.sum(np.diff(np.r_[0, tp])/positivos * tp/(fin+1))
    return {'brier': float(np.mean((p-y)**2)), 'roc_auc': float(auc), 'ap': float(ap),
            'probabilidad_media': float(p.mean()), 'tasa_real': float(y.mean())}
