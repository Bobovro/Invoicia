"""Predicción en NumPy a partir de parámetros exportados del modelo entrenado."""

from hashlib import file_digest
from pathlib import Path

import numpy as np

from .datos import entradas_modelo
from .modelos import sigmoid


def _arbol_clasico(estimador):
    arbol = estimador.tree_
    pesos = arbol.value[:, 0, :]
    return {
        'izquierda': arbol.children_left.tolist(), 'derecha': arbol.children_right.tolist(),
        'variable': arbol.feature.tolist(), 'umbral': arbol.threshold.tolist(),
        'valor': (pesos[:, 1] / pesos.sum(axis=1)).tolist(),
    }


def _arbol_boosting(predictor):
    nodos = predictor.nodes
    if nodos['is_categorical'].any():
        raise ValueError('La exportación requiere variables categóricas previamente codificadas.')
    hoja = nodos['is_leaf'].astype(bool)
    return {
        'izquierda': np.where(hoja, -1, nodos['left'].astype(np.int64)).tolist(),
        'derecha': np.where(hoja, -1, nodos['right'].astype(np.int64)).tolist(),
        'variable': nodos['feature_idx'].tolist(), 'umbral': nodos['num_threshold'].tolist(),
        'valor': nodos['value'].tolist(),
    }


def exportar_parametros(pipeline):
    prep, modelo = [paso for _, paso in pipeline.steps]
    imp, escala = [paso for _, paso in prep.named_transformers_['num'].steps]
    columnas = next(columnas for nombre, _, columnas in prep.transformers_ if nombre == 'num')
    tipo = type(modelo).__name__
    parametros = {
        'tipo': tipo, 'columnas': list(columnas), 'medianas': imp.statistics_.tolist(),
        'media': escala.mean_.tolist(), 'escala': escala.scale_.tolist(),
        'empleos': prep.named_transformers_['empleo'].categories_[0].tolist(),
    }
    if tipo == 'HistGradientBoostingClassifier':
        parametros['base'] = float(modelo._baseline_prediction.item())
        parametros['arboles'] = [_arbol_boosting(predictor[0]) for predictor in modelo._predictors]
    elif tipo in ('DecisionTreeClassifier', 'RandomForestClassifier'):
        estimadores = [modelo] if tipo == 'DecisionTreeClassifier' else modelo.estimators_
        parametros['arboles'] = [_arbol_clasico(arbol) for arbol in estimadores]
    elif tipo == 'LogisticRegression':
        parametros.update(coef=modelo.coef_[0].tolist(), sesgo=float(modelo.intercept_[0]))
    elif tipo == 'MLPClassifier':
        if modelo.activation != 'relu' or modelo.out_activation_ != 'logistic':
            raise ValueError('La red exportable usa activación ReLU y una salida logística.')
        parametros.update(pesos=[p.tolist() for p in modelo.coefs_], sesgos=[s.tolist() for s in modelo.intercepts_])
    else:
        raise ValueError(f'Estimador no compatible: {tipo}')
    return parametros


def _recorrer(datos, arbol):
    izquierda, derecha, variable, umbral, valor = (np.asarray(arbol[campo]) for campo in
                                                    ['izquierda', 'derecha', 'variable', 'umbral', 'valor'])
    hojas = np.zeros(len(datos), dtype=int)
    filas = np.arange(len(datos))
    while len(filas):
        filas = filas[izquierda[hojas[filas]] >= 0]
        nodos = hojas[filas]
        hojas[filas] = np.where(datos[filas, variable[nodos]] <= umbral[nodos], izquierda[nodos], derecha[nodos])
    return valor[hojas]


def predecir_portable(parametros, frame):
    entrada = entradas_modelo(frame)
    numericas = entrada[parametros['columnas']].to_numpy(float)
    numericas = np.where(np.isnan(numericas), parametros['medianas'], numericas)
    numericas = (numericas - parametros['media']) / parametros['escala']
    empleos = entrada.EMPLOYMENT_TYPE.to_numpy()[:, None] == np.asarray(parametros['empleos'])
    valores = np.column_stack([numericas, empleos])
    tipo = parametros['tipo']
    if tipo == 'HistGradientBoostingClassifier':
        logits = np.full(len(valores), parametros['base'])
        for arbol in parametros['arboles']:
            logits += _recorrer(valores, arbol)
        return sigmoid(logits)
    if tipo in ('DecisionTreeClassifier', 'RandomForestClassifier'):
        valores = valores.astype(np.float32)
        probabilidades = np.zeros(len(valores))
        for arbol in parametros['arboles']:
            probabilidades += _recorrer(valores, arbol)
        return probabilidades / len(parametros['arboles'])
    if tipo == 'LogisticRegression':
        return sigmoid(valores @ parametros['coef'] + parametros['sesgo'])
    if tipo == 'MLPClassifier':
        capas = list(zip(parametros['pesos'], parametros['sesgos']))
        for pesos, sesgos in capas[:-1]:
            valores = np.maximum(0, valores @ pesos + sesgos)
        pesos, sesgos = capas[-1]
        return sigmoid((valores @ pesos + sesgos).ravel())
    raise ValueError(f'Estimador no compatible: {tipo}')


def huella(ruta):
    with Path(ruta).open('rb') as archivo:
        return file_digest(archivo, 'sha256').hexdigest()
