"""Predicción en NumPy a partir de parámetros exportados del modelo entrenado."""

from hashlib import file_digest
from pathlib import Path

import numpy as np
import pandas as pd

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
    if hasattr(pipeline, 'calibracion_portable_'):
        parametros['calibracion'] = pipeline.calibracion_portable_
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


def logits_probabilidad(probabilidad):
    p = np.clip(probabilidad, 1e-12, 1 - 1e-12)
    return np.log(p) - np.log1p(-p)


def calibrar_probabilidad(probabilidad, calibracion):
    if calibracion is None:
        return probabilidad
    return sigmoid(calibracion['intercepto'] + calibracion['pendiente'] * logits_probabilidad(probabilidad))


def predecir_avanzado(params, frame):
    from .variables_avanzadas import SUCURSAL, aplicar_sucursal, matriz
    x = matriz(frame, params['originales'])
    if params['sucursales']:
        x['TASA_SUCURSAL'] = aplicar_sucursal(frame[SUCURSAL], params['sucursales'])
    if params.get('proveedores'):
        ids = frame.get('SUPPLIER_ID', pd.Series(0, index=frame.index)).fillna(0)
        x['TASA_PROVEEDOR'] = aplicar_sucursal(ids, params['proveedores'])
    if params.get('perfil_proveedor'):
        from .perfil_proveedor import contrastes
        x = contrastes(x, frame.assign(SUPPLIER_ID=ids), params['perfil_proveedor'])
    if params.get('precios_vehiculo'):
        from .estabilidad import agregar_vehiculo
        x = agregar_vehiculo(x, frame, params['precios_vehiculo'])
    if params.get('contexto_proveedor'):
        from .mejora_conjunta import contexto
        x = x.join(contexto(frame.assign(SUPPLIER_ID=ids), params['contexto_proveedor']))
    valores = x[params['columnas']].to_numpy(dtype='float32')
    if not np.isfinite(valores).all():
        raise ValueError('Revisa los datos financieros y del buró.')
    predicciones = []
    for comp in params['componentes']:
        logits = np.full(len(frame), comp['base'], dtype=float)
        for t in comp.get('arboles', []):
            logits += _recorrer(valores,t)
        for t in comp.get('simetricos', []):
            hojas = np.zeros(len(frame),dtype=int)
            for bit,(j,limite) in enumerate(zip(t['variable'], t['umbral'])):
                hojas += (valores[:,j] > limite).astype(int) << bit
            logits += np.asarray(t['valor'])[hojas]
        p_arboles = sigmoid(logits)
        peso = params.get('peso_positivo', 1.)
        predicciones.append(p_arboles / (p_arboles + peso * (1 - p_arboles)))
    p = (np.where(x.PUNTAJE_CALIFICADO.gt(0),predicciones[1],predicciones[0])
         if params['especialistas'] else np.mean(predicciones,axis=0))
    escala = params['calibracion']
    if escala and 'x' in escala:
        return np.interp(p, escala['x'], escala['y'])
    return calibrar_probabilidad(p, escala)


def predecir_portable(parametros, frame):
    if parametros['tipo'] == 'BoostingAvanzado':
        return predecir_avanzado(parametros, frame)
    entrada = entradas_modelo(frame, parametros['columnas'])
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
        return calibrar_probabilidad(sigmoid(logits), parametros.get('calibracion'))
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
