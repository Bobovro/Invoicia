"""Comparación temporal de clasificadores para la primera cuota."""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .datos import TARGET, NUMERICAS, dividir_por_mes, entradas_modelo
from .modelo_portable import exportar_parametros, huella


def candidatos():
    algoritmos = {
        'Regresión logística': LogisticRegression(max_iter=500),
        'Árbol de decisión': DecisionTreeClassifier(max_depth=5, min_samples_leaf=120, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=150, max_depth=10, min_samples_leaf=80,
                                                random_state=42, n_jobs=4),
        'Gradient Boosting': HistGradientBoostingClassifier(learning_rate=.07, max_iter=110, max_leaf_nodes=15,
                                                           random_state=42),
        'Red neuronal MLP': MLPClassifier(hidden_layer_sizes=(24, 12), max_iter=90, early_stopping=True,
                                        random_state=42),
    }
    modelos = {}
    for nombre, estimador in algoritmos.items():
        preprocesamiento = ColumnTransformer([
            ('num', make_pipeline(SimpleImputer(strategy='median'), StandardScaler()),
             ['LTV', 'PERFORM_CNS_SCORE', 'MORA_LOG', 'SIN_HISTORIAL_BURO']),
            ('empleo', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['EMPLOYMENT_TYPE']),
        ])
        modelos[nombre] = make_pipeline(preprocesamiento, estimador)
    return modelos


def predecir(modelo, frame):
    return modelo.predict_proba(entradas_modelo(frame))[:, 1]


def elegir_umbral(y, prob):
    precision, recall, umbrales = precision_recall_curve(y, prob)
    precision, recall = precision[:-1], recall[:-1]
    suma = precision + recall
    f1 = np.divide(2 * precision * recall, suma, out=np.zeros_like(suma), where=suma > 0)
    # En empate se elige el mayor umbral, que genera menos alertas.
    mejor = np.flatnonzero(f1 == f1.max())[-1]
    return float(umbrales[mejor])


def evaluar(y, prob, umbral):
    pred = prob >= umbral
    vn, fp, fn, vp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        'brier': float(brier_score_loss(y, prob)), 'roc_auc': float(roc_auc_score(y, prob)),
        'ap': float(average_precision_score(y, prob)), 'accuracy': float(accuracy_score(y, pred)),
        'precision': float(precision_score(y, pred, zero_division=0)),
        'recall': float(recall_score(y, pred, zero_division=0)), 'f1': float(f1_score(y, pred, zero_division=0)),
        'umbral': umbral, 'tasa_alertas': float(pred.mean()), 'media_predicha': float(prob.mean()),
        'tasa_observada': float(y.mean()), 'vn': int(vn), 'fp': int(fp), 'fn': int(fn), 'vp': int(vp),
    }


def comparar(train, progreso=print):
    agosto, septiembre, octubre = dividir_por_mes(train)
    desarrollo = pd.concat([agosto, septiembre], ignore_index=True)
    x_agosto = entradas_modelo(agosto)
    x_desarrollo = entradas_modelo(desarrollo)
    modelos = candidatos()
    validacion = {}
    for nombre, modelo in modelos.items():
        progreso(f'Validación: {nombre}')
        modelo.fit(x_agosto, agosto[TARGET])
        prob = predecir(modelo, septiembre)
        validacion[nombre] = evaluar(septiembre[TARGET], prob, elegir_umbral(septiembre[TARGET], prob))

    elegido = min(validacion, key=lambda nombre: validacion[nombre]['brier'])
    retrospectiva, probabilidades = {}, {}
    for nombre, modelo in modelos.items():
        progreso(f'Evaluación retrospectiva: {nombre}')
        modelo.fit(x_desarrollo, desarrollo[TARGET])
        prob = predecir(modelo, octubre)
        probabilidades[nombre] = prob
        retrospectiva[nombre] = evaluar(octubre[TARGET], prob, validacion[nombre]['umbral'])

    p_base = np.full(len(octubre), desarrollo[TARGET].mean())
    referencia = evaluar(octubre[TARGET], p_base, .5)
    calibracion = pd.DataFrame({'estimada': probabilidades[elegido], 'observada': octubre[TARGET].to_numpy()})
    calibracion['tramo'] = pd.qcut(calibracion.estimada, 10, duplicates='drop')
    tramos = calibracion.groupby('tramo', observed=True).agg(
        n=('observada', 'size'), predicha=('estimada', 'mean'), real=('observada', 'mean'),
    ).reset_index(drop=True)
    informe = {
        'elegido': elegido, 'version_sklearn': sklearn.__version__, 'septiembre': validacion,
        'octubre_retrospectivo': retrospectiva, 'octubre_referencia_tasa_fija': referencia,
        'muestras': {'agosto': len(agosto), 'septiembre': len(septiembre), 'octubre': len(octubre)},
        'calibracion_octubre': tramos.to_dict('records'),
        'rangos': {c: [float(desarrollo[c].min()), float(desarrollo[c].max())] for c in NUMERICAS},
    }
    return modelos[elegido], informe, probabilidades, octubre[TARGET].to_numpy()

def guardar_comparacion(modelo, informe, ruta_train, carpeta):
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    nombre_modelo = 'modelo_comparacion.json'
    nombre_informe = 'evaluacion_comparacion.json'
    temporal_modelo = carpeta / (nombre_modelo + '.tmp')
    temporal_informe = carpeta / (nombre_informe + '.tmp')
    temporal_modelo.write_text(json.dumps(exportar_parametros(modelo), allow_nan=False), encoding='utf-8')
    metadata = {**informe, 'train_sha256': huella(ruta_train), 'modelo_sha256': huella(temporal_modelo)}
    temporal_informe.write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporal_modelo.replace(carpeta / nombre_modelo)
    temporal_informe.replace(carpeta / nombre_informe)
