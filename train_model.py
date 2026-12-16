"""Ejecutar: python train_model.py. Mantiene octubre para evaluación final."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from credito.datos import ROOT, TARGET, cargar_datos, dividir_por_mes, perfil_calidad
from credito.modelos import Modelo, Preparador, metricas


def guardar_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def entrenar(carpeta=ROOT, salida=ROOT / 'artifacts'):
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    train, test = cargar_datos(carpeta)
    agosto, septiembre, octubre = dividir_por_mes(train)
    prep = Preparador().fit(agosto)
    x_train, x_val = prep.transform(agosto), prep.transform(septiembre)
    comparacion = []
    for tipo, nombre in [('logistica', 'Regresión logística'), ('bayes', 'Naive Bayes gaussiano')]:
        modelo = Modelo(tipo).fit(x_train, agosto[TARGET])
        comparacion.append({'tipo': tipo, 'modelo': nombre, **metricas(septiembre[TARGET], modelo.predict_proba(x_val))})
    elegido = min(comparacion, key=lambda item: item['brier'])
    desarrollo = pd.concat([agosto, septiembre], ignore_index=True)
    prep = Preparador().fit(desarrollo)
    modelo = Modelo(elegido['tipo']).fit(prep.transform(desarrollo), desarrollo[TARGET])
    p = modelo.predict_proba(prep.transform(octubre))
    evaluacion = metricas(octubre[TARGET], p)
    referencia = metricas(octubre[TARGET], np.full(len(octubre), desarrollo[TARGET].mean()))
    calidad = perfil_calidad(train, test)
    calibracion = pd.DataFrame({'probabilidad': p, 'real': octubre[TARGET].to_numpy()})
    calibracion['grupo'] = pd.qcut(calibracion.probabilidad, 10, duplicates='drop')
    tramos = calibracion.groupby('grupo', observed=True).agg(n=('real', 'size'), estimada=('probabilidad', 'mean'), observada=('real', 'mean')).reset_index(drop=True).to_dict('records')
    informe = {
        'modelo': elegido['modelo'], 'comparacion_septiembre': comparacion,
        'evaluacion_octubre': evaluacion, 'referencia_octubre': referencia,
        'calibracion_octubre': tramos,
        'particiones': {'entrenar_candidatos': len(agosto), 'seleccionar': len(septiembre), 'entrenar_final': len(desarrollo), 'evaluar_octubre': len(octubre)},
        'limitaciones': ['Datos de 2018; validación académica retrospectiva.', 'No se conoce la fecha en que estuvo disponible cada etiqueta.', 'La probabilidad no está recalibrada y puede subestimar o sobrestimar el riesgo.', 'Cuatro campos originales en esta primera versión; faltan comparaciones con más variables y modelos.', 'No se dispone de etiquetas de noviembre ni de solicitudes rechazadas; no se puede medir rentabilidad o impacto de una política de aprobación.'],
    }
    bundle = {
        'version': 1, 'creado_utc': datetime.now(timezone.utc).isoformat(),
        'train_sha256': hashlib.sha256((Path(carpeta)/'train.csv').read_bytes()).hexdigest(),
        'preparador': prep.to_dict(), 'modelo': modelo.to_dict(), 'informe': informe,
        'rangos': {c: [float(desarrollo[c].min()), float(desarrollo[c].max())] for c in ['LTV', 'PERFORM_CNS_SCORE', 'DELINQUENT_ACCTS_IN_LAST_SIX_MONTHS']},
    }
    guardar_json(salida/'modelo.json', bundle)
    guardar_json(salida/'evaluacion.json', informe)
    guardar_json(salida/'calidad_datos.json', calidad)
    pd.DataFrame({'UNIQUEID': test.UNIQUEID, 'prob_incumplir_primera_cuota': modelo.predict_proba(prep.transform(test))}).to_csv(salida/'predicciones_test.csv', index=False)
    print(json.dumps(informe, ensure_ascii=False, indent=2))
    return bundle


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT)
    parser.add_argument('--output-dir', type=Path, default=ROOT/'artifacts')
    args = parser.parse_args()
    entrenar(args.data_dir, args.output_dir)
