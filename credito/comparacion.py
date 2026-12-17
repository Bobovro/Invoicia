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

from .datos import (CONSULTAS, CUENTAS_PRIMARIAS, ENTRADAS_AMPLIADAS, HISTORIAL_MESES, MONTO, NUMERICAS,
                    TARGET, VENCIDAS_PRIMARIAS, dividir_por_mes, entradas_modelo)
from .datos import COSTO, ACTIVAS, NUEVAS, CUOTA, LIMITE, FABRICANTE, CODIGOS_FABRICANTE
from .modelo_portable import calibrar_probabilidad, exportar_parametros, huella, logits_probabilidad


COLUMNAS_BASE = ['LTV', 'PERFORM_CNS_SCORE', 'MORA_LOG', 'SIN_HISTORIAL_BURO']
COLUMNAS_BURO = ['LTV', 'PUNTAJE_CALIFICADO', 'MORA_LOG', 'SIN_HISTORIAL_BURO', 'NO_CALIFICADO']
COLUMNAS_AMPLIADAS = COLUMNAS_BURO + [CONSULTAS, HISTORIAL_MESES, MONTO]
COLUMNAS_CON_CUENTAS = COLUMNAS_AMPLIADAS + [
    CUENTAS_PRIMARIAS, VENCIDAS_PRIMARIAS, 'PROPORCION_PRIMARIAS_VENCIDAS',
]
REFERENCIA_MEJORA = 'Gradient Boosting · datos ampliados'
NOMBRE_MEJORA = 'Gradient Boosting · entrenamiento ajustado'


def pipeline_clasificador(estimador, columnas):
    preparacion = ColumnTransformer([
        ('num', make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), columnas),
        ('empleo', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['EMPLOYMENT_TYPE']),
    ])
    return make_pipeline(preparacion, estimador)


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
    variantes = {'Gradient Boosting · buró revisado': COLUMNAS_BURO,
                 REFERENCIA_MEJORA: COLUMNAS_AMPLIADAS}
    for nombre in variantes:
        algoritmos[nombre] = HistGradientBoostingClassifier(
            learning_rate=.07, max_iter=140, max_leaf_nodes=15, min_samples_leaf=100, random_state=42,
        )
    return {nombre: pipeline_clasificador(estimador, variantes.get(nombre, COLUMNAS_BASE))
            for nombre, estimador in algoritmos.items()}


def columnas_de_modelo(modelo):
    preparacion = modelo.named_steps['columntransformer']
    return next(columnas for nombre, _, columnas in preparacion.transformers if nombre == 'num')


def predecir(modelo, frame):
    prob = modelo.predict_proba(entradas_modelo(frame, columnas_de_modelo(modelo)))[:, 1]
    return calibrar_probabilidad(prob, getattr(modelo, 'calibracion_portable_', None))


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


def evaluar_revision(y, prob, fraccion=.20):
    """Compara precisión y sensibilidad con el mismo número de alertas."""
    n = max(1, int(len(y) * fraccion))
    orden = np.argsort(-prob, kind='stable')
    positivos = int(np.asarray(y)[orden[:n]].sum())
    return {'alertas': n, 'precision': positivos / n, 'recall': positivos / int(np.sum(y))}


def escenarios_retencion(y, prob, prob_validacion):
    """Fija reglas en septiembre y mide volumen y tasa en octubre."""
    resultado = []
    cortes = [(1., None)]
    cortes.extend((q, float(np.quantile(prob_validacion, q))) for q in (.40, .55, .70, .85, .95))
    for objetivo, umbral in cortes:
        retenidos = y if umbral is None else y[prob < umbral]
        resultado.append({
            'referencia': objetivo, 'umbral': umbral, 'creditos': len(retenidos),
            'universo': len(y), 'retencion': len(retenidos) / len(y), 'incumplimientos': int(retenidos.sum()),
            'tasa': float(retenidos.mean()) if len(retenidos) else None,
        })
    return resultado


def medir_mejora(y, prob):
    revision = evaluar_revision(y, prob)
    return {'ap': float(average_precision_score(y, prob)), 'brier': float(brier_score_loss(y, prob)),
            'precision_20': revision['precision'], 'sensibilidad_20': revision['recall']}


def entrenar_variante(agosto, septiembre, progreso):
    """Elige por AP en una quincena y valida la promoción en otra semana."""
    seleccion = septiembre.loc[septiembre.FECHA.lt('2018-09-16')]
    calibracion = septiembre.loc[septiembre.FECHA.ge('2018-09-16') & septiembre.FECHA.lt('2018-09-25')]
    control = septiembre.loc[septiembre.FECHA.ge('2018-09-25')]
    ajuste = pd.concat([agosto, seleccion], ignore_index=True)
    configuraciones = {
        'original': dict(learning_rate=.07, max_iter=140, max_leaf_nodes=15, min_samples_leaf=100),
        'regularizado': dict(learning_rate=.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=220,
                             l2_regularization=2),
        'profundidad limitada': dict(learning_rate=.045, max_iter=230, max_depth=4, max_leaf_nodes=31,
                                    min_samples_leaf=100, l2_regularization=2),
        'flexible': dict(learning_rate=.05, max_iter=230, max_leaf_nodes=31, min_samples_leaf=150,
                         l2_regularization=3, max_features=.85),
    }
    variantes = {}
    resultados = {}
    x_busqueda = entradas_modelo(agosto, COLUMNAS_CON_CUENTAS)
    for grupo, columnas in [('siete campos', COLUMNAS_AMPLIADAS), ('con cuentas primarias', COLUMNAS_CON_CUENTAS)]:
        for nombre, config in configuraciones.items():
            clave = f'{grupo} · {nombre}'
            progreso(f'Búsqueda temporal: {clave}')
            estimador = HistGradientBoostingClassifier(**config, early_stopping=False, random_state=42)
            modelo = pipeline_clasificador(estimador, columnas)
            modelo.fit(x_busqueda, agosto[TARGET])
            variantes[clave] = modelo
            resultados[clave] = medir_mejora(seleccion[TARGET], predecir(modelo, seleccion))

    mejor = max(resultados, key=lambda k: (resultados[k]['ap'], resultados[k]['precision_20'], -resultados[k]['brier']))
    ganador = variantes[mejor]
    base = candidatos()[REFERENCIA_MEJORA]
    x_ajuste = entradas_modelo(ajuste, COLUMNAS_CON_CUENTAS)
    ganador.fit(x_ajuste, ajuste[TARGET])
    base.fit(x_ajuste, ajuste[TARGET])

    # Ajustar la calibración con predicciones posteriores al entrenamiento del clasificador.
    prob_cal = predecir(ganador, calibracion)
    sigmoide = LogisticRegression(C=100).fit(logits_probabilidad(prob_cal).reshape(-1, 1), calibracion[TARGET])
    parametros_cal = {'pendiente': float(sigmoide.coef_[0, 0]), 'intercepto': float(sigmoide.intercept_[0])}
    y = control[TARGET]
    prob_base, prob = predecir(base, control), predecir(ganador, control)
    m_base, m_cruda = medir_mejora(y, prob_base), medir_mejora(y, prob)
    prob_calibrada = calibrar_probabilidad(prob, parametros_cal)
    m_calibrada = medir_mejora(y, prob_calibrada)
    calibrado = parametros_cal['pendiente'] > 0 and m_calibrada['brier'] < m_cruda['brier']
    if calibrado:
        ganador.calibracion_portable_ = parametros_cal
        prob = prob_calibrada
    m_final = m_calibrada if calibrado else m_cruda
    promover = (m_final['precision_20'] >= m_base['precision_20']
                and m_final['brier'] <= m_base['brier']
                and (m_final['precision_20'] > m_base['precision_20'] or m_final['brier'] < m_base['brier']))
    detalle = {
        'elegido': mejor, 'promovido': promover, 'calibrado': calibrado, 'busqueda': resultados,
        'control': {'Referencia de siete campos': m_base, 'Candidato sin calibración': m_cruda,
                    'Candidato con calibración': m_calibrada},
        'umbral': elegir_umbral(y, prob),
        'muestras': {'seleccion': len(seleccion), 'calibracion': len(calibracion), 'control': len(control)},
    }
    return ganador, detalle, prob


NOMBRE_INTEGRAL = 'Gradient Boosting · vehículo y buró'
VEHICULO = COLUMNAS_CON_CUENTAS + [COSTO, 'DIFERENCIA_LTV', 'DIFERENCIA_MONTO']
DEUDA = [ACTIVAS, NUEVAS, CUOTA, LIMITE, 'CUOTA_RELATIVA', 'ACTIVAS_RELATIVAS']
MARCAS = [f'FAB_{codigo}' for codigo in CODIGOS_FABRICANTE]


def entrenar_integral(agosto, septiembre, anterior, progreso):
    """Dos cortes de búsqueda, uno de calibración y otro de control. Octubre se reserva."""
    quincena = septiembre[septiembre.FECHA.lt('2018-09-16')]
    ajuste = pd.concat([agosto, quincena], ignore_index=True)
    cal = septiembre[septiembre.FECHA.between('2018-09-16', '2018-09-24')]
    control = septiembre[septiembre.FECHA.ge('2018-09-25')]
    variables = {'vehículo': VEHICULO, 'vehículo y deuda': VEHICULO + DEUDA,
                 'vehículo y fabricante': VEHICULO + MARCAS,
                 'vehículo, deuda y fabricante': VEHICULO + DEUDA + MARCAS}
    opciones = {'compacto': (130, 9, 150, .065, 3), 'regularizado': (210, 15, 160, .045, 7),
                'interacciones': (165, 25, 100, .045, 12), 'gradual': (300, 12, 100, .035, 5)}

    def crear(grupo, variante):
        pasos, hojas, minimo, tasa, penalidad = opciones[variante]
        return pipeline_clasificador(HistGradientBoostingClassifier(
            max_iter=pasos, max_leaf_nodes=hojas, min_samples_leaf=minimo, learning_rate=tasa,
            l2_regularization=penalidad, early_stopping=False, random_state=42,
        ), variables[grupo])

    x = entradas_modelo(ajuste, VEHICULO + DEUDA + MARCAS)
    resultados = {}
    for inicio, fin in [('2018-09-01', '2018-09-08'), ('2018-09-08', '2018-09-16')]:
        antes = ajuste.FECHA.lt(inicio)
        despues = ~antes & ajuste.FECHA.lt(fin)
        for grupo in variables:
            for variante in opciones:
                clave = f'{grupo} · {variante}'
                modelo = crear(grupo, variante)
                modelo.fit(x.loc[antes], ajuste.loc[antes, TARGET])
                pred = modelo.predict_proba(x.loc[despues])[:, 1]
                m = medir_mejora(ajuste.loc[despues, TARGET], pred)
                resultados.setdefault(clave, []).append(m)
                progreso(f'{inicio} | {clave} | Brier {m["brier"]:.6f} | P20 {m["precision_20"]:.4f}')

    def orden(clave):
        return tuple(np.mean([m[k] for m in resultados[clave]]) * signo
                     for k, signo in [('brier', 1), ('ap', -1), ('precision_20', -1)])
    elegido = min(resultados, key=orden)
    modelo = crear(*elegido.split(' · '))
    modelo.fit(x, ajuste[TARGET])
    pc = predecir(modelo, cal)
    sig = LogisticRegression(C=100).fit(logits_probabilidad(pc).reshape(-1, 1), cal[TARGET])
    parametros = {'pendiente': float(sig.coef_[0, 0]), 'intercepto': float(sig.intercept_[0])}
    cruda = predecir(modelo, control)
    calibrada = calibrar_probabilidad(cruda, parametros)
    y = control[TARGET]
    base = medir_mejora(y, predecir(anterior, control))
    mc, ms = medir_mejora(y, cruda), medir_mejora(y, calibrada)
    usar = parametros['pendiente'] > 0 and ms['brier'] < mc['brier']
    if usar:
        modelo.calibracion_portable_ = parametros
    prob = calibrada if usar else cruda
    final = ms if usar else mc
    promover = final['brier'] < base['brier'] and final['precision_20'] >= base['precision_20']
    detalle = dict(elegido=elegido, busqueda=resultados, calibrado=usar, promovido=promover,
                   control={'anterior': base, 'cruda': mc, 'sigmoide': ms}, umbral=elegir_umbral(y, prob))
    progreso(str({k: v for k, v in detalle.items() if k != 'busqueda'}))
    return modelo, detalle, prob


def comparar(train, progreso=print):
    agosto, septiembre, octubre = dividir_por_mes(train)
    candidato, mejora, puntuaciones_control = entrenar_variante(agosto, septiembre, progreso)
    integral, validacion_integral, p_control = entrenar_integral(agosto, septiembre, candidato, progreso)
    desarrollo = pd.concat([agosto, septiembre], ignore_index=True)
    columnas = [*COLUMNAS_BASE, *COLUMNAS_AMPLIADAS]
    x_agosto = entradas_modelo(agosto, columnas)
    modelos = candidatos()
    validacion, scores_validacion = {}, {}
    for nombre, modelo in modelos.items():
        progreso(f'Validación: {nombre}')
        modelo.fit(x_agosto, agosto[TARGET])
        prob = predecir(modelo, septiembre)
        scores_validacion[nombre] = prob
        validacion[nombre] = evaluar(septiembre[TARGET], prob, elegir_umbral(septiembre[TARGET], prob))

    elegido = min(validacion, key=lambda nombre: validacion[nombre]['brier'])
    retrospectiva, probabilidades = {}, {}
    x_desarrollo = entradas_modelo(desarrollo, columnas)
    for nombre, modelo in modelos.items():
        progreso(f'Evaluación retrospectiva: {nombre}')
        modelo.fit(x_desarrollo, desarrollo[TARGET])
        prob = predecir(modelo, octubre)
        probabilidades[nombre] = prob
        retrospectiva[nombre] = evaluar(octubre[TARGET], prob, validacion[nombre]['umbral'])

    modelos[NOMBRE_MEJORA] = candidato
    scores_validacion[NOMBRE_MEJORA] = puntuaciones_control
    probabilidades[NOMBRE_MEJORA] = predecir(candidato, octubre)
    retrospectiva[NOMBRE_MEJORA] = evaluar(octubre[TARGET], probabilidades[NOMBRE_MEJORA], mejora['umbral'])
    if mejora['promovido']:
        elegido = NOMBRE_MEJORA

    modelos[NOMBRE_INTEGRAL] = integral
    scores_validacion[NOMBRE_INTEGRAL] = p_control
    probabilidades[NOMBRE_INTEGRAL] = predecir(integral, octubre)
    retrospectiva[NOMBRE_INTEGRAL] = evaluar(octubre[TARGET], probabilidades[NOMBRE_INTEGRAL],
                                             validacion_integral['umbral'])
    if validacion_integral['promovido'] and mejora['promovido']:
        elegido = NOMBRE_INTEGRAL

    p_base = np.full(len(octubre), desarrollo[TARGET].mean())
    referencia = evaluar(octubre[TARGET], p_base, .5)
    calibracion = pd.DataFrame({'estimada': probabilidades[elegido], 'observada': octubre[TARGET].to_numpy()})
    calibracion['tramo'] = pd.qcut(calibracion.estimada, 10, duplicates='drop')
    tramos = calibracion.groupby('tramo', observed=True).agg(
        n=('observada', 'size'), predicha=('estimada', 'mean'), real=('observada', 'mean'),
        desde=('estimada', 'min'), hasta=('estimada', 'max'),
    ).reset_index(drop=True)
    usadas = columnas_de_modelo(modelos[elegido])
    ajuste_final = desarrollo.loc[desarrollo.FECHA.lt('2018-09-16')] if elegido in (NOMBRE_MEJORA, NOMBRE_INTEGRAL) else desarrollo
    x_final = entradas_modelo(ajuste_final, usadas)
    informe = {
        'elegido': elegido, 'version_sklearn': sklearn.__version__, 'septiembre': validacion,
        'octubre_retrospectivo': retrospectiva, 'octubre_referencia_tasa_fija': referencia,
        'muestras': {'agosto': len(agosto), 'septiembre': len(septiembre), 'octubre': len(octubre)},
        'calibracion_octubre': tramos.to_dict('records'),
        'rangos': {c: [float(x_final[c].min()), float(x_final[c].max())]
                   for c in [*NUMERICAS, *(campo for campo in ENTRADAS_AMPLIADAS if campo in usadas)]},
        'revision_20_octubre': {nombre: evaluar_revision(octubre[TARGET], prob)
                                for nombre, prob in probabilidades.items()},
        'escenarios_octubre': escenarios_retencion(octubre[TARGET].to_numpy(), probabilidades[elegido],
                                                   scores_validacion[elegido]),
        'mejora_temporal': mejora, 'validacion_integral': validacion_integral,
    }
    if elegido == NOMBRE_MEJORA:
        informe['protocolo_activo'] = (
            'Se eligieron variables e hiperparámetros con la primera mitad de septiembre. '
            'El clasificador se reajustó con datos hasta el 15 de septiembre. '
            'Se probó la calibración del 16 al 24 de septiembre y se validó la decisión '
            'del 25 al 30. Las métricas de octubre son retrospectivas y se calcularon tras fijar la variante.'
        )
        informe['referencia_activa'] = REFERENCIA_MEJORA
    if elegido == NOMBRE_INTEGRAL:
        informe['protocolo_activo'] = (
            'Se compararon 16 variantes con dos ventanas consecutivas de septiembre de 2018 por error Brier. '
            'Entrenamiento hasta el 15, ajuste de calibración del 16 al 24 y control del 25 al 30. '
            'Se exige menor Brier y mantener o mejorar la precisión del 20 % de mayor riesgo. '
            'Octubre se utilizó para la comparación retrospectiva.')
        informe['referencia_activa'] = NOMBRE_MEJORA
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
