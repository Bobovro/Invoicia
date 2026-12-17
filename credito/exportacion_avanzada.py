"""Exportación de árboles numéricos para NumPy y el navegador, sin pickle."""
import json
from pathlib import Path
import tempfile
import numpy as np
from .modelo_portable import _arbol_boosting


def lgb_arbol(raiz):
    t = {k:[] for k in ['izquierda','derecha','variable','umbral','valor']}
    def añadir(n):
        i = len(t['valor'])
        for k,v in t.items():
            v.append(-1 if k in ('izquierda','derecha') else 0)
        if 'leaf_value' in n:
            t['valor'][i] = n['leaf_value']
        else:
            if n['decision_type'] != '<=':
                raise ValueError('División categórica inesperada')
            t['variable'][i] = n['split_feature']
            t['umbral'][i] = n['threshold']
            t['izquierda'][i] = añadir(n['left_child'])
            t['derecha'][i] = añadir(n['right_child'])
        return i
    añadir(raiz)
    return t


def componente(familia, m):
    if familia == 'HistGradientBoosting':
        return dict(base=float(m._baseline_prediction.item()),
                    arboles=[_arbol_boosting(p[0]) for p in m._predictors])
    if familia == 'LightGBM':
        return dict(base=0.,arboles=[lgb_arbol(a['tree_structure']) for a in m.booster_.dump_model()['tree_info']])
    if familia == 'XGBoost':
        obj = json.loads(m.get_booster().save_raw(raw_format='json').decode('utf8'))['learner']
        base = float(obj['learner_model_param']['base_score'].strip('[]'))
        arboles = []
        for a in obj['gradient_booster']['model']['trees']:
            # XGBoost usa < en float32, convertir al flotante inmediatamente inferior para <=.
            split = np.asarray(a['split_conditions'],dtype='float32')
            arboles.append(dict(izquierda=a['left_children'],derecha=a['right_children'],
                variable=a['split_indices'],umbral=np.nextafter(split,np.float32(-np.inf)).tolist(),
                valor=split.tolist()))
        return dict(base=float(np.log(base/(1-base))),arboles=arboles)
    if familia != 'CatBoost':
        raise ValueError(familia)
    with tempfile.TemporaryDirectory() as tmp:
        ruta = Path(tmp)/'modelo.json'
        m.save_model(str(ruta),format='json')
        obj = json.loads(ruta.read_text(encoding='utf8'))
    escala, bias = obj['scale_and_bias']
    arboles = []
    for a in obj['oblivious_trees']:
        divisiones = a['splits'] or []
        arboles.append(dict(variable=[s['float_feature_index'] for s in divisiones],
                            umbral=[float(np.float32(s['border'])) for s in divisiones],
                            valor=[escala*v for v in a['leaf_values']]))
    return dict(base=bias[0],simetricos=arboles)


def empaquetar(modelos, ganador, mapa, escala, originales):
    columnas = modelos[0][2]
    assert all(cols == columnas for _,_,cols in modelos)
    return dict(tipo='BoostingAvanzado',nombre=ganador,columnas=columnas,originales=originales,
                sucursales=mapa if 'TASA_SUCURSAL' in columnas else None, calibracion=escala,
                especialistas=ganador == 'Especialistas',
                componentes=[dict(familia=f,**componente(f,m)) for f,m,_ in modelos])
