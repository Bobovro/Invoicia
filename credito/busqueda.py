"""Optimización temporal del riesgo de primera cuota. Octubre queda fuera de la búsqueda."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from threadpoolctl import threadpool_limits

from .comparacion import VEHICULO, DEUDA, MARCAS
from .datos import ROOT, TARGET, cargar_datos
from .variables_avanzadas import SUCURSAL, aplicar_sucursal, matriz, preparar_sucursal

ORIGINALES = VEHICULO + DEUDA + MARCAS
CARPETA = ROOT / 'artifacts' / 'avanzado'
FAMILIAS = ('LightGBM', 'CatBoost', 'XGBoost', 'HistGradientBoosting')


def guardar(ruta, obj):
    ruta = Path(ruta)
    ruta.parent.mkdir(exist_ok=True, parents=True)
    tmp = ruta.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf8')
    tmp.replace(ruta)


def particion(d, fin):
    a, b = d[d.FECHA < fin], d[d.FECHA >= fin]
    xa, xb = matriz(a, ORIGINALES), matriz(b, ORIGINALES)
    ya, yb = a[TARGET].to_numpy(), b[TARGET].to_numpy()
    xa['TASA_SUCURSAL'], mapa = preparar_sucursal(a[SUCURSAL], ya)
    xb['TASA_SUCURSAL'] = aplicar_sucursal(b[SUCURSAL], mapa)
    if not (np.isfinite(xa.to_numpy()).all() and np.isfinite(xb.to_numpy()).all()):
        raise ValueError('Faltan valores. Revisar datos antes de entrenar.')
    return xa, ya, xb, yb, mapa


def crear(familia, p):
    n, depth, tasa, l2, cols = (p[k] for k in ('arboles','profundidad','tasa','l2','columnas'))
    if familia == 'CatBoost':
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=n, depth=depth, learning_rate=tasa, l2_leaf_reg=l2,
            rsm=cols, random_strength=p['ruido'], verbose=False, thread_count=3, random_seed=42,
            allow_writing_files=False, border_count=128)
    if familia == 'LightGBM':
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=n, learning_rate=tasa, max_depth=depth,
            num_leaves=min(2**depth,p['hojas']), min_child_samples=p['minimo'],
            colsample_bytree=cols, reg_lambda=l2, n_jobs=3, random_state=42,
            verbosity=-1, deterministic=True, force_col_wise=True)
    if familia == 'XGBoost':
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=n, max_depth=depth, learning_rate=tasa, reg_lambda=l2,
            min_child_weight=p['minimo']/6, colsample_bytree=cols, subsample=p['muestra'],
            tree_method='hist', n_jobs=3, random_state=42)
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=n, max_depth=depth, learning_rate=tasa,
        max_leaf_nodes=p['hojas'], l2_regularization=l2, min_samples_leaf=p['minimo'],
        max_features=cols, early_stopping=False, random_state=42)


def parametros(t, familia):
    p = dict(arboles=t.suggest_int('arboles',80,280,step=20),
             profundidad=t.suggest_int('profundidad',3,8),
             tasa=t.suggest_float('tasa',.024,.105,log=True),
             l2=t.suggest_float('l2',1.,40.,log=True),
             columnas=t.suggest_float('columnas',.54,1.))
    if familia == 'CatBoost':
        p['ruido'] = t.suggest_float('ruido',.1,3.)
    else:
        p['minimo'] = t.suggest_int('minimo',40,400,step=20)
        if familia == 'XGBoost':
            p['muestra'] = t.suggest_float('muestra',.66,1.)
        else:
            p['hojas'] = t.suggest_int('hojas',8,40,step=4)
    return p


def medir(y, p):
    n = int(len(y)*.20)
    return dict(auc=float(roc_auc_score(y,p)), ap=float(average_precision_score(y,p)),
                brier=float(brier_score_loss(y,p)), precision20=float(y[np.argsort(-p,kind='stable')[:n]].mean()))


def valor(m):
    # Escala de comparación fija. La tasa base es común para cada ventana.
    return m['auc'] + m['ap'] - 4*m['brier']


def buscar(familia, n=25):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    d = cargar_datos()[0]
    d = d.loc[d.FECHA.lt('2018-09-16')].copy()
    xa, ya, xb, yb, _ = particion(d[d.FECHA.lt('2018-09-08')], '2018-09-01')
    ruta = CARPETA / (familia+'.json')
    filas = []
    def objetivo(t):
        p = parametros(t, familia)
        modelo = crear(familia,p).fit(xa,ya)
        m = medir(yb,modelo.predict_proba(xb)[:,1])
        filas.append(dict(numero=t.number, config=p, ventana1=m))
        guardar(ruta,filas)
        print(f'{familia} {t.number+1}/{n} {m}',flush=True)
        return valor(m)
    with threadpool_limits(limits=3, user_api='openmp'), threadpool_limits(limits=1, user_api='blas'):
        estudio = optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=42))
        estudio.optimize(objetivo,n_trials=n)
        xa, ya, xb, yb, _ = particion(d,'2018-09-08')
        for fila in sorted(filas, key=lambda f: -valor(f['ventana1']))[:4]:
            modelo = crear(familia,fila['config']).fit(xa,ya)
            fila['ventana2'] = medir(yb, modelo.predict_proba(xb)[:,1])
            fila['valor_medio'] = (valor(fila['ventana1']) + valor(fila['ventana2']))/2
        guardar(ruta,filas)
    return familia


if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=4) as pool:
        print(list(pool.map(buscar,FAMILIAS)))
