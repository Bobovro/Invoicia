"""Comparación temporal de pesos, historial de proveedor y cortes de alerta."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from .busqueda import ORIGINALES, crear, guardar, particion
from .comparacion import evaluar, evaluar_revision, escenarios_retencion
from .datos import ROOT, TARGET, cargar_datos, estado_buro
from .modelo_portable import huella, predecir_portable
from .exportacion_avanzada import empaquetar
from .avanzado import deciles, leer
from .variables_avanzadas import EXTRAS

DESTINO = ROOT / 'artifacts' / 'final'
CONFIG = Path(__file__).with_name('parametros_v6.json')
CORTE_BASE = 0.19661660398558944
MINIMO = 30
BASE = 'Ensamble de 20 campos'
NOMBRE = 'Ensamble con proveedor'
# Peso de la clase positiva y tamaño equivalente de la media de referencia.
PLAN = {BASE: (1., None), 'Estándar': (1.,100), 'Menor suavizado': (1.,35),
        'Peso 1,5': (1.5,100), 'Peso 2': (2.,100), 'Peso 1,5 con menor suavizado': (1.5,35)}


def mapa_proveedores(ids, y, suavizado):
    datos = pd.DataFrame({'grupo':np.asarray(ids), 'mora':np.asarray(y)})
    tasas = datos.groupby('grupo').mora.agg(['size','sum'])
    tasas = tasas[tasas['size'] >= MINIMO]
    media = float(np.mean(y))
    valor = (tasas['sum'] + media * suavizado) / (tasas['size'] + suavizado)
    return dict(media=media, tasas={str(k):float(v) for k,v in valor.items()},
                minimo=MINIMO, suavizado=suavizado)


def ajustar_proveedores(ids, y, suavizado):
    from .variables_avanzadas import aplicar_sucursal
    salida = np.empty(len(y))
    for otros, bloque in KFold(5, shuffle=True, random_state=42).split(ids):
        mapa = mapa_proveedores(ids.iloc[otros], y[otros], suavizado)
        salida[bloque] = aplicar_sucursal(ids.iloc[bloque], mapa)
    return salida, mapa_proveedores(ids, y, suavizado)


def ajustar():
    from .variables_avanzadas import aplicar_sucursal
    d, _ = cargar_datos()
    a = d[d.FECHA < '2018-09-16']
    b = d[d.FECHA >= '2018-09-16']
    xa, ya, xb, yb, suc = particion(d, '2018-09-16')
    parametros = leer(CONFIG)
    pred = {}
    for i, (nombre,(peso,suavizado)) in enumerate(PLAN.items()):
        u,v = xa.copy(),xb.copy()
        mapa = None
        if suavizado:
            u['TASA_PROVEEDOR'], mapa = ajustar_proveedores(a.SUPPLIER_ID,ya,suavizado)
            v['TASA_PROVEEDOR'] = aplicar_sucursal(b.SUPPLIER_ID,mapa)
        componentes, salidas = [], []
        for fam,config in parametros.items():
            modelo = crear(fam,config)
            kwargs = {} if peso == 1 else {'sample_weight':np.where(ya==1,peso,1.)}
            modelo.fit(u,ya,**kwargs)
            p = modelo.predict_proba(v)[:,1].astype(float)
            # Invertir el cambio de odds introducido al ponderar los positivos.
            salidas.append(p / (p + peso * (1-p)))
            componentes.append((fam,modelo,list(u.columns)))
        pred[nombre] = np.mean(salidas,axis=0)
        paquete = empaquetar(componentes, 'Ensamble', suc, None, ORIGINALES)
        paquete.update(proveedores=mapa, peso_positivo=peso)
        guardar(DESTINO/f'candidato_{i}.json',paquete)
        print(nombre, 'completado', flush=True)
    np.savez_compressed(DESTINO/'predicciones.npz', **pred)
    guardar(DESTINO/'ajuste.json', dict(train=huella(ROOT/'train.csv'),config=huella(CONFIG),
            plan={k:list(v) for k,v in PLAN.items()}, n=len(ya),
            paquetes=[huella(DESTINO/f'candidato_{i}.json') for i in range(len(PLAN))],
            predicciones=huella(DESTINO/'predicciones.npz')))


def entrenar():
    with threadpool_limits(limits=3,user_api='openmp'),threadpool_limits(limits=1,user_api='blas'):
        ajustar()

def candidatos_corte(y, p):
    """Métricas de cada corte posible sin partir empates."""
    orden = np.argsort(-p, kind='stable')
    idx = np.r_[np.flatnonzero(np.diff(p[orden])), len(y)-1]
    tp = y[orden].cumsum()[idx]
    n = idx + 1
    return pd.DataFrame(dict(umbral=p[orden[idx]], recall=tp/y.sum(), precision=tp/n,
        accuracy=(len(y)-y.sum()-n+2*tp)/len(y), f1=2*tp/(y.sum()+n), tasa_alertas=n/len(y)))


def seleccionar(y, pred):
    """Únicamente recibe control de septiembre. Maximiza la menor de cuatro mejoras."""
    base = evaluar(y, pred[BASE], CORTE_BASE)
    revision = evaluar_revision(y, pred[BASE])
    campos = ['recall','precision','accuracy','f1']
    resultados = {}
    for nombre,p in pred.items():
        t = candidatos_corte(y,p)
        delta = t[campos] - pd.Series({k:base[k] for k in campos})
        balance = delta.min(axis=1)
        corte = CORTE_BASE if nombre==BASE else float(t.loc[balance.idxmax(),'umbral'])
        control = evaluar(y,p,corte)
        control['precision20'] = evaluar_revision(y,p)['precision']
        control['mejora_minima'] = min(control[k]-base[k] for k in campos)
        resultados[nombre] = control
    aptos = [n for n,r in resultados.items() if r['brier'] < base['brier']
             and r['roc_auc'] >= base['roc_auc'] and r['ap'] >= base['ap']
             and r['precision20'] >= revision['precision'] and r['mejora_minima']>=0]
    elegido = min(aptos, key=lambda n:resultados[n]['brier']) if aptos else BASE
    tabla = candidatos_corte(y,pred[elegido])
    alternativas = {str(obj):float(tabla.loc[tabla.recall>=obj,'umbral'].max()) for obj in (.70,.75)}
    return elegido, resultados, alternativas


def revisar():
    import sklearn
    meta = leer(DESTINO/'ajuste.json')
    if (meta['train']!=huella(ROOT/'train.csv') or meta['config']!=huella(CONFIG)
        or meta['plan']!={k:list(v) for k,v in PLAN.items()}
        or meta['predicciones']!=huella(DESTINO/'predicciones.npz')):
        raise ValueError('Repite el entrenamiento completo para estas fuentes.')
    train,_ = cargar_datos()
    b = train[train.FECHA >= '2018-09-16']
    control = b.FECHA.between('2018-09-25','2018-09-30').to_numpy()
    anterior = b.FECHA.lt('2018-09-25').to_numpy()
    octu = b.MES.eq('2018-10').to_numpy()
    y = b[TARGET].to_numpy()
    with np.load(DESTINO/'predicciones.npz') as archivo:
        pred = {k:archivo[k] for k in PLAN}
    ganador, medidas, alternativas = seleccionar(y[control],{k:v[control] for k,v in pred.items()})
    corte = medidas[ganador]['umbral']
    estudio = dict(ganador=ganador,control=medidas,cortes=alternativas, comparacion_previa={
        k:evaluar(y[anterior],p[anterior],medidas[k]['umbral']) for k,p in pred.items()})
    guardar(DESTINO/'seleccion.json',estudio)
    print('Selección de septiembre', ganador, medidas[ganador],flush=True)
    if ganador==BASE:
        raise ValueError('Ninguna alternativa cumplió todos los criterios. Se conserva el modelo activo.')
    i = list(PLAN).index(ganador)
    ruta = DESTINO/f'candidato_{i}.json'
    if huella(ruta)!=meta['paquetes'][i]:
        raise ValueError('Parámetros alterados desde el ajuste.')
    modelo = leer(ruta)
    real = y[octu]
    p = pred[ganador][octu]
    prev = pred[BASE][octu]
    evaluaciones = {BASE:evaluar(real,prev,CORTE_BASE), NOMBRE:evaluar(real,p,corte)}
    opciones = {k:evaluar(real,p,v) for k,v in alternativas.items()}
    revision = {BASE:evaluar_revision(real,prev), NOMBRE:evaluar_revision(real,p)}
    print('Octubre', evaluaciones, revision, opciones,flush=True)
    octubre = b.loc[octu]
    np.testing.assert_allclose(predecir_portable(modelo,octubre),p,atol=2e-6,rtol=0)
    grupos = estado_buro(octubre.PERFORM_CNS_SCORE)
    por_historial = {}
    for grupo in grupos.unique():
        mask = grupos.eq(grupo).to_numpy()
        por_historial[grupo]=dict(n=int(mask.sum()),**evaluar(real[mask],p[mask],corte))
    from .datos import ENTRADAS_AMPLIADAS, HISTORIAL_MESES, convertir_a_meses
    from .variables_avanzadas import EDAD_CUENTAS, SUCURSAL
    ajuste = train[train.FECHA < '2018-09-16'].copy()
    for destino,origen in [(EDAD_CUENTAS,'AVERAGE_ACCT_AGE'),(HISTORIAL_MESES,'CREDIT_HISTORY_LENGTH')]:
        ajuste[destino] = convertir_a_meses(ajuste[origen])
    campos = ['LTV','PERFORM_CNS_SCORE','DELINQUENT_ACCTS_IN_LAST_SIX_MONTHS',
              *ENTRADAS_AMPLIADAS, *EXTRAS]
    rangos = {c:[float(ajuste[c].min()),float(ajuste[c].max())] for c in campos
              if c not in (SUCURSAL,'SUPPLIER_ID','MANUFACTURER_ID')}
    guardar(DESTINO/'modelo_comparacion.json', modelo)
    informe = dict(elegido=NOMBRE, referencia_activa=BASE,estudio_final=estudio,version_sklearn=sklearn.__version__,
        train_sha256=meta['train'],modelo_sha256=huella(DESTINO/'modelo_comparacion.json'),
        rangos=rangos, octubre_retrospectivo=evaluaciones, alternativas_octubre=opciones,
        revision_20_octubre=revision, por_historial=por_historial, calibracion_octubre=deciles(real,p),
        escenarios_octubre=escenarios_retencion(real,p,pred[ganador][control]),
        protocolo_activo='Ajuste hasta el 15 de septiembre de 2018. Se compararon seis variantes del 25 al 30 de septiembre. '
        'Se eligió el menor Brier entre las que mantuvieron o mejoraron las métricas de referencia. '
        'Octubre es una evaluación retrospectiva de créditos desembolsados. Noviembre carece de etiquetas.')
    guardar(DESTINO/'evaluacion_comparacion.json', informe)
    guardar(DESTINO/'verificacion.json',dict(modelo=informe['modelo_sha256'],
        informe=huella(DESTINO/'evaluacion_comparacion.json'),registros=len(p),tolerancia=2e-6))
    return informe
