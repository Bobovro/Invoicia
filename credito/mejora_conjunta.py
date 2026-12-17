"""Reentrenamiento local con restricciones de rendimiento simultáneas.

Desde la raíz: python -m credito.mejora_conjunta
Los modelos y las predicciones de este ensayo quedan fuera del sitio publicado.
"""
import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from .ajuste_final import CONFIG, candidatos_corte
from .avanzado import leer
from .busqueda import crear, guardar, ORIGINALES
from .datos import ROOT, TARGET, cargar_datos
from .estabilidad import preparar, medidas, intervalo_diario, REF
from .exportacion_avanzada import empaquetar
from .modelo_portable import huella, predecir_portable
from .perfil_proveedor import perfil, contrastes

RUTA = ROOT/'artifacts'/'mejora_conjunta'
SALIDA = ROOT/'outputs'/'mejora_conjunta'
# Los coeficientes de regularización son fijos. No se aprende del período de prueba.
PLAN = {'Contexto':(False,42), 'Perfil':(True,73), 'Perfil regularizado':(True,314)}
CAMPOS = ['accuracy','precision','recall','f1']
ORDEN = ['roc_auc','ap','precision20']


def mapa_contexto(d, y):
    """Resumir cada proveedor respecto al riesgo habitual de sus sucursales."""
    tabla = pd.DataFrame({'s':d.BRANCH_ID.to_numpy(),'p':d.SUPPLIER_ID.to_numpy(),
                          'y':np.asarray(y)})
    media = float(np.mean(y))
    g = tabla.groupby('s').y.agg(['size','sum'])
    tasa = (g['sum'] + 120*media)/(g['size']+120)
    tabla['esperada'] = tabla.s.map(tasa)
    grupos = tabla.groupby('p').agg(n=('y','size'),suma=('y','sum'),base=('esperada','mean'))
    grupos = grupos.loc[grupos.n>=30]
    return {'media':media, 'sucursal':{str(k):float(v) for k,v in tasa.items()},
            'proveedor':{str(k):[float(r.suma),float(r.n),float(r.base)] for k,r in grupos.iterrows()}}


def contexto(d, mapa):
    s = d.BRANCH_ID.astype(int).astype(str).map(mapa['sucursal']).fillna(mapa['media'])
    tabla = pd.DataFrame.from_dict(mapa['proveedor'],orient='index',columns=['suma','n','base'])
    q = tabla.reindex(d.SUPPLIER_ID.astype(int).astype(str))
    q.index = d.index
    n = q.n.fillna(0)
    diferencia = (q.suma-q.n*q.base).fillna(0)
    return pd.DataFrame({'RIESGO_AGRUPADO':s+diferencia/(n+50),
                         'DESVIO_PROVEEDOR':diferencia/(n+100),
                         'SOPORTE_PROVEEDOR':n/(n+50)},index=d.index).astype('float32')


def contexto_excluido(d,y):
    """Tanto la referencia de la sucursal como la del proveedor excluyen el pliegue."""
    partes = []
    for a,b in KFold(5,shuffle=True,random_state=42).split(d):
        partes.append(contexto(d.iloc[b],mapa_contexto(d.iloc[a],y[a])))
    return pd.concat(partes).reindex(d.index),mapa_contexto(d,y)


def ajustar():
    train,_ = cargar_datos()
    a,b,xa,xb,ya,_,suc,prov = preparar(train,'2018-09-16')
    extras, mapa = contexto_excluido(a,ya)
    precios = perfil(a)
    parametros = leer(CONFIG)
    pred, archivos = {},{}
    for i,(nombre,(usa_perfil,semilla)) in enumerate(PLAN.items()):
        u,v = xa.copy(),xb.copy()
        if usa_perfil:
            u,v = contrastes(u,a,precios),contrastes(v,b,precios)
        u,v = u.join(extras),v.join(contexto(b,mapa))
        assert u.index.equals(a.index) and v.index.equals(b.index) and u.columns.equals(v.columns)
        assert np.isfinite(u.values).all() and np.isfinite(v.values).all()
        miembros, salidas = [], []
        for familia,base in parametros.items():
            cfg = dict(base)
            if semilla==314:
                cfg.update(l2=base['l2']*1.6,arboles=round(base['arboles']*1.2),
                           tasa=base['tasa']*.82,columnas=.76)
            m = crear(familia,cfg)
            m.set_params(**({'random_seed':semilla} if familia=='CatBoost' else {'random_state':semilla}))
            m.fit(u,ya)
            salidas.append(m.predict_proba(v)[:,1].astype(float))
            miembros.append((familia,m,list(u)))
        pred[nombre] = np.mean(salidas,axis=0)
        paquete = empaquetar(miembros,nombre,suc,None,ORIGINALES)
        paquete.update(proveedores=prov,peso_positivo=1.,contexto_proveedor=mapa)
        if usa_perfil:
            paquete['perfil_proveedor'] = precios
        ruta = RUTA/f'variante_{i}.json'
        guardar(ruta,paquete)
        archivos[nombre] = huella(ruta)
        print(nombre, 'ajustado', flush=True)
    np.savez_compressed(RUTA/'predicciones.npz',**pred)
    guardar(RUTA/'ajuste.json',dict(train=huella(ROOT/'train.csv'),config=huella(CONFIG),
            predicciones=huella(RUTA/'predicciones.npz'),archivos=archivos))


def entrenar():
    with threadpool_limits(limits=3,user_api='openmp'),threadpool_limits(limits=1,user_api='blas'):
        ajustar()


def restricciones(y,base,candidato):
    """Revisar sin redondear. Brier se minimiza, los demás indicadores se maximizan."""
    fallos = [k for k in CAMPOS+ORDEN if candidato[k]<base[k]]
    if candidato['brier']>base['brier']:
        fallos.append('brier')
    if candidato['fp']>base['fp']:
        fallos.append('fp')
    if candidato['vp']<base['vp']:
        fallos.append('vp')
    if abs(candidato['media_predicha']-np.mean(y))>abs(base['media_predicha']-np.mean(y)):
        fallos.append('brecha_media')
    return fallos


def mejor_corte(y,p,primera,referencias):
    """Maximizar la peor ganancia en tasa de detección y especificidad en ambos períodos."""
    cortes = np.unique(p)
    ganancias = []
    for ix,r in zip((primera,~primera),referencias):
        t = candidatos_corte(y[ix],p[ix]).iloc[::-1]
        posicion = np.searchsorted(t.umbral.to_numpy(),cortes,side='left')
        positivos = int(y[ix].sum())
        negativos = int(ix.sum())-positivos
        vp = np.rint(t.recall.to_numpy()*positivos)
        fp = np.rint(t.tasa_alertas.to_numpy()*ix.sum())-vp
        ganancias.extend([(np.r_[vp,0][posicion]-r['vp'])/positivos,
                          (r['fp']-np.r_[fp,0][posicion])/negativos])
    peor = np.min(ganancias,axis=0)
    # En empate, priorizar la mayor suma de ganancias.
    orden = np.lexsort((np.sum(ganancias,axis=0),peor))
    return float(cortes[orden[-1]]),float(peor[orden[-1]])


def mezclas():
    # Cuartos de peso entre el publicado y tres nuevos conjuntos de árboles.
    for i in range(5):
        for j in range(5-i):
            for k in range(5-i-j):
                if i+j+k:
                    yield (4-i-j-k,i,j,k)


def mezclar(pred,pesos):
    return sum(pred[k]*w for k,w in zip([REF,*PLAN],pesos,strict=True) if w)/4


def seleccionar(y,pred,primera,umbral):
    grupos = (primera,~primera)
    referencias = [medidas(y[ix],pred[REF][ix],umbral) for ix in grupos]
    filas = []
    for pesos in mezclas():
        p = mezclar(pred,pesos)
        corte,margen = mejor_corte(y,p,primera,referencias)
        validacion = [medidas(y[ix],p[ix],corte) for ix in grupos]
        retrocesos = [restricciones(y[ix],r,v) for ix,r,v in zip(grupos,referencias,validacion)]
        filas.append(dict(pesos=pesos,umbral=corte,margen=margen,validacion=validacion,
                          retrocesos=retrocesos,apto=not any(retrocesos),
                          ganancia_brier=min(r['brier']-v['brier'] for r,v in zip(referencias,validacion))))
    # Si el filtro deja el conjunto vacío, se presenta un diagnóstico sin activación.
    aptos = [f for f in filas if f['apto']]
    comparables = [f for f in filas if f['ganancia_brier']>=0]
    elegido = max(aptos or comparables or filas,key=lambda f:(f['margen'],f['ganancia_brier']))
    return dict(referencia=referencias, candidato=elegido, ensayos=filas, aptos=len(aptos))


def predecir_mezcla(frame, pesos):
    """Aplicar localmente una combinación ya entrenada sin cambiar el tablero."""
    if tuple(pesos) not in set(mezclas()):
        raise ValueError('Se esperaban cuatro pesos válidos en cuartos.')
    carpeta = ROOT/'artifacts'/'final'
    publicado = leer(carpeta/'evaluacion_comparacion.json')
    meta = leer(RUTA/'ajuste.json')
    archivos = [(carpeta/'modelo_comparacion.json', publicado['modelo_sha256'])]
    archivos.extend((RUTA/f'variante_{i}.json', meta['archivos'][nombre])
                    for i, nombre in enumerate(PLAN))
    total = np.zeros(len(frame))
    for (ruta, esperado), peso in zip(archivos, pesos, strict=True):
        if peso:
            if huella(ruta) != esperado:
                raise ValueError(f'Cambió el modelo {ruta.name}.')
            total += peso*predecir_portable(leer(ruta), frame)/4
    return total


def cargar_predicciones():
    carpeta = ROOT/'artifacts'/'final'
    meta = leer(RUTA/'ajuste.json')
    ref = leer(carpeta/'ajuste.json')
    evaluacion = leer(carpeta/'evaluacion_comparacion.json')
    for ruta,ficha in [(RUTA,meta),(carpeta,ref)]:
        if (ficha['train']!=huella(ROOT/'train.csv') or ficha['config']!=huella(CONFIG)
                or ficha['predicciones']!=huella(ruta/'predicciones.npz')):
            raise ValueError('No coinciden los archivos de ajuste y la fuente.')
    if evaluacion['modelo_sha256']!=huella(carpeta/'modelo_comparacion.json'):
        raise ValueError('Verifica la referencia de 21 campos.')
    with np.load(carpeta/'predicciones.npz') as d:
        pred = {REF:d[evaluacion['estudio_final']['ganador']]}
    with np.load(RUTA/'predicciones.npz') as d:
        pred.update({k:d[k] for k in PLAN})
    return pred,evaluacion['octubre_retrospectivo'][evaluacion['elegido']]


def priorizar(p, cupo):
    """Seleccionar una cantidad fija, con desempate por posición sin consultar etiquetas."""
    if not 0 <= cupo <= len(p) or not np.isfinite(p).all():
        raise ValueError('Revisar cupo y probabilidades.')
    mascara = np.zeros(len(p), dtype=bool)
    mascara[np.argsort(-np.asarray(p), kind='stable')[:cupo]] = True
    return mascara


def por_cupo(y, p, cupo):
    marca = priorizar(p, cupo)
    vp = int(y[marca].sum())
    positivos = int(y.sum())
    fp, fn = cupo-vp, positivos-vp
    return dict(cupo=cupo, vp=vp, fp=fp, fn=fn, vn=len(y)-fp-positivos,
                accuracy=1-(fp+fn)/len(y), precision=vp/max(cupo,1),
                recall=vp/max(positivos,1), f1=2*vp/max(positivos+cupo,1))


def seleccionar_cupo(y, pred, primera, seleccion):
    # El volumen de cada lote lo fija el modelo anterior, sin usar la respuesta real.
    opciones = []
    grupos = (primera, ~primera)
    for fila in seleccion['ensayos']:
        p = mezclar(pred, fila['pesos'])
        deltas = []
        for ix, r in zip(grupos, seleccion['referencia']):
            cambio = por_cupo(y[ix], p[ix], r['vp']+r['fp'])['vp'] - r['vp']
            deltas.append(cambio)
        estable = all(not set(f).intersection(ORDEN+['brier']) for f in fila['retrocesos'])
        opciones.append(dict(pesos=fila['pesos'], ganancias=deltas, estable=estable,
                             ganancia_brier=fila['ganancia_brier']))
    elegibles = [o for o in opciones if o['estable'] and min(o['ganancias'])>=0]
    mejor = max(elegibles or opciones, key=lambda o: (
        min(o['ganancias']), sum(o['ganancias']), o['ganancia_brier']))
    return dict(elegibles=len(elegibles), candidato=mejor, opciones=opciones)


def evaluar_cupos(y, pred, sep, primera, seleccion, umbral):
    datos_sep = {k:v[sep] for k,v in pred.items()}
    estudio = seleccionar_cupo(y[sep], datos_sep, primera, seleccion)
    guardar(RUTA/'seleccion_cupo.json', estudio)
    pesos = estudio['candidato']['pesos']
    lotes = [('16-24 sep', y[sep][primera], {k:v[primera] for k,v in datos_sep.items()}),
             ('25-30 sep', y[sep][~primera], {k:v[~primera] for k,v in datos_sep.items()}),
             ('Octubre', y[~sep], {k:v[~sep] for k,v in pred.items()})]
    filas = []
    for periodo, real, lote in lotes:
        limite = int((lote[REF]>=umbral).sum())
        for escenario, cupo in [('Volumen publicado', limite), ('20 % del lote', int(.20*len(real)))]:
            for nombre, p in [(REF, lote[REF]), ('Candidato por cupo', mezclar(lote, pesos))]:
                filas.append(dict(periodo=periodo, escenario=escenario, modelo=nombre,
                                  **por_cupo(real, p, cupo)))
    pd.DataFrame(filas).to_csv(SALIDA/'cupos.csv', sep=';', decimal=',', index=False, encoding='utf-8-sig')
    print('Cupo', estudio['elegibles'], 'elegibles', pesos, flush=True)


def evaluar_ensayo():
    train,_ = cargar_datos()
    b = train[train.FECHA>='2018-09-16']
    sep = b.MES.eq('2018-09').to_numpy()
    octu = b.MES.eq('2018-10').to_numpy()
    if not (sep|octu).all():
        raise ValueError('Revisar los meses de seguimiento.')
    pred,base = cargar_predicciones()
    y = b[TARGET].to_numpy()
    primera = b.FECHA[sep].lt('2018-09-25').to_numpy()
    seleccion = seleccionar(y[sep],{k:v[sep] for k,v in pred.items()},primera,base['umbral'])
    guardar(RUTA/'seleccion.json',seleccion)
    candidato = seleccion['candidato']
    print('Selección cerrada en septiembre', seleccion['aptos'], 'aptos', candidato['pesos'], flush=True)
    nuevo = mezclar(pred,candidato['pesos'])[octu]
    anterior = pred[REF][octu]
    real = y[octu]
    original = medidas(real,anterior,base['umbral'])
    assert all(np.isclose(original[k],v,rtol=0,atol=1e-12) for k,v in base.items())
    actual = medidas(real,nuevo,candidato['umbral'])
    mismo = medidas(real,nuevo,base['umbral'])
    fallos = restricciones(real,original,actual)
    comparacion = intervalo_diario(b.loc[octu,'FECHA'],real,anterior,nuevo)
    resultado = dict(publicado=original,candidato=actual,mismo_umbral=mismo,
                     retrocesos=fallos,intervalo=comparacion,
                     supera_filtro=bool(candidato['apto'] and not fallos and actual['brier']<original['brier']))
    guardar(RUTA/'octubre.json',resultado)
    SALIDA.mkdir(parents=True,exist_ok=True)
    filas = []
    for periodo,ref,nuevo_caso in zip(['16-24 sep','25-30 sep','Octubre'],
            seleccion['referencia']+[original],candidato['validacion']+[actual]):
        for modelo,m in [('Publicado',ref),('Candidato',nuevo_caso)]:
            filas.append(dict(periodo=periodo,modelo=modelo,**m))
    filas.append(dict(periodo='Octubre',modelo='Candidato al umbral publicado',**mismo))
    pd.DataFrame(filas).to_csv(SALIDA/'metricas.csv',sep=';',decimal=',',index=False,encoding='utf-8-sig')
    evaluar_cupos(y, pred, sep, primera, seleccion, base['umbral'])
    print('Octubre. Supera el filtro:', resultado['supera_filtro'], 'Retrocesos:', fallos, flush=True)
    return resultado


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reusar',action='store_true')
    args = parser.parse_args()
    if not args.reusar:
        entrenar()
    evaluar_ensayo()
