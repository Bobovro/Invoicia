"""Contraste de señales del proveedor con la misma separación temporal de estabilidad."""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits
from .ajuste_final import CONFIG, mapa_proveedores
from .avanzado import leer
from .busqueda import crear, guardar, ORIGINALES
from .datos import ROOT, cargar_datos
from .estabilidad import CARPETA, preparar, analizar
from .exportacion_avanzada import empaquetar
from .modelo_portable import huella
from .variables_avanzadas import aplicar_sucursal

RUTA = CARPETA/'proveedor'


def promedio_excluido(ids,y):
    # Reducir la variación de las tasas debida al reparto aleatorio en pliegues.
    estimaciones = []
    for semilla in (42,73,102,314,610):
        r = np.zeros(len(y))
        for otros, bloque in KFold(10,shuffle=True,random_state=semilla).split(ids):
            mapa = mapa_proveedores(ids.iloc[otros],y[otros],35)
            r[bloque] = aplicar_sucursal(ids.iloc[bloque],mapa)
        estimaciones.append(r)
    return np.mean(estimaciones,axis=0).astype('float32')


def perfil(d):
    x = d[['SUPPLIER_ID','ASSET_COST','LTV','DISBURSED_AMOUNT']].copy()
    x['DIFERENCIA'] = x.ASSET_COST*x.LTV/100-x.DISBURSED_AMOUNT
    columnas = ['ASSET_COST','LTV','DISBURSED_AMOUNT','DIFERENCIA']
    grupos = x.groupby('SUPPLIER_ID')
    medianas = grupos[columnas].median()
    validos = medianas.loc[grupos.size()>=30]
    return {'media_global':x[columnas].median().to_dict(),
            'medianas':{str(k):v for k,v in validos.to_dict(orient='index').items()}}


def contrastes(x,d,perfil_ajuste):
    tabla = pd.DataFrame.from_dict(perfil_ajuste['medianas'], orient='index')
    ref = tabla.reindex(d.SUPPLIER_ID.astype(int).astype(str)).fillna(perfil_ajuste['media_global'])
    ref.index = d.index
    z = pd.DataFrame({
        'PRECIO_REL_PROVEEDOR':d.ASSET_COST/ref.ASSET_COST,
        'LTV_REL_PROVEEDOR':d.LTV-ref.LTV,
        'MONTO_REL_PROVEEDOR':d.DISBURSED_AMOUNT/ref.DISBURSED_AMOUNT,
        'DIF_REL_PROVEEDOR':d.ASSET_COST*d.LTV/100-d.DISBURSED_AMOUNT-ref.DIFERENCIA,
        'LTV_PROVEEDOR':ref.LTV,
        'COSTO_PROVEEDOR':ref.ASSET_COST,
    },index=d.index)
    if not x.index.equals(d.index) or not np.isfinite(z.values).all():
        raise ValueError('Comprobar el orden y los importes de los créditos.')
    return pd.concat([x,z.astype('float32')],axis=1)


def generar():
    d,_=cargar_datos()
    a,b,u,v,ya,yb,suc,prov = preparar(d,'2018-09-16')
    u['TASA_PROVEEDOR'] = promedio_excluido(a.SUPPLIER_ID,ya)
    precios = perfil(a)
    pred = {}
    for variante, usar_perfil in [('Tasa promediada',False),('Perfil de proveedor',True)]:
        xa = contrastes(u,a,precios) if usar_perfil else u
        xb = contrastes(v,b,precios) if usar_perfil else v
        componentes, salidas = [], []
        for fam,config in leer(CONFIG).items():
            m = crear(fam,config).fit(xa,ya)
            salidas.append(m.predict_proba(xb)[:,1].astype(float))
            componentes.append((fam,m,list(xa)))
        pred[variante] = np.mean(salidas,axis=0)
        paquete = empaquetar(componentes,'Ensamble',suc,None,ORIGINALES)
        paquete.update(proveedores=prov,peso_positivo=1.)
        if usar_perfil:
            paquete['perfil_proveedor'] = precios
        guardar(RUTA/('perfil.json' if usar_perfil else 'promedio.json'),paquete)
        print(variante,'entrenado',flush=True)
    np.savez_compressed(RUTA/'predicciones.npz',**pred)
    guardar(RUTA/'control.json',dict(train=huella(ROOT/'train.csv'),config=huella(CONFIG),
        predicciones=huella(RUTA/'predicciones.npz')))


def entrenar():
    with threadpool_limits(limits=3,user_api='openmp'), threadpool_limits(limits=1,user_api='blas'):
        generar()


def evaluar_perfil():
    meta = leer(RUTA/'control.json')
    if (meta['train']!=huella(ROOT/'train.csv') or meta['config']!=huella(CONFIG)
        or meta['predicciones']!=huella(RUTA/'predicciones.npz')):
        raise ValueError('Repite el ajuste de proveedores para estas fuentes.')
    with np.load(RUTA/'predicciones.npz') as archivo:
        extras = {k:archivo[k] for k in archivo.files}
    return analizar(extra=extras)


def verificar_mixto():
    """Empaqueta la mezcla local solo si se seleccionó con datos de septiembre."""
    from .modelo_portable import predecir_portable
    info = leer(RUTA/'resultados.json')
    nombre = 'Mixto · Perfil de proveedor'
    if info['candidato']!=nombre or nombre not in info['admitidos']:
        return
    ref = leer(CARPETA/'variante_0.json')
    modelo = leer(RUTA/'perfil.json')
    if (modelo['columnas'][:len(ref['columnas'])]!=ref['columnas']
            or modelo['sucursales']!=ref['sucursales'] or modelo['proveedores']!=ref['proveedores']
            or len(modelo['componentes'])!=len(ref['componentes'])):
        raise ValueError('Los dos conjuntos de árboles no son compatibles.')
    modelo['componentes'] = ref['componentes'] + modelo['componentes']
    modelo['nombre'] = nombre
    d,_ = cargar_datos()
    b = d[d.FECHA >= '2018-09-16']
    ix = b.MES.eq('2018-10').to_numpy()
    with np.load(CARPETA/'predicciones.npz') as base, np.load(RUTA/'predicciones.npz') as complemento:
        esperado = (base['Publicado'][ix]+complemento['Perfil de proveedor'][ix])/2
    estimado = predecir_portable(modelo,b.loc[ix])
    np.testing.assert_allclose(estimado,esperado,atol=2e-6,rtol=0)
    corte = info['umbrales'][nombre]
    if not np.array_equal(estimado>=corte,esperado>=corte):
        raise ValueError('Diferencias de clasificación tras la exportación.')
    guardar(RUTA/'mixto.json',modelo)
    guardar(RUTA/'verificado.json',dict(sha256=huella(RUTA/'mixto.json'),n=len(estimado),
            max_error=float(np.max(np.abs(estimado-esperado))),umbral=corte))
    print('Verificado en octubre',len(estimado),flush=True)


if __name__ == '__main__':
    entrenar()
    evaluar_perfil()
    verificar_mixto()
