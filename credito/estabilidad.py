"""Experimento reproducible con los mismos 21 campos de la aplicación.

Ejecutar desde la raíz: python -m credito.estabilidad
Guarda los candidatos por separado. No sustituye los parámetros del tablero.
"""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .ajuste_final import CONFIG, ajustar_proveedores, candidatos_corte
from .avanzado import leer
from .busqueda import ORIGINALES, crear, guardar, particion
from .comparacion import evaluar, evaluar_revision
from .datos import ROOT, TARGET, cargar_datos, CODIGOS_FABRICANTE
from .exportacion_avanzada import empaquetar
from .modelo_portable import huella
from .variables_avanzadas import aplicar_sucursal

CARPETA = ROOT/'artifacts'/'estabilidad'
REF = 'Publicado'
# (atributos de vehículo, profundidad máxima, fracción de iteraciones)
VARIANTES = {REF:(False, 8, 1.), 'Compacto':(False, 5, .75),
             'Vehículo':(True, 8, 1.), 'Vehículo compacto':(True, 5, .75),
             'Vehículo intermedio':(True, 6, .9)}
CLASIFICACION = ['accuracy','precision','recall','f1']


def referencias(d):
    """Medianas de entrenamiento, solo fabricantes con soporte suficiente."""
    g = d.groupby('MANUFACTURER_ID').ASSET_COST.agg(['size','median'])
    return dict(general=float(d.ASSET_COST.median()), fabricante={
        str(k):float(v['median']) for k,v in g.iterrows()
        if k in CODIGOS_FABRICANTE and v['size']>=30})


def agregar_vehiculo(x, d, precios):
    """Sin usar la etiqueta, la fecha o nuevas entradas del formulario."""
    mediana = d.MANUFACTURER_ID.astype(int).astype(str).map(precios['fabricante']).fillna(precios['general'])
    costo, neto = d.ASSET_COST, d.DISBURSED_AMOUNT
    bruto = costo * d.LTV / 100
    # Son diferencias contables. No se presupone su causa ni el aporte del cliente.
    extras = pd.DataFrame({
        'PRECIO_REL_MARCA':costo/mediana,
        'FINANCIACION_REL_MARCA':neto/mediana,
        'BRECHA_CON_COSTO':costo-neto,
        'BRECHA_LTV_SOBRE_NETO':(bruto-neto)/neto,
        'BRECHA_COSTO_LTV':costo-bruto,
        'CUOTA_SOBRE_COSTO':d.PRIMARY_INSTAL_AMT/costo,
        'SALDO_SOBRE_COSTO':d.PRI_CURRENT_BALANCE/costo,
    },index=d.index)
    if not x.index.equals(d.index) or not np.isfinite(extras.to_numpy()).all():
        raise ValueError('Revisar índices, costos o desembolsos antes de entrenar.')
    return pd.concat([x,extras.astype('float32')],axis=1)


def preparar(d, inicio_validacion):
    a,b = d[d.FECHA<inicio_validacion],d[d.FECHA>=inicio_validacion]
    xa,ya,xb,yb,suc = particion(d,inicio_validacion)
    xa['TASA_PROVEEDOR'],prov = ajustar_proveedores(a.SUPPLIER_ID,ya,35)
    xb['TASA_PROVEEDOR'] = aplicar_sucursal(b.SUPPLIER_ID,prov)
    assert xa.index.equals(a.index) and xb.index.equals(b.index)
    return a,b,xa,xb,ya,yb,suc,prov


def generar():
    d,_ = cargar_datos()
    a,b,xa,xb,ya,yb,suc,prov = preparar(d,'2018-09-16')
    precios = referencias(a)
    parametros = leer(CONFIG)
    pred, ficheros = {}, {}
    for i,(nombre,(vehiculo, profundidad, factor)) in enumerate(VARIANTES.items()):
        u = agregar_vehiculo(xa,a,precios) if vehiculo else xa
        v = agregar_vehiculo(xb,b,precios) if vehiculo else xb
        componentes, salidas = [], []
        for fam,base in parametros.items():
            config = dict(base, profundidad=min(profundidad,base['profundidad']),
                          arboles=round(base['arboles']*factor))
            m = crear(fam,config).fit(u,ya)
            salidas.append(m.predict_proba(v)[:,1].astype(float))
            componentes.append((fam,m,list(u)))
        pred[nombre] = np.mean(salidas,axis=0)
        params = empaquetar(componentes,'Ensamble',suc,None,ORIGINALES)
        params.update(proveedores=prov,peso_positivo=1.)
        if vehiculo:
            params['precios_vehiculo'] = precios
        archivo = CARPETA/f'variante_{i}.json'
        guardar(archivo,params)
        ficheros[nombre] = huella(archivo)
        print(nombre,'entrenado',flush=True)
    np.savez_compressed(CARPETA/'predicciones.npz',**pred)
    guardar(CARPETA/'control.json',dict(train=huella(ROOT/'train.csv'),config=huella(CONFIG),
        variantes={k:list(v) for k,v in VARIANTES.items()},ficheros=ficheros,
        predicciones=huella(CARPETA/'predicciones.npz')))


def entrenar():
    with threadpool_limits(limits=3,user_api='openmp'), threadpool_limits(limits=1,user_api='blas'):
        generar()

UMBRAL_REF = 0.19535714553791483


def medidas(y,p,corte):
    m = evaluar(y,p,corte)
    rev = evaluar_revision(y,p)
    return dict(**m, precision20=rev['precision'], aciertos20=round(rev['precision']*rev['alertas']))


def elegir(y, pred, primera):
    """Solo recibe las dos ventanas de septiembre. Sin acceso a octubre."""
    grupos = {'16-24 sep':primera,'25-30 sep':~primera}
    tablas = {k:{} for k in grupos}
    cortes = {REF:UMBRAL_REF}
    for periodo,ix in grupos.items():
        tablas[periodo][REF] = medidas(y[ix],pred[REF][ix],UMBRAL_REF)
    for nombre,p in pred.items():
        if nombre == REF:
            continue
        # Se elige el corte que conserva mejor las cuatro métricas en ambas ventanas.
        # Para una probabilidad empatada se incluyen siempre todos sus registros.
        rejilla = np.unique(p)
        minimas = np.ones(len(rejilla))
        for periodo,ix in grupos.items():
            t = candidatos_corte(y[ix],p[ix]).iloc[::-1]
            idx = np.searchsorted(t.umbral.to_numpy(),rejilla,side='left')
            valido = idx<len(t)
            anteriores = pd.Series({k:tablas[periodo][REF][k] for k in CLASIFICACION})
            delta = (t[CLASIFICACION]-anteriores).min(axis=1).to_numpy()
            minimas[~valido] = -1
            minimas[valido] = np.minimum(minimas[valido],delta[idx[valido]])
        corte = float(rejilla[np.argmax(minimas)])
        cortes[nombre] = corte
        for periodo,ix in grupos.items():
            tablas[periodo][nombre] = medidas(y[ix],p[ix],corte)

    def variacion(nombre,metrica):
        return [t[nombre][metrica]-t[REF][metrica] for t in tablas.values()]

    # Se prioriza una reducción repetida del error probabilístico con buena discriminación.
    admitidos = [k for k in pred if k!=REF and max(variacion(k,'brier')) < 0
                 and min(variacion(k,'roc_auc')) >= 0 and min(variacion(k,'ap')) >= 0]
    # Si ninguno supera el filtro, se informa el mejor intento como diagnóstico.
    preferido = min(admitidos or [k for k in pred if k!=REF],
                    key=lambda k:max(variacion(k,'brier')))
    return dict(candidato=preferido, admitidos=admitidos, umbrales=cortes, septiembre=tablas)


def intervalo_diario(fechas,y,base,p):
    """Remuestreo pareado por fecha, descriptivo del período ya explorado."""
    delta = (p-y)**2-(base-y)**2
    diario = pd.DataFrame({'fecha':np.asarray(fechas),'d':delta}).groupby('fecha').d.agg(['size','sum'])
    sim = np.random.default_rng(42).integers(len(diario),size=(4000,len(diario)))
    simulaciones = diario['sum'].to_numpy()[sim].sum(axis=1)/diario['size'].to_numpy()[sim].sum(axis=1)
    return dict(dias=len(diario), favorables=int(diario['sum'].lt(0).sum()),
                diferencia=float(delta.mean()), intervalo=np.quantile(simulaciones,[.025,.975]).tolist())


def analizar(extra=None):
    meta = leer(CARPETA/'control.json')
    if (meta['train']!=huella(ROOT/'train.csv') or meta['config']!=huella(CONFIG)
        or meta['variantes']!={k:list(v) for k,v in VARIANTES.items()}
        or meta['predicciones']!=huella(CARPETA/'predicciones.npz')):
        raise ValueError('Vuelve a entrenar. Cambiaron las entradas.')
    d,_ = cargar_datos()
    b = d[d.FECHA >= '2018-09-16']
    y = b[TARGET].to_numpy()
    sep = b.MES.eq('2018-09').to_numpy()
    octu = b.MES.eq('2018-10').to_numpy()
    assert (sep | octu).all() and len(b)==142678
    with np.load(CARPETA/'predicciones.npz') as archivo:
        pred = {k:archivo[k] for k in VARIANTES}
    sufijo = 'vehiculo'
    if extra:
        pred = {REF:pred[REF], **extra}
        sufijo = 'proveedor'
    for k in list(pred)[1:]:
        pred['Mixto · '+k] = (pred[REF]+pred[k])/2
    datos = elegir(y[sep],{n:p[sep] for n,p in pred.items()},
                   b.loc[sep,'FECHA'].lt('2018-09-25').to_numpy())
    carpeta = CARPETA/sufijo
    guardar(carpeta/'seleccion.json',datos)
    nombre = datos['candidato']
    print('Selección en septiembre',nombre,datos['admitidos'],flush=True)

    corte = datos['umbrales'][nombre]
    real,p,base = y[octu],pred[nombre][octu],pred[REF][octu]
    resultado = {REF:medidas(real,base,UMBRAL_REF),nombre:medidas(real,p,corte)}
    assert resultado[REF]['vp']==14726 and resultado[REF]['fp']==31332
    comparacion = intervalo_diario(b.loc[octu,'FECHA'],real,base,p)
    informe = dict(**datos,octubre=resultado,comparacion=comparacion,
                   mismo_umbral=medidas(real,p,UMBRAL_REF))
    print('Octubre',resultado,comparacion,flush=True)
    guardar(carpeta/'resultados.json',informe)
    salida = ROOT/'outputs'/'estabilidad'
    salida.mkdir(exist_ok=True,parents=True)
    pd.concat({k:pd.DataFrame(t).T for k,t in {**datos['septiembre'],'Octubre':resultado}.items()},
              names=['Periodo','Modelo']).to_csv(salida/f'{sufijo}.csv',encoding='utf-8-sig',sep=';',decimal=',')
    return informe


if __name__ == '__main__':
    entrenar()
    analizar()
