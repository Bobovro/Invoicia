"""Selección en septiembre y contraste retrospectivo en octubre sin buscar cortes en octubre."""
import json
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from threadpoolctl import threadpool_limits

from .busqueda import CARPETA, FAMILIAS, ORIGINALES, crear, guardar, medir, particion, valor
from .comparacion import evaluar, evaluar_revision, escenarios_retencion
from .datos import ROOT, TARGET, cargar_datos, estado_buro
from .modelo_portable import huella, predecir_portable, logits_probabilidad, calibrar_probabilidad
from .variables_avanzadas import EXTRAS, SUCURSAL, aplicar_sucursal, matriz

ANTERIOR = ROOT / 'artifacts' / 'previo_15_campos'
NOMBRE = 'Boosting · historial ampliado'


def leer(ruta):
    return json.loads(ruta.read_text(encoding='utf8'))


def umbral_f1(y, p, minimo=.67):
    precision, recall, cortes = precision_recall_curve(y,p)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(1e-15,precision[:-1] + recall[:-1])
    f1[recall[:-1] < minimo] = -1
    return float(cortes[np.flatnonzero(f1 == f1.max())[-1]])


def escalas(y, p):
    lr = LogisticRegression(C=100).fit(logits_probabilidad(p)[:,None],y)
    iso = IsotonicRegression(out_of_bounds='clip').fit(p,y)
    return {'original': None, 'sigmoide': dict(pendiente=float(lr.coef_[0,0]), intercepto=float(lr.intercept_[0])),
            'isotonica': dict(x=iso.X_thresholds_.tolist(), y=iso.y_thresholds_.tolist())}


def calibrar(p, escala):
    if escala and 'x' in escala:
        return np.interp(p, escala['x'], escala['y'])
    return calibrar_probabilidad(p,escala)


def deciles(y, p):
    d = pd.DataFrame({'p': p, 'y': y})
    return d.groupby(pd.qcut(d.p,10,duplicates='drop'),observed=True).agg(
        n=('y','size'),predicha=('p','mean'),real=('y','mean'),desde=('p','min'),hasta=('p','max')
    ).reset_index(drop=True).to_dict('records')


def mejor_por_familia():
    mejores = {}
    for familia in FAMILIAS:
        filas = leer(CARPETA / (familia+'.json'))
        finalistas = [f for f in filas if 'valor_medio' in f]
        if len(filas) != 25 or len(finalistas) != 4:
            raise ValueError('Búsqueda incompleta para '+familia)
        mejores[familia] = max(finalistas,key=lambda f:f['valor_medio'])
    return mejores


def entrenar():
    from .exportacion_avanzada import empaquetar
    train,_ = cargar_datos()
    desarrollo = train[train.FECHA.lt('2018-10-01')]
    previo = leer(ANTERIOR/'evaluacion_comparacion.json')
    if (previo['train_sha256'] != huella(ROOT/'train.csv') or
            previo['modelo_sha256'] != huella(ANTERIOR/'modelo_comparacion.json')):
        raise ValueError('La referencia debe coincidir con el histórico y el modelo de 15 campos.')
    anterior = leer(ANTERIOR/'modelo_comparacion.json')
    xa, ya, xb, yb, mapa = particion(desarrollo, '2018-09-16')
    base = desarrollo[desarrollo.FECHA.ge('2018-09-16')]
    cal = base.FECHA.lt('2018-09-25').to_numpy()
    ctrl = ~cal
    y = yb[ctrl]
    referencia = medir(y, predecir_portable(anterior,base.loc[ctrl]))
    ganadores = mejor_por_familia()
    modelos, composiciones, predicciones = {}, {}, {}
    # Misma configuración ganadora con y sin la variable contextual.
    for familia, fila in ganadores.items():
        for contextual in (True,False):
            nombre = familia if contextual else familia+' sin sucursal'
            columnas = list(xa.columns if contextual else xa.columns[:-1])
            modelo = crear(familia,fila['config']).fit(xa[columnas],ya)
            modelos[nombre] = (familia, modelo, columnas)
            composiciones[nombre] = [nombre]
            predicciones[nombre] = modelo.predict_proba(xb[columnas])[:,1].astype(float)
            print(nombre,medir(y,predicciones[nombre][ctrl]),flush=True)

    # Un especialista con puntaje y otro sin puntaje. El mapa de sucursales se ajusta
    # exclusivamente en el entrenamiento y es común para todos los candidatos.
    familia = max(ganadores, key=lambda f:ganadores[f]['valor_medio'])
    par = []
    for con in (False, True):
        filas = xa.PUNTAJE_CALIFICADO.gt(0).to_numpy() == con
        clave = 'con puntaje' if con else 'sin puntaje'
        modelo = crear(familia,ganadores[familia]['config']).fit(xa.loc[filas],ya[filas])
        modelos[clave] = (familia,modelo,list(xa.columns))
        predicciones[clave] = modelo.predict_proba(xb)[:,1].astype(float)
        par.append(clave)
    composiciones['Especialistas'] = par
    composiciones['Ensamble'] = list(FAMILIAS)
    composiciones['Ensamble sin sucursal'] = [f+' sin sucursal' for f in FAMILIAS]

    def combinar(nombre, x, preds):
        miembros = composiciones[nombre]
        if nombre == 'Especialistas':
            return np.where(x.PUNTAJE_CALIFICADO.gt(0),preds[par[1]],preds[par[0]])
        return np.mean([preds[k] for k in miembros],axis=0)

    resultados, ajustes, validacion = {}, {}, {}
    for nombre in composiciones:
        p = combinar(nombre,xb,predicciones)
        opciones = escalas(yb[cal],p[cal])
        medidas = {k:medir(y,calibrar(p[ctrl],v)) for k,v in opciones.items()}
        mejor = min(medidas,key=lambda k:medidas[k]['brier'])
        ajustes[nombre] = opciones[mejor]
        pc = calibrar(p[ctrl],ajustes[nombre])
        corte = umbral_f1(y,pc)
        validacion[nombre] = pc
        resultados[nombre] = dict(escalas=medidas, calibracion=mejor, umbral=corte,
                                   control=evaluar(y,pc,corte), calidad=medidas[mejor])
    aptos = [k for k,v in resultados.items() if v['calidad']['brier'] < referencia['brier']
             and v['calidad']['precision20'] >= referencia['precision20']
             and v['calidad']['auc'] >= referencia['auc']]
    ganador = max(aptos or resultados, key=lambda k: valor(resultados[k]['calidad']))
    seleccion = dict(candidato=ganador,promover=bool(aptos),referencia=referencia,
                     configuraciones=ganadores,comparacion=resultados,especialistas=familia,
                     muestras=dict(ajuste=len(ya),calibracion=int(cal.sum()),control=int(ctrl.sum())))
    guardar(CARPETA/'seleccion.json', seleccion)
    print('Selección cerrada antes de medir octubre:',ganador,resultados[ganador],flush=True)

    # El bloque posterior solo informa el desempeño. Nunca cambia el ganador o el corte.
    octubre = train[train.MES.eq('2018-10')]
    real = octubre[TARGET].to_numpy()
    xo = matriz(octubre,ORIGINALES)
    xo['TASA_SUCURSAL'] = aplicar_sucursal(octubre[SUCURSAL],mapa)
    po = {k:m.predict_proba(xo[cols])[:,1].astype(float) for k,(_,m,cols) in modelos.items()}
    informe = dict(previo)
    retrospectiva = informe['octubre_retrospectivo']
    revisiones = informe['revision_20_octubre']
    for nombre in composiciones:
        p = calibrar(combinar(nombre,xo,po),ajustes[nombre])
        etiqueta = NOMBRE if nombre == ganador else 'Avanzado · '+nombre
        retrospectiva[etiqueta] = evaluar(real,p,resultados[nombre]['umbral'])
        revisiones[etiqueta] = evaluar_revision(real,p)
    p = calibrar(combinar(ganador,xo,po),ajustes[ganador])
    corte = resultados[ganador]['umbral']
    grupo = estado_buro(octubre.PERFORM_CNS_SCORE)
    auditoria = {}
    for etiqueta, mascara in grupo.groupby(grupo).groups.items():
        ix = octubre.index.isin(mascara)
        auditoria[etiqueta] = dict(n=int(ix.sum()),**evaluar(real[ix],p[ix],corte))
    informe.update(elegido=NOMBRE, referencia_activa=previo['elegido'], estudio_avanzado=seleccion,
                   por_historial=auditoria, calibracion_octubre=deciles(real,p),
                   escenarios_octubre=escenarios_retencion(real,p,validacion[ganador]),
                   protocolo_activo=f'{ganador}. Se compararon 100 configuraciones en septiembre de 2018. '
                   'Ajuste hasta el día 15, calibración del 16 al 24 y selección del 25 al 30 por discriminación '
                   'y error de probabilidad. Octubre es una comparación retrospectiva.')
    for c in EXTRAS:
        if c != SUCURSAL:
            informe['rangos'][c] = [float(xa[c].min()),float(xa[c].max())]
    params = empaquetar([modelos[k] for k in composiciones[ganador]], ganador, mapa, ajustes[ganador], ORIGINALES)
    guardar(CARPETA/'modelo_comparacion.json',params)
    informe['modelo_sha256'] = huella(CARPETA/'modelo_comparacion.json')
    guardar(CARPETA/'evaluacion_comparacion.json', informe)
    print('Octubre:',retrospectiva[NOMBRE],revisiones[NOMBRE],flush=True)
    np.testing.assert_allclose(predecir_portable(params,octubre),p,atol=2e-6,rtol=0)
    guardar(CARPETA/'verificacion.json',dict(modelo=huella(CARPETA/'modelo_comparacion.json'),
                                            informe=huella(CARPETA/'evaluacion_comparacion.json'),
                                            registros=len(p),tolerancia=2e-6))
    print('Verificación portable completa',len(p))
    return informe


def ejecutar():
    with threadpool_limits(limits=3, user_api='openmp'),threadpool_limits(limits=1,user_api='blas'):
        return entrenar()


if __name__ == '__main__':
    ejecutar()
