"""Prueba temporal reproducible. Ejecutar python -m credito.comparar_equipo."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .busqueda import crear, guardar, particion
from .datos import ROOT, cargar_datos
from .experimento_interno import proveedor, resumen
from .modelo_portable import huella
from .variables_equipo import construir, equipo

PARAMETROS = Path(__file__).with_name('parametros_v6.json')
SALIDA = ROOT / 'outputs' / 'variables_equipo'
RESULTADOS = SALIDA / 'comparacion.json'


def fuentes():
    archivos = [ROOT/'train.csv', ROOT/'test.csv', PARAMETROS, Path(__file__)]
    archivos.extend(PARAMETROS.with_name(n+'.py') for n in (
        'datos','variables_equipo','variables_avanzadas','busqueda','experimento_interno','comparacion'))
    return {p.name: huella(p) for p in archivos}


def exportar(d, nombre):
    x = construir(d)
    tabla = pd.concat([d[['UNIQUEID']], x], axis=1)
    assert tabla.UNIQUEID.is_unique and len(tabla) == len(d)
    SALIDA.mkdir(exist_ok=True, parents=True)
    tabla.to_csv(SALIDA / f'{nombre}_derivadas.csv', index=False)
    return x


def comparar():
    d, test = cargar_datos()
    x = exportar(d, 'train')
    exportar(test, 'test')
    ajuste = d.FECHA < '2018-09-16'
    a, b = d.loc[ajuste], d.loc[~ajuste]
    xa, ya, xb, yb, _ = particion(d, '2018-09-16')
    assert xa.index.equals(a.index) and xb.index.equals(b.index)
    pa, pb = proveedor(a.SUPPLIER_ID, b.SUPPLIER_ID, ya)
    parametros = json.loads(PARAMETROS.read_text(encoding='utf8'))
    grupo = list(equipo(d.head()).columns)
    # V6 ya contiene la fracción de cuentas nuevas que usa Invoicia.
    np.testing.assert_allclose(x.loc[a.index, 'RATIO_CUENTAS_NUEVAS'], xa.FRACCION_NUEVAS)
    np.testing.assert_allclose(x.loc[b.index, 'RATIO_CUENTAS_NUEVAS'], xb.FRACCION_NUEVAS)
    grupo.remove('RATIO_CUENTAS_NUEVAS')
    extras = list(x.columns.difference(grupo + ['RATIO_CUENTAS_NUEVAS'], sort=False))
    juntos = [c for c in grupo if c != 'RATIO_VENCIDAS'] + extras
    variantes = {
        'Invoicia': ([], False), 'Equipo v6': (grupo, False),
        'Adicionales': (extras, False), 'Combinadas': (juntos, False),
        'Proveedor': ([], True), 'Combinadas y proveedor': (juntos, True)}
    periodos = {'16-24 sep': b.FECHA.lt('2018-09-25').to_numpy(),
                '25-30 sep': b.FECHA.between('2018-09-25','2018-09-30').to_numpy(),
                'Octubre': b.MES.eq('2018-10').to_numpy()}
    assert np.all(np.sum(list(periodos.values()),axis=0)==1)
    resultados, pred = {}, {}
    for nombre, (cols, usa_proveedor) in variantes.items():
        u, v = xa.copy(), xb.copy()
        if cols:
            u = u.join(x.loc[a.index,cols].astype('float32'))
            v = v.join(x.loc[b.index,cols].astype('float32'))
        if usa_proveedor:
            u['TASA_PROVEEDOR'], v['TASA_PROVEEDOR'] = pa, pb
        assert u.columns.equals(v.columns) and 'LOAN_DEFAULT' not in u
        p = np.mean([crear(k,c).fit(u,ya).predict_proba(v)[:,1].astype(float)
                     for k,c in parametros.items()],axis=0)
        assert np.isfinite(p).all() and np.all((p>=0) & (p<=1))
        pred[nombre] = p
        print(nombre, 'ajustado', flush=True)
    # El criterio es el Brier de septiembre del 16 al 30, ponderado por operaciones.
    sep = ~periodos['Octubre']
    seleccion = min(pred, key=lambda k: np.mean((yb[sep] - pred[k][sep])**2))
    for nombre,p in pred.items():
        for periodo, ix in {**periodos,'Septiembre':sep}.items():
            resultados.setdefault(periodo,{})[nombre] = resumen(yb[ix],p[ix])
    informe = dict(fuentes=fuentes(), ajuste=len(a), seleccion=seleccion,
                   variantes=variantes, resultados=resultados)
    guardar(RESULTADOS, informe)
    pd.concat({k:pd.DataFrame(v).T for k,v in resultados.items()},
              names=['periodo','variante']).to_csv(SALIDA/'metricas.csv')
    print('Selección en septiembre', seleccion)
    return informe


def ejecutar(recalcular=False):
    if not recalcular and RESULTADOS.exists():
        informe = json.loads(RESULTADOS.read_text(encoding='utf8'))
        if informe['fuentes']==fuentes() and all((SALIDA/f).exists() for f in (
                'train_derivadas.csv','test_derivadas.csv','metricas.csv')):
            return informe
    with threadpool_limits(limits=3,user_api='openmp'), threadpool_limits(limits=1,user_api='blas'):
        return comparar()


if __name__ == '__main__':
    ejecutar(recalcular=True)
