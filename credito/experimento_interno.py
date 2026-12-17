"""Experimento retrospectivo independiente. Ejecutar desde la raíz con
python -m credito.experimento_interno. No modifica el modelo activo ni la web.
"""
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from .avanzado import mejor_por_familia
from .busqueda import crear, guardar, medir, particion
from .datos import ROOT, TARGET, cargar_datos


def financieras(d):
    x = pd.DataFrame(index=d.index)
    x['DIFERENCIA_COSTO_NETO'] = d.ASSET_COST - d.DISBURSED_AMOUNT
    x['CUOTAS_REPORTADAS'] = d.PRIMARY_INSTAL_AMT + d.SEC_INSTAL_AMT
    x['CUOTAS_SOBRE_MONTO'] = x.CUOTAS_REPORTADAS / d.DISBURSED_AMOUNT.clip(lower=1)
    x['SALDO_SECUNDARIO'] = d.SEC_CURRENT_BALANCE
    x['ACTIVAS_SECUNDARIAS'] = d.SEC_ACTIVE_ACCTS
    x['SALDO_POR_ACTIVA'] = (d.PRI_CURRENT_BALANCE + d.SEC_CURRENT_BALANCE) / (
        d.PRI_ACTIVE_ACCTS + d.SEC_ACTIVE_ACCTS).clip(lower=1)
    x['VENCIDAS_RELATIVAS'] = (d.PRI_OVERDUE_ACCTS + d.SEC_OVERDUE_ACCTS) / (
        d.PRI_NO_OF_ACCTS + d.SEC_NO_OF_ACCTS).clip(lower=1)
    x['DESEMBOLSO_PREVIO'] = d.PRI_DISBURSED_AMOUNT + d.SEC_DISBURSED_AMOUNT
    x['DIF_CONSULTAS_APERTURAS'] = d.NO_OF_INQUIRIES - d.NEW_ACCTS_IN_LAST_SIX_MONTHS
    return x.astype('float32')


def proveedor(a, b, y):
    """Cada fila de ajuste obtiene una tasa de otros pliegues, nunca su propia etiqueta.
    Para un proveedor desconocido se usa la media de ajuste. 100 es un peso fijo.
    """
    def tasa(indices, destino):
        hist = pd.DataFrame({'id': a.iloc[indices].to_numpy(), 'y': y[indices]})
        resumen = hist.groupby('id').y.agg(['sum','size'])
        media = hist.y.mean()
        mapa = (resumen['sum'] + 100 * media) / (resumen['size'] + 100)
        return destino.map(mapa).fillna(media).to_numpy()
    out = np.empty(len(a))
    for base, bloque in KFold(5, shuffle=True, random_state=42).split(a):
        out[bloque] = tasa(base, a.iloc[bloque])
    return out, tasa(np.arange(len(a)), b)


def resumen(y, p):
    n = len(y) // 5
    top = np.argsort(-p, kind='stable')[:n]
    return dict(n=len(y), observada=float(y.mean()), estimada=float(p.mean()),
                cupo=n, identificados=int(y[top].sum()), **medir(y,p))


def ejecutar():
    d, _ = cargar_datos()
    a = d.loc[d.FECHA < '2018-09-16']
    b = d.loc[d.FECHA >= '2018-09-16']
    xa, ya, xb, yb, _ = particion(d, '2018-09-16')
    assert xa.index.equals(a.index) and xb.index.equals(b.index)
    ma, mb = financieras(a), financieras(b)
    pa, pb = proveedor(a.SUPPLIER_ID, b.SUPPLIER_ID, ya)
    configs = mejor_por_familia()
    control = b.FECHA.between('2018-09-25', '2018-09-30').to_numpy()
    ventanas = {'septiembre_16_24': b.FECHA.lt('2018-09-25').to_numpy(),
                'septiembre_25_30': control, 'octubre': b.MES.eq('2018-10').to_numpy()}
    pred = {}
    for nombre, fin, prov in [('actual',False,False), ('finanzas',True,False),
                              ('proveedor',False,True), ('ambos',True,True)]:
        x, z = xa.copy(), xb.copy()
        if fin:
            x, z = x.join(ma), z.join(mb)
        if prov:
            x['TASA_PROVEEDOR'], z['TASA_PROVEEDOR'] = pa, pb
        assert np.isfinite(x.values).all() and np.isfinite(z.values).all()
        pred[nombre] = np.mean([crear(k,v['config']).fit(x,ya).predict_proba(z)[:,1].astype(float)
                                for k,v in configs.items()],axis=0)
        print(nombre, 'control', resumen(yb[control],pred[nombre][control]),flush=True)
    # Selección fijada en septiembre. Octubre ya se ha inspeccionado en el proyecto.
    sel = min(pred, key=lambda k: np.mean((yb[control]-pred[k][control])**2))
    resp = {'seleccion_brier_septiembre':sel, 'muestras_ajuste':len(a),
            'proveedores_sin_historial_octubre':int((~b.SUPPLIER_ID.isin(a.SUPPLIER_ID) & ventanas['octubre']).sum())}
    for clave, filas in ventanas.items():
        resp[clave] = {k:resumen(yb[filas],p[filas]) for k,p in pred.items()}
    # Comprobación de estabilidad por día de desembolso en la comparación retrospectiva.
    octu = ventanas['octubre']
    real = yb[octu]
    dif = (real-pred[sel][octu])**2 - (real-pred['actual'][octu])**2
    diario = pd.DataFrame({'fecha':b.FECHA[octu].to_numpy(),'delta':dif}).groupby('fecha').delta.agg(['sum','size'])
    resp['dias_menor_error'] = int((diario['sum']<0).sum())
    resp['dias_octubre'] = len(diario)
    print(json.dumps(resp,indent=2))
    guardar(ROOT/'outputs'/'experimento_interno.json',resp)


if __name__ == '__main__':
    with threadpool_limits(limits=3, user_api='openmp'), threadpool_limits(limits=1,user_api='blas'):
        ejecutar()
