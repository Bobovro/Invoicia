"""Escenarios retrospectivos. Al navegador solo se envían resúmenes agregados."""
from pathlib import Path
import re

import numpy as np

from .analitica import numero, porcentaje
from .datos import MONTO, TARGET
from .modelo_portable import huella, predecir_portable


def resumen_regla(nombre, alerta, y, montos, corte=None):
    libres = ~alerta
    n, total = int(libres.sum()), int(montos.sum())
    monto = int(montos[libres].sum())
    vp = int(y[alerta].sum())
    fp = int(alerta.sum()) - vp
    tasa = float(y[libres].mean()) if n else None
    return dict(nombre=nombre, corte=corte, creditos=n, proporcion=n/len(y),
                monto=monto, fraccion_monto=monto/total, tasa=tasa,
                detectados=vp, falsas=fp, pendientes=int(y.sum())-vp,
                precision=vp/(vp+fp) if vp+fp else None, sensibilidad=vp/int(y.sum()))


def simular(y, montos, p, corte, reglas):
    if (len(y) != len(p) or len(y) != len(montos) or not np.isfinite(p).all()
            or not np.isfinite(montos).all() or (montos <= 0).any() or not y.sum()):
        raise ValueError('Revisar las probabilidades, montos y etiquetas de octubre.')
    escenarios = [resumen_regla('Sin alertas', np.zeros(len(p), dtype=bool), y, montos)]
    for fila in reglas:
        umbral = fila['umbral']
        if umbral is None:
            continue
        alerta = p >= umbral
        if int((~alerta).sum()) != fila['creditos'] or int(y[~alerta].sum()) != fila['incumplimientos']:
            raise ValueError('Los escenarios de octubre no coinciden con la evaluación del modelo.')
        escenarios.append(resumen_regla(f"{fila['referencia']*100:.0f} % sin alerta en septiembre",
                                        alerta, y, montos, umbral))
    # Referencia del equipo, ajustada retrospectivamente. Nunca alimenta el formulario.
    exploratorio = 0.2226675145792907
    escenarios.append(resumen_regla('Exploratorio de octubre', p >= exploratorio, y, montos, exploratorio))
    escenarios.append(resumen_regla('Umbral del modelo', p >= corte, y, montos, corte))
    cupo = np.zeros(len(p), dtype=bool)
    cupo[np.argsort(-p, kind='stable')[:int(.2*len(y))]] = True
    escenarios.append(resumen_regla('Revisar el 20 % de mayor riesgo', cupo, y, montos))
    return dict(reglas=escenarios, activa=len(escenarios)-2, n=len(y), total=int(montos.sum()),
                observada=float(y.mean()), estimada=float(p.mean()))


def escenarios_locales(train, servicio, carpeta):
    informe = getattr(servicio, 'informe', {})
    if 'negocio' in informe:
        return informe['negocio']
    if train is None or 'estudio_final' not in informe:
        return None
    # Recuperar las probabilidades originales verificadas, sin depender del orden de otro CSV.
    import json
    ruta = Path(carpeta) / 'artifacts' / 'final'
    octubre = train.loc[train.MES.eq('2018-10')]
    ganador = informe['estudio_final']['ganador']
    p = None
    if all((ruta / f).exists() for f in ('ajuste.json', 'predicciones.npz')):
        meta = json.loads((ruta/'ajuste.json').read_text(encoding='utf8'))
        if (meta['train'] == informe['train_sha256'] and ganador in meta['plan']
                and meta['paquetes'][list(meta['plan']).index(ganador)] == informe['modelo_sha256']
                and huella(ruta/'predicciones.npz') == meta['predicciones']):
            meses = train.loc[train.FECHA >= '2018-09-16', 'MES']
            with np.load(ruta/'predicciones.npz') as archivo:
                p = archivo[ganador][meses.eq('2018-10').to_numpy()]
    if p is None:
        p = predecir_portable(servicio.modelo, octubre)
    resultado = simular(octubre[TARGET].to_numpy(), octubre[MONTO].to_numpy(), p,
                        servicio.metricas_validacion['umbral'], servicio.escenarios)
    real = informe['octubre_retrospectivo'][informe['elegido']]
    activa = resultado['reglas'][resultado['activa']]
    if (activa['detectados'], activa['falsas']) != (real['vp'], real['fp']):
        raise ValueError('Las alertas no coinciden con la evaluación de octubre.')
    return resultado


def pct(x):
    return '—' if x is None else f'{100*x:.2f}'.replace('.', ',') + ' %'


def presentar(datos):
    """La web y Dash usan los mismos textos, cantidades y denominadores."""
    salida = []
    nombres = {'40': 'Conservadora', '55': 'Moderada', '70': 'Expansión',
               '85': 'Expansión alta', '95': 'Expansión máxima'}
    actual = datos['reglas'][datos['activa']]['creditos']
    for r in datos['reglas']:
        nombre = r['nombre']
        # Admitir también demos generadas con las etiquetas anteriores.
        meta = re.fullmatch(r'(?:Objetivo del )?([0-9]+) ?%(?: sin alerta)? en septiembre', nombre)
        if meta:
            nombre = nombres.get(meta[1], 'Meta') + ' · ' + meta[1] + ' % sin alerta en septiembre'
        elif nombre == 'Umbral del modelo':
            nombre = 'Regla actual del modelo'
        elif nombre == 'Sin alertas':
            nombre = 'Sin revisión'
        elif nombre == 'Exploratorio de octubre':
            nombre = 'Exploratorio · Solo comparación'
        corte = pct(r['corte'])
        titulo = nombre
        barras = [
            ('Créditos sin alerta', numero(r['creditos']), r['proporcion']),
            ('Monto sin alerta', numero(r['monto']), r['fraccion_monto']),
            ('Incumplimiento sin alerta', numero(r['pendientes']) + ' casos', r['tasa']),
        ]
        alertas = [('En revisión', numero(r['detectados'] + r['falsas'])),
                   ('Impagos detectados', numero(r['detectados'])),
                   ('Falsas alertas', numero(r['falsas'])),
                   ('Precisión', pct(r['precision'])), ('Sensibilidad', pct(r['sensibilidad']))]
        lectura = (f"Quedarían sin alerta {numero(r['creditos'])} créditos ({porcentaje(r['proporcion'])}). "
                   f"El {porcentaje(r['tasa'])} incumplió la primera cuota, frente al "
                   f"{porcentaje(datos['observada'])} de toda la cartera de octubre.") if r['tasa'] is not None else 'Sin créditos libres de alerta.'
        if r['nombre'] == 'Exploratorio de octubre':
            lectura += ' Este umbral se ajustó con los resultados del mismo mes. Solo sirve para explorar.'
        # Mínimo ingresable, en centésimas de punto porcentual, sin redondear la tasa a la baja.
        n = r['creditos']
        minimo = (r['pendientes'] * 10000 + n - 1) // n if n else None
        estrategia = nombre.split(' · ')[0]
        if r['corte'] is not None:
            estrategia += f" · Revisar desde {corte} de riesgo individual"
        diferencia = n - actual
        cambio = (f"{numero(abs(diferencia))} créditos {'más' if diferencia > 0 else 'menos'} sin alerta "
                  "que con la regla actual.") if diferencia else 'Coincide con la regla actual del modelo.'
        salida.append(dict(titulo=titulo, lectura=lectura, estrategia=estrategia, cambio=cambio,
                            minimo=minimo, automatico=r['nombre'] != 'Exploratorio de octubre', cantidad=n,
                            resumen=[['Sin alerta', numero(n)], ['En revisión', numero(datos['n']-n)],
                                     ['Impago sin alerta', pct(r['tasa'])]], barras=[(a,b,pct(x),100*(x or 0)) for a,b,x in barras],
                            alertas=alertas, fila=[nombre, corte, numero(r['creditos']),
                            pct(r['proporcion']), numero(r['monto']), pct(r['fraccion_monto']), pct(r['tasa'])]))
    puntos = [dict(x=r['proporcion'], y=r['tasa'], nombre=f['titulo'], automatico=f['automatico'])
              for r, f in zip(datos['reglas'], salida)]
    return dict(reglas=salida, activa=datos['activa'], puntos=puntos,
                universo=f"Octubre de 2018 · {numero(datos['n'])} créditos · {numero(datos['total'])} desembolsados",
                calibracion=f"El modelo estimó un riesgo medio de {pct(datos['estimada'])}. "
                            f"El incumplimiento observado fue del {pct(datos['observada'])}.")


def elegir_escenario(reglas, texto):
    """Límite del grupo en porcentaje, con coma o punto y hasta dos decimales."""
    valor = str(texto).strip().replace(',', '.')
    if not re.fullmatch(r'[0-9]{1,3}(?:[.][0-9]{1,2})?', valor) or float(valor) > 100:
        return None, None
    limite = round(float(valor) * 100)
    aptos = (i for i, r in enumerate(reglas) if r['automatico'] and r['minimo'] is not None
             and r['minimo'] <= limite)
    elegido = max(aptos, key=lambda i: reglas[i]['cantidad'], default=None)
    return elegido, limite / 100
