"""Exporta el histórico agregado y el modelo para mostrar Invoicia en la web."""
import json
from pathlib import Path

import pandas as pd

from .analitica import PERIODOS, SEGMENTOS, datos_historico, tendencia_mensual
from .datos import ROOT, cargar_datos
from .negocio import escenarios_locales
from .servicios import ServicioModeloComparado, ServicioModeloPortable


def exportar_demo(carpeta=ROOT):
    carpeta = Path(carpeta)
    servicio = ServicioModeloComparado(carpeta / 'artifacts', carpeta / 'train.csv')
    train, _ = cargar_datos(carpeta)
    periodos = {}
    for periodo in PERIODOS:
        periodos[periodo] = {}
        for segmento in SEGMENTOS:
            indicadores, tabla = datos_historico(train, periodo, segmento)
            periodos[periodo][segmento] = {
                'indicadores': indicadores,
                'segmentos': tabla.to_dict(orient='split'),
            }

    demo = {
        'version': 1,
        'periodos': periodos,
        'mensual': tendencia_mensual(train).to_dict(orient='split'),
        'modelo': servicio.modelo,
        'informe': {campo: servicio.informe[campo] for campo in (
            'elegido', 'calibracion_octubre', 'rangos', 'escenarios_octubre', 'revision_20_octubre', 'protocolo_activo', 'referencia_activa', 'alternativas_octubre')
                    if campo in servicio.informe},
    }
    demo['informe']['metricas_validacion'] = servicio.metricas_validacion
    negocio = escenarios_locales(train, servicio, carpeta)
    if negocio:
        demo['informe']['negocio'] = negocio
    contenido = json.dumps(demo, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    ruta = carpeta / 'artifacts' / 'invoicia_demo.json'
    ruta.write_text(contenido, encoding='utf-8')
    return ruta


def cargar_demo(ruta):
    demo = json.loads(Path(ruta).read_text(encoding='utf-8'))
    if demo['version'] != 1:
        raise ValueError('La versión del archivo de demo no es compatible.')

    mensual = pd.DataFrame(**demo['mensual'])

    def historico(periodo, segmento):
        registro = demo['periodos'][periodo][segmento]
        return registro['indicadores'], pd.DataFrame(**registro['segmentos']), mensual

    servicio = ServicioModeloPortable(demo['modelo'], demo['informe'])
    return historico, servicio


if __name__ == '__main__':
    print(exportar_demo())
