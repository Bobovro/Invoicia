"""Regenera los datos de la versión que se abre en GitHub Pages."""
import json

from credito.analitica import PERIODOS, SEGMENTOS, resumen_historico
from credito.datos import EMPLEOS, ROOT
from credito.demo import cargar_demo, exportar_demo


def figura_web(figura):
    resultado = json.loads(figura.to_json())
    resultado['layout'].pop('template', None)
    return resultado


def main():
    ruta_demo = exportar_demo()
    historico, _ = cargar_demo(ruta_demo)
    demo = json.loads(ruta_demo.read_text(encoding='utf-8'))
    demo.update(
        etiquetas={'periodos': PERIODOS, 'segmentos': SEGMENTOS, 'empleos': EMPLEOS},
        tendencias={},
    )
    for periodo, grupos in demo['periodos'].items():
        for segmento, datos in grupos.items():
            _, barras, tendencia, _ = resumen_historico(None, periodo, segmento, historico=historico)
            datos['grafico'] = figura_web(barras)
            if periodo not in demo['tendencias']:
                tendencia.update_layout(margin={'l': 42, 'r': 26})
                tendencia.update_xaxes(range=[-.18, len(tendencia.data[0].x) - 1 + .18])
                demo['tendencias'][periodo] = figura_web(tendencia)

    ruta_web = ROOT / 'pages' / 'datos.js'
    contenido = json.dumps(demo, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    ruta_web.write_text(
        '// Generado por exportar_pages.py. Contiene agregados y parámetros del modelo.\n'
        f'window.INVOICIA = {contenido};\n',
        encoding='utf-8',
    )
    print(ruta_web)


if __name__ == '__main__':
    main()
