"""Regenera los datos de la versión que se abre en GitHub Pages."""
import json
import base64
import re

from credito.negocio import presentar
from credito.respuestas import prioridades, curva
from credito.analitica import PERIODOS, SEGMENTOS, resumen_historico, cruce_comercial
from credito.datos import EMPLEOS, ROOT
from credito.demo import cargar_demo, exportar_demo
from credito.servicios import ENTRADAS_AMPLIADAS, IMPORTES, DATOS_VEHICULO, EJEMPLO_AMPLIADO, ENTRADA_EJEMPLO, EJEMPLOS_SOLICITUD, ETIQUETAS_METRICAS


def figura_web(figura):
    resultado = json.loads(figura.to_json())
    resultado['layout'].pop('template', None)
    return resultado


def exportar_autonomo():
    """Genera un solo HTML local con las figuras, agregados y parámetros exportados."""
    from plotly.offline import get_plotlyjs

    def recurso(coincidencia):
        ruta = ROOT / 'assets' / coincidencia.group(1)
        return 'data:image/svg+xml;base64,' + base64.b64encode(ruta.read_bytes()).decode('ascii')

    html = (ROOT / 'index.html').read_text(encoding='utf8')
    css = (ROOT / 'assets' / 'style.css').read_text(encoding='utf8')
    css = css.replace('./vehiculo.svg', './assets/vehiculo.svg')
    html = html.replace('<link rel="stylesheet" href="./assets/style.css">', f'<style>{css}</style>')
    html = re.sub(r'\./assets/([a-zA-Z0-9_/-]+\.svg)', recurso, html)
    scripts = [get_plotlyjs()]
    for archivo in ('datos.js', 'modelo.js', 'app.js'):
        html = html.replace(f'<script defer src="./pages/{archivo}"></script>', '')
        codigo = (ROOT / 'pages' / archivo).read_text(encoding='utf8')
        scripts.append(codigo)
    bloques = ''.join('<script>' + re.sub('</script', lambda _: r'<\/script', js, flags=re.I)
                      + '</script>' for js in scripts)
    destino = ROOT / 'outputs' / 'Invoicia.html'
    destino.parent.mkdir(exist_ok=True)
    destino.write_text(html.replace('</body>', bloques + '</body>'), encoding='utf8')
    return destino


def main():
    ruta_demo = exportar_demo()
    historico, servicio = cargar_demo(ruta_demo)
    demo = json.loads(ruta_demo.read_text(encoding='utf-8'))
    if 'negocio' in demo['informe']:
        demo['riesgos'] = presentar(demo['informe'].pop('negocio'))
        riesgo = demo['riesgos']
        demo['curva_neutra'] = figura_web(curva(riesgo['puntos'], None))
        demo['curvas'] = [figura_web(curva(riesgo['puntos'], i)) for i in range(len(riesgo['reglas']))]
    demo.update(
        prioridades={periodo: prioridades(historico, periodo) for periodo in PERIODOS},
        etiquetas={'periodos': PERIODOS, 'segmentos': SEGMENTOS, 'empleos': EMPLEOS},
        campos_formulario={campo: {'etiqueta': ENTRADAS_AMPLIADAS[campo], 'ejemplo': EJEMPLO_AMPLIADO[campo],
                                   'importe': campo in IMPORTES, 'vehiculo': campo in DATOS_VEHICULO}
                           for campo in servicio.campos_ampliados},
        ficha_modelo=servicio.ficha,
        ejemplo_solicitud=ENTRADA_EJEMPLO,
        ejemplos_solicitud=EJEMPLOS_SOLICITUD,
        referencias_explicacion=servicio.referencias_explicacion,
        etiquetas_metricas=ETIQUETAS_METRICAS,
        tendencias={},
    )
    for periodo, grupos in demo['periodos'].items():
        for segmento, datos in grupos.items():
            _, barras, tendencia, _ = resumen_historico(None, periodo, segmento, historico=historico)
            datos['grafico'] = figura_web(barras)
            indicadores, tabla, _ = historico(periodo, segmento)
            cruce, nota = cruce_comercial(tabla, indicadores['tasa'])
            datos['cruce'] = figura_web(cruce)
            datos['nota'] = nota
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
    print(exportar_autonomo())


if __name__ == '__main__':
    main()
