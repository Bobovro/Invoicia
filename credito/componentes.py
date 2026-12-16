"""Piezas de presentación compartidas por las vistas de Dash."""
from dash import dcc, html


def icono(nombre, clase=''):
    return html.Img(src=f'/assets/icons/{nombre}.svg', alt='', className=f'icono {clase}')


def etiqueta(texto, tono='neutro'):
    return html.Span([html.Span(className='estado-punto'), texto], className=f'estado {tono}')


def tarjeta(titulo, valor, nota=''):
    return html.Article([
        html.P(titulo, className='metrica-nombre'),
        html.Strong(valor, className='metrica-valor'),
        html.Small(nota),
    ], className='metrica')


def campo(titulo, control, ayuda=''):
    ayuda_id = control.id + '-ayuda'
    return html.Div([
        html.Label(titulo, htmlFor=control.id), control,
        html.Small(ayuda, id=ayuda_id) if ayuda else None,
    ], className='campo')


def grafico(id_):
    return dcc.Graph(id=id_, config={'displayModeBar': False, 'responsive': True}, className='grafico')


def cabecera(titulo, descripcion, accion=None):
    return html.Div([
        html.Div([html.H1(titulo), html.P(descripcion, className='descripcion')]), accion,
    ], className='cabecera-vista')


def cabecera_panel(titulo, descripcion, extra=None):
    return html.Div([
        html.Div([html.H2(titulo), html.P(descripcion, className='ayuda')]), extra,
    ], className='cabecera-panel')
