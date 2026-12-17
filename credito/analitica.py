"""Cálculos y figuras del histórico. No depende del servicio de predicción."""
import numpy as np
import pandas as pd

from .datos import EMPLEOS, MORA, TARGET, estado_buro

PERIODOS = {'todos': 'Agosto – octubre 2018', '2018-08': 'Agosto 2018',
            '2018-09': 'Septiembre 2018', '2018-10': 'Octubre 2018'}
SEGMENTOS = {'LTV': 'Porcentaje financiado', 'Empleo': 'Tipo de empleo',
             'Historial': 'Historial crediticio', 'Mora': 'Mora previa',
             'Fabricante': 'Fabricante del vehículo', 'Perfil': 'Empleo e historial crediticio'}


def numero(v):
    return f'{int(v):,}'.replace(',', '.')


def porcentaje(v):
    return f'{100*v:.1f}'.replace('.', ',') + ' %'


def estilo_figura(fig):
    fig.update_layout(
        template='plotly_white', font={'family': 'Segoe UI, Arial', 'color': '#617069', 'size': 12},
        margin={'l': 12, 'r': 48, 't': 30, 'b': 28}, height=300,
        paper_bgcolor='white', plot_bgcolor='white', showlegend=False,
        hoverlabel={'bgcolor': '#173d30', 'font': {'color': 'white', 'size': 13}},
        separators=',.',
    )
    fig.update_xaxes(fixedrange=True, zeroline=False, gridcolor='#edf1ed')
    fig.update_yaxes(fixedrange=True, zeroline=False, gridcolor='#edf1ed')
    return fig


def agrupar_historico(train, periodo, segmento):
    if periodo not in PERIODOS or segmento not in SEGMENTOS:
        raise ValueError('Filtro de histórico desconocido.')
    datos = train if periodo == 'todos' else train.loc[train.MES.eq(periodo)]
    empleo = datos.EMPLOYMENT_TYPE.fillna('Sin dato').replace(EMPLEOS)
    buro = estado_buro(datos.PERFORM_CNS_SCORE)
    etiquetas = {
        'LTV': pd.cut(datos.LTV, [-np.inf, 60, 70, 80, 90, np.inf],
                      labels=['Hasta 60 %', '>60 a 70 %', '>70 a 80 %', '>80 a 90 %', '>90 %']),
        'Empleo': empleo,
        'Historial': buro,
        'Mora': datos[MORA].gt(0).map({True: 'Una o más cuentas', False: 'Ninguna cuenta'}),
        'Perfil': empleo + ' · ' + buro.replace({'Sin historial de buró': 'Sin historial',
                                                  'Con calificación': 'Calificado'}),
    }
    if segmento == 'Fabricante':
        fabricante = datos.MANUFACTURER_ID.astype('string').fillna('Sin dato')
        volumen = fabricante.map(fabricante.value_counts())
        etiquetas[segmento] = ('Fabricante ' + fabricante).where(volumen.ge(100), 'Otros fabricantes')
    tabla = datos.groupby(etiquetas[segmento], observed=True)[TARGET].agg(n='size', incumplimientos='sum', tasa='mean')
    tabla['participacion'] = tabla.n / len(datos)
    if segmento in ('Fabricante', 'Perfil'):
        tabla = tabla.sort_values('n', ascending=False)
    return datos, tabla


def datos_historico(train, periodo, segmento):
    datos, tabla = agrupar_historico(train, periodo, segmento)
    indicadores = {
        'creditos': len(datos),
        'incumplimientos': int(datos[TARGET].sum()),
        'tasa': float(datos[TARGET].mean()),
        'ltv_mediano': float(datos.LTV.median() / 100),
    }
    return indicadores, tabla


def tendencia_mensual(train):
    return train.groupby('MES')[TARGET].agg(n='size', tasa='mean')


def resumen_historico(train, periodo, segmento, *, historico=None):
    from dash import html
    import plotly.graph_objects as go

    from .componentes import tarjeta

    if historico is None:
        indicadores, tabla = datos_historico(train, periodo, segmento)
        mensual = tendencia_mensual(train)
    else:
        indicadores, tabla, mensual = historico(periodo, segmento)
    tasa = indicadores['tasa']
    fig = go.Figure(go.Bar(
        x=tabla.tasa.tolist(), y=tabla.index.astype(str).tolist(), orientation='h',
        marker_color=['#087c71' if t <= tasa else '#4765bd' for t in tabla.tasa], marker_cornerradius=4, width=.48,
        text=[porcentaje(t) for t in tabla.tasa], textposition='outside',
        textfont={'color': '#263b30', 'size': 12}, cliponaxis=False,
        customdata=[[numero(n)] for n in tabla.n],
        hovertemplate='%{y}<br>Incumplimiento: %{x:.1%}<br>Créditos: %{customdata[0]}<extra></extra>',
    ))
    fig.add_vline(x=tasa, line_dash='dot', line_color='#b2702d', line_width=1.5)
    fig.update_xaxes(tickformat='.0%', range=[0, max(.35, tabla.tasa.max() + .09)], dtick=.1)
    fig.update_yaxes(autorange='reversed', automargin=True, showgrid=False)
    tendencia = go.Figure(go.Scatter(
        x=['Agosto', 'Septiembre', 'Octubre'], y=mensual.tasa.tolist(),
        mode='lines+markers+text', fill='tozeroy', fillcolor='rgba(3,154,137,.10)',
        text=[porcentaje(t) for t in mensual.tasa], textposition='top center',
        textfont={'size': 13, 'color': '#254c3a'}, line={'width': 3.5, 'color': '#007e71'},
        marker={'size': [10 if periodo in ('todos', m) else 6 for m in mensual.index],
                'color': '#007e71', 'line': {'width': 3, 'color': 'white'}},
        customdata=[[numero(n)] for n in mensual.n],
        hovertemplate='%{x} 2018<br>Incumplimiento: %{y:.1%}<br>Créditos: %{customdata[0]}<extra></extra>',
    ))
    tendencia.update_yaxes(tickformat='.0%', range=[0, .30], dtick=.05)
    tendencia.update_xaxes(showgrid=False, range=[-.18, 2.18])
    tarjetas = [
        tarjeta('Créditos desembolsados', numero(indicadores['creditos']), 'Operaciones del período'),
        tarjeta('Primera cuota incumplida', numero(indicadores['incumplimientos']), 'Casos observados'),
        tarjeta('Tasa de incumplimiento', porcentaje(tasa), 'Sobre los créditos del período'),
        tarjeta('LTV mediano', porcentaje(indicadores['ltv_mediano']), 'Porcentaje financiado reportado'),
    ]
    filas = [html.Tr([
        html.Td(str(g)), html.Td(numero(r.n)), html.Td(porcentaje(r.participacion)),
        html.Td(numero(r.incumplimientos)), html.Td(porcentaje(r.tasa), className='tasa-celda'),
    ]) for g, r in tabla.iterrows()]
    return tarjetas, estilo_figura(fig), estilo_figura(tendencia), filas
