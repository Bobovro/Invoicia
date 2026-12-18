"""Conclusiones reproducibles a partir de las mismas tablas de Dash y Pages."""
import plotly.graph_objects as go

from .analitica import estilo_figura, numero, porcentaje

DIMENSIONES = {'Perfil': 'Perfil del cliente', 'Fabricante': 'Fabricante',
               'LTV': 'Inicial estimada', 'Monto': 'Monto desembolsado'}
INICIAL = {'Hasta 60 %': '40 % o más', '>60 a 70 %': '30 % a menos de 40 %',
           '>70 a 80 %': '20 % a menos de 30 %', '>80 a 90 %': '10 % a menos de 20 %',
           '>90 %': 'Menos de 10 %'}


def prioridades(historico, periodo):
    tarjetas = []
    for dimension, titulo in DIMENSIONES.items():
        indicadores, tabla, _ = historico(periodo, dimension)
        tasa = indicadores['tasa']
        grupos = tabla.loc[(tabla.participacion >= .03) & (tabla.index != 'Otros fabricantes')]
        grupos = grupos.sort_values(['tasa', 'n'], ascending=[True, False])
        def describir(filas):
            if filas.empty:
                return None
            fila = filas.iloc[0]
            nombre = INICIAL[str(fila.name)] if dimension == 'LTV' else str(fila.name)
            return [nombre, porcentaje(fila.tasa), numero(fila.n) + ' créditos']
        tarjetas.append(dict(titulo=titulo, bajo=describir(grupos[grupos.tasa < tasa]),
                             alto=describir(grupos[grupos.tasa > tasa].iloc[::-1])))
    return dict(tarjetas=tarjetas, referencia=(
        f"El {porcentaje(tasa)} de los {numero(indicadores['creditos'])} créditos del período incumplió. "
        "Cada columna compara grupos de una sola dimensión con ese promedio."))


def curva(puntos, activo, limite=None):
    """Los puntos son escenarios discretos, sin interpolar tasas garantizadas."""
    visibles = sorted((i for i, p in enumerate(puntos) if p['y'] is not None and p['automatico']), key=lambda i: puntos[i]['x'])
    fig = go.Figure(go.Scatter(
        x=[puntos[i]['x'] for i in visibles], y=[puntos[i]['y'] for i in visibles],
        text=[puntos[i]['nombre'] for i in visibles], mode='lines+markers',
        line=dict(color='#9bc5c3', width=2),
        marker=dict(size=[16 if i == activo else 9 for i in visibles],
                    color=['#006b5d' if i == activo else '#86afba' for i in visibles],
                    opacity=1, line=dict(color='white', width=1.5)),
        hovertemplate='%{text}<br>Sin alerta %{x:.2%}<br>Impago %{y:.2%}<extra></extra>'))
    estilo_figura(fig)
    fig.update_xaxes(title_text='Créditos sin alerta', tickformat='.0%', automargin=True)
    fig.update_yaxes(title_text='Impago observado', tickformat='.0%', automargin=True)
    if limite is not None:
        fig.add_hline(y=limite/100, layer='below', line_dash='dot', line_width=2, line_color='#bd621d')
    fig.update_layout(height=245, margin=dict(l=54, r=20, t=14, b=44))
    return fig
