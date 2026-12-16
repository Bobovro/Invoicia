"""Interfaz de producto. El histórico es real y la evaluación inicia como boceto."""
from dash import Dash, Input, Output, State, ctx, dcc, html

from .analitica import PERIODOS, SEGMENTOS, agrupar_historico, numero, porcentaje, resumen_historico
from .componentes import cabecera, cabecera_panel, campo, etiqueta, grafico, icono
from .datos import EMPLEOS, ROOT, cargar_datos
from .servicios import ServicioBoceto, ServicioEvaluacion, SolicitudCredito

VISTAS = {'historico': 'Dashboard', 'solicitud': 'Evaluar solicitud'}


def resultado_vacio(boceto=True):
    return html.Div([
        html.Div(icono('evaluacion'), className='resultado-icono'),
        html.H3('Una nueva evaluación'),
        html.P('Completa los datos para revisar la solicitud.', className='ayuda'),
        html.Div([html.Span('Probabilidad de incumplimiento'), html.Strong('—'),
                  html.Small('Disponible cuando se conecte el modelo' if boceto else 'Se calcula al revisar la solicitud')], className='probabilidad-pendiente'),
    ], className='resultado-vacio')


def vista_historico():
    return html.Div([
        cabecera('Panorama de cartera', 'Créditos vehiculares · comportamiento de la primera cuota',
                 html.A([icono('mas'), 'Evaluar solicitud'], href='#solicitud', className='boton primario')),
        html.Div([
            html.Div([icono('calendario'), html.Span('Período'),
                      dcc.Dropdown(id='periodo', options=[{'label': n, 'value': v} for v, n in PERIODOS.items()],
                                   value='todos', clearable=False, searchable=False)], className='filtro-periodo'),
            etiqueta('Histórico observado', 'verde'),
        ], className='barra-filtros'),
        html.Div(id='kpis', className='metricas'),
        html.Div([
            html.Article([
                cabecera_panel('Evolución del incumplimiento', 'Referencia de los tres meses · agosto a octubre de 2018'),
                grafico('tendencia'),
                html.Div([html.Span(className='leyenda-punto'), 'Primera cuota no pagada al vencimiento'], className='leyenda'),
            ], className='panel'),
            html.Article([
                cabecera_panel('Incumplimiento por segmento', 'Tasa observada en el período seleccionado'),
                html.Div([html.Label('Comparar por', htmlFor='segmento'),
                    dcc.Dropdown(id='segmento', options=[{'label': n, 'value': v} for v, n in SEGMENTOS.items()],
                                 value='LTV', clearable=False, searchable=False)], className='filtro-segmento'),
                grafico('segmentos'),
                html.Div([html.Span(className='leyenda-linea'), 'Línea punteada: tasa general del período'], className='leyenda'),
            ], className='panel'),
        ], className='graficos-grid'),
        html.Article([
            cabecera_panel('Detalle de segmentos', 'Cantidades y proporciones de la selección actual',
                html.Button([icono('descarga'), 'Exportar CSV'], id='exportar', n_clicks=0, className='boton texto')),
            html.Div(html.Table([
                html.Thead(html.Tr([html.Th(c) for c in ['Segmento', 'Créditos', 'Participación', 'Incumplimientos', 'Tasa']])),
                html.Tbody(id='tabla-segmentos'),
            ]), className='tabla-scroll'), dcc.Download(id='descarga'),
        ], className='panel panel-tabla'),
        html.P('Fuente: train.csv · Una fila por crédito desembolsado. La tasa es incumplimientos / créditos del período. No incluye solicitudes rechazadas.', className='fuente'),
    ])


def vista_solicitud(boceto):
    return html.Div([
        cabecera('Evaluar solicitud', 'Revisa los datos de una solicitud de crédito vehicular.',
                 html.Button([icono('reiniciar'), 'Cargar ejemplo'], id='ejemplo', n_clicks=0, className='boton secundario')),
        html.Div([icono('info'), html.Div([
            html.Strong('Flujo en modo boceto' if boceto else 'Evaluación experimental'),
            html.Span(' Puedes completar y validar el formulario. La estimación de riesgo sigue pendiente.' if boceto
                      else ' El modelo conectado requiere revisión; no decide aprobaciones.'),
        ])], className='nota-boceto'),
        html.Div([
            html.Article([
                html.Div([html.Span('01', className='numero-seccion'), html.Div([
                    html.H2('Datos de la solicitud'), html.P('Ingresa las condiciones del crédito y el tipo de empleo.', className='ayuda'),
                ])], className='titulo-formulario'),
                html.Div([
                    campo('LTV reportado (%)', dcc.Input(id='ltv', type='number', min=.01, max=100, step=.01, placeholder='Ej. 82'),
                          'Porcentaje financiado reportado por la entidad.'),
                    campo('Tipo de empleo', dcc.Dropdown(id='empleo', options=[{'label': v, 'value': k} for k, v in EMPLEOS.items()],
                          placeholder='Selecciona una opción', clearable=False, searchable=False)),
                ], className='formulario'),
                html.Hr(),
                html.Div([html.Span('02', className='numero-seccion'), html.Div([
                    html.H2('Comportamiento crediticio'), html.P('Información disponible al momento de la solicitud.', className='ayuda'),
                ])], className='titulo-formulario'),
                html.Div([
                    campo('Historial crediticio', dcc.Dropdown(id='historial', options=[{'label': 'Con puntaje de buró', 'value': 'si'},
                          {'label': 'Sin historial de buró', 'value': 'no'}], value='si', clearable=False, searchable=False)),
                    campo('Puntaje del buró', dcc.Input(id='puntaje', type='number', min=0, max=890, step=1, placeholder='Ej. 650'),
                          'Sin historial se registra 0 automáticamente.'),
                    campo('Cuentas con mora · últimos 6 meses', dcc.Input(id='mora', type='number', min=0, max=20, step=1, placeholder='Ej. 1'),
                          'Cantidad de cuentas, no meses de atraso.'),
                ], className='formulario'),
                html.Div([html.Span('La revisión no guarda una solicitud.', className='ayuda'),
                          html.Button(['Revisar solicitud', icono('flecha')], id='evaluar', n_clicks=0, className='boton primario')], className='acciones-formulario'),
            ], className='panel panel-formulario'),
            html.Aside([
                cabecera_panel('Resumen de evaluación', 'Solicitud actual', etiqueta('Sin modelo' if boceto else 'Experimento', 'ambar')),
                html.Div(resultado_vacio(boceto), id='resultado', className='resultado', **{'aria-live': 'polite'}),
                html.Div([icono('escudo'), html.P('La evaluación apoyará la revisión de riesgo. La decisión crediticia corresponde al equipo.', className='ayuda')], className='nota-resultado'),
            ], className='panel panel-resultado'),
        ], className='evaluacion-grid'),
    ])


def crear_app(carpeta=ROOT, servicio: ServicioEvaluacion | None = None, *, historico=None):
    train = cargar_datos(carpeta)[0] if historico is None else None
    servicio = servicio if servicio is not None else ServicioBoceto()
    boceto = servicio.modo == 'boceto'
    app = Dash(__name__, title='Invoicia · Créditos vehiculares', assets_folder=str(ROOT / 'assets'),
               update_title=None)
    app.index_string = app.index_string.replace('<html>', '<html lang="es">')
    app.server.config['JSON_AS_ASCII'] = False
    app.layout = html.Div([
        dcc.Location(id='ubicacion', refresh=False), dcc.Store(id='navegacion-ui'),
        html.A('Saltar al contenido', href='#contenido', className='saltar'),
        html.Aside([
            html.A([html.Img(src='/assets/marca.svg', alt='', className='marca'),
                    html.Div([html.Strong('invoicia'), html.Span('Créditos vehiculares')])], href='#historico', className='marca-enlace'),
            html.P('ESPACIO DE ANÁLISIS', className='nav-titulo'),
            html.Nav([html.A([icono(i), html.Span(t)], href='#' + v, id='nav-' + v, className='nav-item')
                      for v, t, i in [('historico', VISTAS['historico'], 'resumen'),
                                      ('solicitud', VISTAS['solicitud'], 'evaluacion')]], **{'aria-label': 'Navegación principal'}),
            html.Div([html.Span(className='sidebar-acento'), html.Strong('Un espacio para entender el riesgo.'),
                      html.P('Explora la cartera y prepara la próxima evaluación.')], className='sidebar-nota'),
            html.Div([html.Div('U', className='avatar'), html.Div([html.Strong('Proyecto UPC'), html.Span('Riesgo y ventas')])], className='sidebar-pie'),
        ], className='sidebar'),
        html.Div([
            html.Header([
                html.Div([html.Span('Espacio de trabajo'), html.Span('/', className='separador'), html.Strong(VISTAS['historico'], id='ruta-actual')], className='breadcrumb'),
                html.Div([etiqueta('Boceto' if boceto else 'Experimental', 'ambar'), html.Span('RETO UPC', className='reto')], className='topbar-estado'),
            ], className='topbar'),
            html.Main([
                html.Section(vista_historico(), id='vista-historico'),
                html.Section(vista_solicitud(boceto), id='vista-solicitud', style={'display': 'none'}),
                html.Footer([html.Span('Invoicia · Prototipo académico'), html.Span('Datos de 2018 · Desarrollo con asistencia de IA')]),
            ], id='contenido', className='contenido'),
        ], className='workspace'),
    ], className='app-shell')

    app.clientside_callback(
        """function(hash) {
            window.scrollTo(0, 0);
            window.setTimeout(function() { window.dispatchEvent(new Event('resize')); }, 150);
            return hash || '#historico';
        }""",
        Output('navegacion-ui', 'data'), Input('ubicacion', 'hash'),
    )

    @app.callback(
        *[Output('vista-' + v, 'style') for v in VISTAS],
        *[Output('nav-' + v, 'className') for v in VISTAS],
        *[Output('nav-' + v, 'aria-current') for v in VISTAS],
        Output('ruta-actual', 'children'), Input('ubicacion', 'hash'),
    )
    def navegar(hash_):
        vista = (hash_ or '').lstrip('#')
        if vista not in VISTAS:
            vista = 'historico'
        return ([{'display': 'block' if vista == v else 'none'} for v in VISTAS]
                + ['nav-item activo' if vista == v else 'nav-item' for v in VISTAS]
                + ['page' if vista == v else None for v in VISTAS] + [VISTAS[vista]])

    @app.callback(Output('kpis', 'children'), Output('segmentos', 'figure'), Output('tendencia', 'figure'),
                  Output('tabla-segmentos', 'children'), Input('periodo', 'value'), Input('segmento', 'value'))
    def actualizar(periodo, segmento):
        return resumen_historico(train, periodo, segmento, historico=historico)

    @app.callback(Output('descarga', 'data'), Input('exportar', 'n_clicks'),
                  State('periodo', 'value'), State('segmento', 'value'), prevent_initial_call=True)
    def exportar(_, periodo, segmento):
        tabla = agrupar_historico(train, periodo, segmento)[1] if historico is None else historico(periodo, segmento)[1]
        tabla = tabla.rename_axis('segmento').reset_index()
        tabla.insert(0, 'periodo', PERIODOS[periodo])
        tabla.insert(1, 'dimension', SEGMENTOS[segmento])
        tabla['fuente'] = 'train.csv'
        tabla['definicion_tasa'] = 'incumplimientos de primera cuota / creditos; proporcion de 0 a 1'
        return dcc.send_data_frame(tabla.to_csv, f'cartera_{periodo}_{segmento}.csv', index=False, encoding='utf-8-sig')

    @app.callback(Output('ltv', 'value'), Output('empleo', 'value'), Output('mora', 'value'),
                  Output('historial', 'value'), Input('ejemplo', 'n_clicks'), prevent_initial_call=True)
    def ejemplo(_):
        return 82, 'Salaried', 1, 'si'

    @app.callback(Output('puntaje', 'value'), Output('puntaje', 'disabled'), Input('historial', 'value'),
                  Input('ejemplo', 'n_clicks'), State('puntaje', 'value'))
    def historial(estado, _, actual):
        if ctx.triggered_id == 'ejemplo':
            return 650, False
        return (0, True) if estado == 'no' else (actual if actual not in [0, None] else None, False)

    @app.callback(Output('resultado', 'children'), Input('evaluar', 'n_clicks'), Input('ltv', 'value'),
                  Input('puntaje', 'value'), Input('empleo', 'value'), Input('mora', 'value'), Input('historial', 'value'))
    def evaluar(_, ltv, score, empleo, mora, historial):
        if ctx.triggered_id != 'evaluar':
            return resultado_vacio(boceto)
        try:
            if historial not in ('si', 'no'):
                raise ValueError('Selecciona el historial crediticio.')
            solicitud = SolicitudCredito(ltv, score, empleo, mora, historial == 'si')
        except ValueError as exc:
            return html.P(str(exc), role='alert', className='error')
        try:
            resultado = servicio.evaluar(solicitud)
        except Exception:
            app.logger.exception('El servicio de evaluación no está disponible.')
            return html.P('No se pudo completar la evaluación. Intenta nuevamente cuando el servicio esté disponible.', role='alert', className='error')
        resumen = html.Dl([
            html.Div([html.Dt('LTV reportado'), html.Dd(porcentaje(ltv / 100))]),
            html.Div([html.Dt('Tipo de empleo'), html.Dd(EMPLEOS[empleo])]),
            html.Div([html.Dt('Puntaje de buró'), html.Dd(numero(score) if historial == 'si' else 'Sin historial')]),
            html.Div([html.Dt('Cuentas con mora'), html.Dd(numero(mora))]),
        ], className='solicitud-resumen')
        if resultado.estado == 'pendiente':
            return html.Div([
                etiqueta('Datos revisados', 'verde'), html.H3('Solicitud lista para el siguiente paso'),
                resumen, html.Div([html.Span('Probabilidad de incumplimiento'), html.Strong('—'),
                    html.Small('Modelo pendiente')], className='probabilidad-pendiente'),
                html.P(resultado.mensaje, className='ayuda'),
            ])
        return html.Div([
            etiqueta('Estimación experimental', 'ambar'),
            html.Div([html.Span('Probabilidad de incumplimiento'), html.Strong(porcentaje(resultado.probabilidad))], className='probabilidad-pendiente'),
            html.P(resultado.mensaje, className='ayuda'), resumen,
            html.P('Modelo: ' + (resultado.version or 'No informado'), className='fuente'),
            *[html.P(a, className='aviso') for a in resultado.advertencias],
        ])

    return app
