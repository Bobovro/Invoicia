"""Cartera y calificación de créditos vehiculares."""
from dash import Dash, Input, Output, State, ctx, dcc, html

from .analitica import PERIODOS, SEGMENTOS, agrupar_historico, numero, porcentaje, resumen_historico
from .componentes import cabecera, cabecera_panel, campo, etiqueta, grafico, icono
from .datos import (CONSULTAS, CUENTAS_PRIMARIAS, EMPLEOS, HISTORIAL_MESES, MONTO, ROOT,
                    VENCIDAS_PRIMARIAS, cargar_datos)
from .datos import ACTIVAS, COSTO, CUOTA, FABRICANTE, LIMITE, NUEVAS, CODIGOS_FABRICANTE
from .variables_avanzadas import SALDO, SUCURSAL, EDAD_CUENTAS, SECUNDARIAS, VENCIDAS_SEC
from .servicios import (PROVEEDOR, ENTRADAS_AMPLIADAS, DATOS_VEHICULO, IMPORTES, EJEMPLO_AMPLIADO, ETIQUETAS_METRICAS, ServicioBoceto, ServicioEvaluacion,
                        SolicitudCredito, valor_entendido)

VISTAS = {'historico': 'Cartera', 'solicitud': 'Calificar solicitud'}


def resultado_vacio(boceto=True):
    return html.Div([
        html.Div(className='vehiculo'),
        html.H3('Solicitud sin calcular'),
        html.P('Completa los datos y pulsa «Calcular riesgo» para consultar el resultado.' if not boceto
               else 'Completa los datos para revisar la solicitud.', className='ayuda'),
    ], className='resultado-vacio')


def riesgo_visual(resultado):
    p, corte = resultado.probabilidad, resultado.umbral
    barra = None if corte is None else html.Div([
        html.Div([html.I(style={'width': f'{100*p}%'}),
                  html.B(style={'left': f'{100*corte}%'})], className='escala'),
        html.Div([html.Span('0 %'), html.Span('Umbral ' + porcentaje(corte)), html.Span('100 %')],
                 className='marcas'),
    ])
    return html.Div([html.Span('Riesgo de impago de la primera cuota'),
                     html.Strong(porcentaje(p)), barra], className='medidor')


def referencia_historica(tramo):
    if not tramo:
        return None
    return html.Div([
        html.Strong('Qué ocurrió en octubre de 2018'),
        html.P(f"De {numero(tramo['n'])} créditos con riesgo estimado entre {porcentaje(tramo['desde'])} y "
               f"{porcentaje(tramo['hasta'])}, el {porcentaje(tramo['real'])} incumplió. "
               f"El promedio estimado fue {porcentaje(tramo['predicha'])}."),
    ], className='referencia')


def regla_simulada(resultado):
    if resultado.umbral is None:
        return None
    estado = 'Cumple el criterio simulado' if resultado.bajo_umbral else 'Rechazado en la simulación'
    comparacion = 'está por debajo' if resultado.bajo_umbral else 'alcanza o supera'
    riesgo = f'{100 * resultado.probabilidad:.2f}'.replace('.', ',') + ' %'
    umbral = f'{100 * resultado.umbral:.2f}'.replace('.', ',') + ' %'
    estilo = 'cumple' if resultado.bajo_umbral else 'fuera-criterio'
    return html.Div([
        html.H3(estado),
        html.P(f'La probabilidad estimada de {riesgo} {comparacion} el umbral de {umbral}.'),
    ], className=f'clasificacion-caso {estilo}')


def explicar_contrastes(contrastes):
    filas = [html.Tr([
        html.Th(campo, scope='row'), html.Td(referencia),
        html.Td(f'{cambio:+.1f}'.replace('.', ',') + ' pp')
    ]) for campo, referencia, cambio in contrastes]
    return html.Div([
        html.H3('Factores del resultado'),
        html.P('Cada fila cambia el dato indicado por su referencia ilustrativa manteniendo los demás datos. '
               'Un cambio positivo indica mayor riesgo con el valor ingresado.', className='ayuda'),
        html.Div(html.Table([
            html.Thead(html.Tr([html.Th(t, scope='col') for t in ['Dato', 'Referencia', 'Cambio']])),
            html.Tbody(filas),
        ]), className='tabla-scroll') if filas else html.P(
            'Los contrastes con la referencia son menores a 0,05 puntos porcentuales.',
            className='ayuda'),
    ], className='explicacion-caso')


def panel_metricas(metricas, calibracion=''):
    return html.Details([
        html.Summary('Métricas del modelo en octubre de 2018'),
        html.P('Resultados de toda la evaluación retrospectiva. El umbral de alerta se fijó con datos de septiembre.',
               className='ayuda'),
        html.P(calibracion, className='ayuda') if calibracion else None,
        html.Dl([html.Div([html.Dt(etiqueta), html.Dd(
            porcentaje(metricas[campo]) if campo in ('accuracy', 'precision', 'recall')
            else f'{metricas[campo]:.3f}'.replace('.', ',')
        )]) for campo, etiqueta in ETIQUETAS_METRICAS.items() if campo in metricas], className='solicitud-resumen'),
    ], className='detalle-caso')

def tabla_escenarios(escenarios):
    if not escenarios:
        return None
    columnas = ['Regla de revisión', 'Umbral de alerta', 'Créditos retenidos',
                '% del total', 'Tasa observada']
    filas = []
    for fila in escenarios:
        regla = 'Toda la cartera' if fila['umbral'] is None else porcentaje(fila['referencia']) + ' objetivo en septiembre'
        corte = '—' if fila['umbral'] is None else porcentaje(fila['umbral'])
        tasa = '—' if fila['tasa'] is None else porcentaje(fila['tasa'])
        filas.append(html.Tr([html.Td(regla), html.Td(corte), html.Td(numero(fila['creditos'])),
                              html.Td(porcentaje(fila['retencion'])), html.Td(tasa, className='tasa-celda')]))
    return html.Article([
        cabecera_panel('Volumen y riesgo por umbral', 'Simulación retrospectiva de los desembolsos de octubre de 2018'),
        html.Div(html.Table([html.Thead(html.Tr([html.Th(col) for col in columnas])),
                             html.Tbody(filas)]), className='tabla-scroll'),
        html.P('Se excluyen del volumen simulado los créditos cuyo riesgo estimado alcanza el umbral. '
               'La tasa se calcula con los incumplimientos observados en el grupo retenido.', className='fuente'),
    ], className='panel panel-tabla escenarios-panel')


def vista_historico(escenarios=()):
    return html.Div([
        cabecera('Cartera vehicular', 'Volumen de créditos y cumplimiento de la primera cuota.',
                 html.A([icono('mas'), 'Calificar solicitud'], href='#solicitud', className='boton primario')),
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
            cabecera_panel('Detalle de segmentos', 'Volumen y tasa observada por grupo. Códigos de fabricante según la fuente.',
                html.Button([icono('descarga'), 'Exportar CSV'], id='exportar', n_clicks=0, className='boton texto')),
            html.Div(html.Table([
                html.Thead(html.Tr([html.Th(c) for c in ['Segmento', 'Créditos', 'Participación', 'Incumplimientos', 'Tasa']])),
                html.Tbody(id='tabla-segmentos'),
            ]), className='tabla-scroll'), dcc.Download(id='descarga'),
        ], className='panel panel-tabla'),
        html.P('Fuente: train.csv · Una fila por crédito desembolsado. Fabricantes con menos de 100 créditos se agrupan en Otros fabricantes.', className='fuente'),
        tabla_escenarios(escenarios),
    ])


def vista_solicitud(boceto, campos_ampliados=(), ficha=(), sucursales=None, algoritmo="Gradient Boosting", proveedores=None):
    def extra(c):
        if c == PROVEEDOR:
            return campo('Proveedor del vehículo', dcc.Dropdown(id=c, options=[
                {'label': 'Sin proveedor conocido', 'value': 0},
                *[{'label': f'Proveedor {k}', 'value': int(k)} for k in sorted(proveedores['tasas'], key=int)]
            ], value=0, clearable=False, placeholder='Busca el código del proveedor'),
                         'Si el código no aparece, usa «Sin proveedor conocido».')
        if c == SUCURSAL:
            return campo('Sucursal de origen', dcc.Dropdown(id=c, options=[
                {'label': 'Sin sucursal conocida', 'value': 0},
                *[{'label': f'Sucursal {k}', 'value': int(k)} for k in sorted(sucursales['tasas'],key=int)]
            ], clearable=False, placeholder='Selecciona la sucursal'))
        if c == FABRICANTE:
            return campo('Fabricante', dcc.Dropdown(id=c, options=[
                {'label': f'Fabricante {codigo}', 'value': codigo} for codigo in CODIGOS_FABRICANTE
            ] + [{'label': 'Otro fabricante', 'value': 999}], clearable=False, placeholder='Selecciona un código'))
        return campo(ENTRADAS_AMPLIADAS[c], dcc.Input(
            id=c, type='number', min=None if c == SALDO else .01 if c in (MONTO, COSTO) else 0,
            step='any' if c in IMPORTES else 1, placeholder=f'Ej. {EJEMPLO_AMPLIADO[c]}'))

    return html.Div([
        cabecera('Calificar solicitud', 'Estima el riesgo de impago de la primera cuota.',
                 html.Button([icono('reiniciar'), 'Cargar ejemplo'], id='ejemplo', n_clicks=0, className='boton secundario')),
        html.P('Modo sin modelo. Solo se revisan los campos.', className='nota-boceto') if boceto else None,
        html.Div([
            html.Article([
                html.Div([html.Span('01', className='numero-seccion'), html.Div([
                    html.H2('Crédito y vehículo'),
                ])], className='titulo-formulario'),
                html.Div([
                    *[extra(c) for c in DATOS_VEHICULO if c in campos_ampliados],
                    campo('LTV reportado (%)', dcc.Input(id='ltv', type='number', min=.01, max=100, step=.01, placeholder='Ej. 82')),
                    campo('Tipo de empleo', dcc.Dropdown(id='empleo', options=[{'label': v, 'value': k} for k, v in EMPLEOS.items()],
                          placeholder='Selecciona una opción', clearable=False, searchable=False)),
                ], className='formulario'),
                html.Hr(),
                html.Div([html.Span('02', className='numero-seccion'), html.Div([
                    html.H2('Historial de crédito'),
                ])], className='titulo-formulario'),
                html.Div([
                    campo('Historial crediticio', dcc.Dropdown(id='historial', options=[{'label': 'Con puntaje de buró', 'value': 'si'},
                          {'label': 'Sin historial de buró', 'value': 'no'},
                          {'label': 'Buró sin calificación', 'value': 'no-calificado'}], value='si', clearable=False, searchable=False)),
                    campo('Puntaje del buró', dcc.Input(id='puntaje', type='number', min=0, max=890, step=1, placeholder='300 a 890')),
                    campo('Cuentas con mora en 6 meses', dcc.Input(id='mora', type='number', min=0, max=20, step=1, placeholder='Ej. 1')),
                    *[extra(c) for c in campos_ampliados if c not in DATOS_VEHICULO and c not in
                      (CUENTAS_PRIMARIAS, VENCIDAS_PRIMARIAS, ACTIVAS, CUOTA, LIMITE, SALDO)],
                ], className='formulario'),
                html.Div([
                    html.Hr(),
                    html.Div([html.Span('03', className='numero-seccion'), html.H2('Cuentas primarias')],
                             className='titulo-formulario'),
                    html.Div([extra(c) for c in (CUENTAS_PRIMARIAS, ACTIVAS, VENCIDAS_PRIMARIAS, CUOTA, LIMITE, SALDO)
                              if c in campos_ampliados], className='formulario'),
                ]) if CUENTAS_PRIMARIAS in campos_ampliados else None,
                html.Div([html.Span('La revisión no guarda una solicitud.', className='ayuda'),
                          html.Button(['Calcular riesgo', icono('flecha')], id='evaluar', n_clicks=0, className='boton primario')], className='acciones-formulario'),
            ], className='panel panel-formulario'),
            html.Aside([
                cabecera_panel('Perfil de riesgo', 'Primera cuota', etiqueta('Sin modelo' if boceto else algoritmo, 'verde')),
                html.Div(resultado_vacio(boceto), id='resultado', className='resultado', **{'aria-live': 'polite'}),
                html.Div([icono('escudo'), html.P('Simulación académica. La decisión final corresponde al equipo de riesgos.', className='ayuda')], className='nota-resultado'),
            ], className='panel panel-resultado'),
        ], className='evaluacion-grid'),
        html.Details([
            html.Summary('Cómo funciona el modelo'),
            html.Dl([html.Div([html.Dt(titulo), html.Dd(texto)]) for titulo, texto in ficha]),
        ], className='panel ficha-modelo') if ficha else None,
    ])


def crear_app(carpeta=ROOT, servicio: ServicioEvaluacion | None = None, *, historico=None):
    train = cargar_datos(carpeta)[0] if historico is None else None
    servicio = servicio if servicio is not None else ServicioBoceto()
    boceto = servicio.modo == 'boceto'
    campos_ampliados = getattr(servicio, 'campos_ampliados', ())
    modelo = getattr(servicio, 'modelo', None)
    parametros = modelo if isinstance(modelo, dict) else {}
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

            html.Nav([html.A([icono(i), html.Span(t)], href='#' + v, id='nav-' + v, className='nav-item')
                      for v, t, i in [('historico', VISTAS['historico'], 'resumen'),
                                      ('solicitud', VISTAS['solicitud'], 'evaluacion')]], **{'aria-label': 'Navegación principal'}),
            html.Div([html.Div('U', className='avatar'), html.Div([html.Strong('UPC'), html.Span('Riesgos y ventas')])], className='sidebar-pie'),
        ], className='sidebar'),
        html.Div([
            html.Span(VISTAS['historico'], id='ruta-actual', hidden=True),
            html.Main([
                html.Section(vista_historico(getattr(servicio, 'escenarios', ())), id='vista-historico'),
                html.Section(vista_solicitud(boceto, campos_ampliados, getattr(servicio, 'ficha', ()),
                                             parametros.get('sucursales'), parametros.get('nombre', 'Gradient Boosting'),
                                             parametros.get('proveedores')),
                             id='vista-solicitud', style={'display': 'none'}),
                html.Footer([html.Span('Invoicia · Créditos vehiculares'), html.Span('Datos de 2018 · Desarrollo con asistencia de IA')]),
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
                  Output('historial', 'value'), *[Output(c, 'value') for c in campos_ampliados],
                  Input('ejemplo', 'n_clicks'), prevent_initial_call=True)
    def ejemplo(_):
        return 82, 'Salaried', 1, 'si', *(EJEMPLO_AMPLIADO[c] for c in campos_ampliados)

    @app.callback(Output('puntaje', 'value'), Output('puntaje', 'disabled'), Input('historial', 'value'),
                  Input('ejemplo', 'n_clicks'), State('puntaje', 'value'))
    def historial(estado, _, actual):
        if ctx.triggered_id == 'ejemplo':
            return 650, False
        if estado == 'no':
            return 0, True
        if estado == 'no-calificado':
            return 11, True
        return (actual if actual not in [0, 11, None] else None, False)

    @app.callback(Output('resultado', 'children'), Input('evaluar', 'n_clicks'), Input('ltv', 'value'),
                  Input('puntaje', 'value'), Input('empleo', 'value'), Input('mora', 'value'),
                  Input('historial', 'value'), *[Input(c, 'value') for c in campos_ampliados])
    def evaluar(_, ltv, score, empleo, mora, historial, *extras):
        if ctx.triggered_id != 'evaluar':
            return resultado_vacio(boceto)
        try:
            if historial not in ('si', 'no', 'no-calificado'):
                raise ValueError('Selecciona el historial crediticio.')
            if historial == 'si' and (score is None or score < 300):
                raise ValueError('Ingresa un puntaje de buró entre 300 y 890.')
            valores = dict(zip(campos_ampliados, extras))
            solicitud = SolicitudCredito(ltv, score, empleo, mora, historial != 'no',
                                         valores.get(CONSULTAS), valores.get(HISTORIAL_MESES), valores.get(MONTO),
                                         valores.get(CUENTAS_PRIMARIAS), valores.get(VENCIDAS_PRIMARIAS),
                                         valores.get(COSTO), valores.get(FABRICANTE), valores.get(ACTIVAS),
                                         valores.get(NUEVAS), valores.get(CUOTA), valores.get(LIMITE),
                                         valores.get(SALDO), valores.get(EDAD_CUENTAS), valores.get(SECUNDARIAS),
                                         valores.get(VENCIDAS_SEC), valores.get(SUCURSAL), valores.get(PROVEEDOR, 0))
        except ValueError as exc:
            return html.P(str(exc), role='alert', className='error')
        try:
            resultado = servicio.evaluar(solicitud)
        except ValueError as exc:
            return html.P(str(exc), role='alert', className='error')
        except Exception:
            app.logger.exception('El servicio de evaluación no está disponible.')
            return html.P('No se pudo completar la evaluación. Intenta nuevamente cuando el servicio esté disponible.', role='alert', className='error')
        score_mostrado = {'no': 'Sin historial', 'no-calificado': 'Buró sin calificación'}
        resumen = html.Dl([
            html.Div([html.Dt('LTV reportado'), html.Dd(porcentaje(ltv / 100))]),
            html.Div([html.Dt('Tipo de empleo'), html.Dd(EMPLEOS[empleo])]),
            html.Div([html.Dt('Puntaje de buró'), html.Dd(numero(score) if historial == 'si' else score_mostrado[historial])]),
            html.Div([html.Dt('Cuentas con mora'), html.Dd(numero(mora))]),
            *[html.Div([html.Dt(ENTRADAS_AMPLIADAS[campo]), html.Dd(valor_entendido(campo, valores[campo]))])
              for campo in campos_ampliados],
        ], className='solicitud-resumen')
        if resultado.estado == 'pendiente':
            return html.Div([
                etiqueta('Datos revisados', 'verde'), html.H3('Solicitud lista para el siguiente paso'),
                resumen, html.Div([html.Span('Probabilidad de incumplimiento'), html.Strong('—'),
                    html.Small('Modelo pendiente')], className='probabilidad-pendiente'),
                html.P(resultado.mensaje, className='ayuda'),
            ])
        return html.Div([
            regla_simulada(resultado),
            riesgo_visual(resultado),
            referencia_historica(resultado.tramo),
            *[html.P(a, className='aviso') for a in resultado.advertencias],
            html.Details([html.Summary('Datos de la solicitud'), resumen], className='detalle-caso'),
            explicar_contrastes(resultado.contrastes) if resultado.umbral is not None else None,
            panel_metricas(getattr(servicio, 'metricas_validacion', {}), getattr(servicio, 'resumen_calibracion', '')) if resultado.umbral is not None else None,
            html.P(resultado.version or 'Modelo sin identificar', className='fuente'),
        ])

    app.clientside_callback(
        """function(children) {
            if (children && children.props && children.props.className !== 'resultado-vacio') {
                requestAnimationFrame(() => {
                    const panel = document.getElementById('resultado');
                    if (panel && (panel.getBoundingClientRect().top < 0 ||
                                  panel.getBoundingClientRect().top > innerHeight * .55)) {
                        panel.scrollIntoView({block: 'start'});
                    }
                });
            }
            return window.dash_clientside.no_update;
        }""", Output('resultado', 'title'), Input('resultado', 'children'), prevent_initial_call=True,
    )
    return app
