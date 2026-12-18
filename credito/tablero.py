"""Cartera y calificación de créditos vehiculares."""
from dash import Dash, Input, Output, State, ctx, dcc, html

from .respuestas import prioridades, curva
from .negocio import escenarios_locales, presentar, elegir_escenario
from .analitica import datos_historico, PERIODOS, SEGMENTOS, agrupar_historico, numero, porcentaje, resumen_historico
from .componentes import cabecera, cabecera_panel, campo, etiqueta, grafico, icono
from .datos import (CONSULTAS, CUENTAS_PRIMARIAS, EMPLEOS, HISTORIAL_MESES, MONTO, ROOT,
                    VENCIDAS_PRIMARIAS, cargar_datos)
from .datos import ACTIVAS, COSTO, CUOTA, FABRICANTE, LIMITE, NUEVAS, CODIGOS_FABRICANTE
from .variables_avanzadas import SALDO, SUCURSAL, EDAD_CUENTAS, SECUNDARIAS, VENCIDAS_SEC
from .servicios import (PROVEEDOR, ENTRADAS_AMPLIADAS, DATOS_VEHICULO, IMPORTES, EJEMPLO_AMPLIADO, EJEMPLOS_SOLICITUD, ejemplo_solicitud, ETIQUETAS_METRICAS, ServicioBoceto, ServicioEvaluacion,
                        SolicitudCredito, valor_entendido)

VISTAS = {'historico': 'Cartera', 'solicitud': 'Evaluar solicitud'}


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
    estado = 'Sin alerta del modelo' if resultado.bajo_umbral else 'Revisión prioritaria'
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

def detalle_regla(regla):
    barras = [html.Div([
        html.Div([html.Span(titulo), html.Strong(valor)], className='fila-medida'),
        html.Div(html.I(style={'width': f'{ancho}%'}), className='pista'),
        html.Small(nota)
    ], className='medida') for titulo, nota, valor, ancho in regla['barras']]
    alertas = [html.Div([html.Dt(t), html.Dd(v)]) for t,v in regla['alertas']]
    return [
        html.Article([html.H2('Cartera sin alerta'), *barras], className='panel balance'),
        html.Article([html.H2('Carga de revisión'), html.Dl(alertas),
                      html.P('Una falsa alerta corresponde a un crédito marcado que pagó su primera cuota.')],
                     className='panel carga'),
    ]


def escenarios(datos):
    if not datos:
        return html.P('La simulación requiere la evaluación del ensamble de octubre.', className='fuente')
    reglas = datos['reglas']
    return html.Div([
        html.Div([
            html.Div([
                html.Span('Simulación histórica · Octubre de 2018', className='seccion-kicker'),
                html.H2('¿Cuántos créditos quedarían sin alerta?'),
                html.Label('Máximo de impago de la primera cuota (%)', htmlFor='limite-impago'),
                html.Div([
                    html.Div([dcc.Input(id='limite-impago', type='text', inputMode='decimal',
                                        value='17', maxLength=6), html.Span('%')], className='valor-limite'),
                    *[html.Button(f'{v} %', id=f'limite-{v}', type='button') for v in (15, 17, 20, 22)],
                ], className='opciones-limite'),
                html.P('Elige un ejemplo o escribe tu límite para el grupo sin alerta.', className='ayuda-limite'),
                html.Div(id='recomendacion', **{'aria-live': 'polite'}),
            ], className='escenario-texto'),
            html.Div([html.H3('Volumen e impago observado'),
                      dcc.Graph(id='curva', config={'displayModeBar': False, 'responsive': True}),
                      html.P(id='leyenda-curva', className='leyenda-limite')],
                     className='escenario-curva'),
        ], className='panel escenario'),
        html.P('Se muestra el mayor volumen que cumplió tu límite en octubre. Solo hay créditos desembolsados, por lo que no se pueden medir nuevas aprobaciones.',
               className='fuente'),
        html.Details([
        html.Summary('Comparar estrategias, montos y alertas'),
        html.Div([html.Div([html.Label('Examinar otra estrategia', htmlFor='regla'),
                  dcc.Dropdown(id='regla', options=[{'label': r['titulo'], 'value': i}
                               for i, r in enumerate(reglas)], placeholder='Elige una estrategia',
                               clearable=False, searchable=False)])], className='selector-regla'),
        html.P(id='lectura-regla', className='ayuda', **{'aria-live': 'polite'}),
        html.P(datos['universo'], className='ayuda'),
        html.Div(id='resumen-regla', className='paneles-regla', **{'aria-live':'polite'}),
        html.P(datos['calibracion'] + ' Las alertas orientan la revisión humana.', className='nota-calibracion'),
        html.Article([
            cabecera_panel('Comparación de reglas', 'Créditos y monto sin alerta sobre el total de octubre.'),
            html.Div(html.Table([
                html.Thead(html.Tr([html.Th(c) for c in ['Estrategia', 'Riesgo individual desde', 'Créditos', '% créditos',
                                                         'Monto', '% monto', 'Incumplimiento']])),
                html.Tbody([html.Tr([html.Td(v) for v in r['fila']], id=f'fila-regla-{i}')
                            for i,r in enumerate(reglas)])
            ]), className='tabla-scroll'),
        ], className='panel panel-tabla'),
        html.P('El límite se compara antes de redondear las tasas. El porcentaje de septiembre indica cuántos créditos se buscaba dejar sin alerta. El de octubre '
               'puede variar. El escenario exploratorio se ajustó en octubre y queda fuera de la selección automática. La regla del 20 % ordena el lote por riesgo. Los importes usan las unidades del dataset. '
               'Solo se observaron desembolsos, por lo que no se pueden estimar aprobaciones adicionales.',
               className='fuente')
        ], className='panel detalle-reglas')
    ])


def tarjetas_ventas(datos):
    def grupo(fila, titulo, estilo):
        return html.Div([html.Small(titulo), html.Strong(fila[0]),
                         html.Span(f'{fila[1]} de impago · {fila[2]}')], className=estilo
                        ) if fila else html.P('Sin grupo en este rango.', className='ayuda')
    return [html.P(datos['referencia'], className='ayuda'),
            html.Div([html.Article([html.H3(t['titulo']),
                      grupo(t['bajo'], 'Menor impago', 'bajo'),
                      grupo(t['alto'], 'Mayor impago', 'alto')], className='panel prioridad')
                      for t in datos['tarjetas']], className='prioridades')]


def vista_historico(riesgo):
    return html.Div([
        cabecera('Volumen y riesgo de la cartera', 'Créditos vehiculares · Agosto a octubre de 2018',
                 html.A([icono('mas'), 'Evaluar solicitud'], href='#solicitud', className='boton primario')),
        escenarios(riesgo),
        html.H2('¿Qué perfiles y condiciones destacan para Ventas?', className='titulo-ventas'),
        html.Div([
            html.Div([icono('calendario'), html.Span('Período'),
                      dcc.Dropdown(id='periodo', options=[{'label': n, 'value': v} for v, n in PERIODOS.items()],
                                   value='todos', clearable=False, searchable=False)], className='filtro-periodo'),
            etiqueta('Histórico observado', 'verde'),
        ], className='barra-filtros'),
        html.Div(id='prioridades', **{'aria-live':'polite'}),
        html.P('Grupos con al menos el 3 % de los créditos del período. La inicial se aproxima con 100 % menos el LTV. '
               'Las tasas describen asociaciones históricas y no se suman entre grupos.', className='fuente'),
        html.Div(id='kpis', className='metricas'),
        html.Div([
            html.Article([
                cabecera_panel('Análisis comercial', 'Compara segmentos del período o consulta la tendencia de tres meses.'),
                dcc.RadioItems(id='analisis', options=[{'value':'volumen', 'label':'Monto y riesgo'},
                                                       {'value':'meses', 'label':'Evolución mensual'}],
                               value='volumen', className='modos'),
                grafico('tendencia'),
                html.Div(id='nota-comercial', className='leyenda'),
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
            cabecera_panel('Volumen y riesgo por segmento', 'Las barras muestran la participación en el monto total. Las tasas superiores al promedio aparecen en ámbar.',
                html.Button([icono('descarga'), 'Exportar CSV'], id='exportar', n_clicks=0, className='boton texto')),
            html.Div(html.Table([
                html.Thead(html.Tr([html.Th(c) for c in ['Segmento', 'Créditos', '% créditos', 'Monto', 'Ticket medio', 'Impagos', 'Tasa']])),
                html.Tbody(id='tabla-segmentos'),
            ]), className='tabla-scroll'), dcc.Download(id='descarga'),
        ], className='panel panel-tabla'),
        html.P('Fuente: train.csv · Montos en unidades monetarias originales. Una fila por crédito desembolsado. Fabricantes con menos de 100 créditos se agrupan en Otros fabricantes.', className='fuente'),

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
            return campo('Sucursal de origen · obligatoria', dcc.Dropdown(id=c, options=[
                {'label': 'Sin sucursal conocida', 'value': 0},
                *[{'label': f'Sucursal {k}', 'value': int(k)} for k in sorted(sucursales['tasas'],key=int)]
            ], clearable=False, placeholder='Selecciona la sucursal'))
        if c == FABRICANTE:
            return campo('Fabricante · obligatorio', dcc.Dropdown(id=c, options=[
                {'label': f'Fabricante {codigo}', 'value': codigo} for codigo in CODIGOS_FABRICANTE
            ] + [{'label': 'Otro fabricante', 'value': 999}], clearable=False, placeholder='Selecciona un código'))
        return campo(ENTRADAS_AMPLIADAS[c], dcc.Input(
            id=c, type='number', min=None if c == SALDO else .01 if c in (MONTO, COSTO) else 0,
            step='any' if c in IMPORTES else 1, placeholder=f'Ej. {EJEMPLO_AMPLIADO[c]}'))

    return html.Div([
        cabecera('Evaluar solicitud', '¿Qué probabilidad tiene un cliente de incumplir el pago de su primera cuota?',
                 html.Button([icono('reiniciar'), 'Cargar ejemplo 1 de 4'], id='ejemplo', n_clicks=0, className='boton secundario')),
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
    negocio = escenarios_locales(train, servicio, carpeta)
    riesgo = presentar(negocio) if negocio else None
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
                html.Section(vista_historico(riesgo), id='vista-historico'),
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

    if riesgo:
        @app.callback(Output('limite-impago', 'value'),
                      *[Input(f'limite-{v}', 'n_clicks') for v in (15, 17, 20, 22)],
                      prevent_initial_call=True)
        def aplicar_ejemplo(*_):
            return ctx.triggered_id.split('-')[-1]

        @app.callback(Output('recomendacion', 'children'), Output('regla', 'value'),
                      Output('curva', 'figure'), Output('leyenda-curva', 'children'),
                      Input('limite-impago', 'value'))
        def simular_limite(valor):
            i, limite = elegir_escenario(riesgo['reglas'], valor)
            leyenda = '' if limite is None else f"Línea naranja · Tu límite de {limite:g} %".replace('.', ',')
            if limite is None:
                resultado = html.P('Escribe un porcentaje de 0 a 100 con hasta dos decimales.', className='lectura')
            elif i is None:
                resultado = html.P('Ninguna estrategia cumplió este límite en octubre. Prueba un valor mayor.',
                                   className='lectura')
            else:
                r = riesgo['reglas'][i]
                resultado = [html.Div([html.Div([html.Strong(dato), html.Span(nombre)])
                                       for nombre, dato in r['resumen']], className='resultado-limite'),
                             html.P(r['estrategia'], className='estrategia'),
                             html.P(r['cambio'], className='ayuda-limite')]
                leyenda += ' · Punto verde del escenario elegido'
            return resultado, i, curva(riesgo['puntos'], i, limite), leyenda

        @app.callback(Output('resumen-regla', 'children'), Output('lectura-regla', 'children'),
                      *[Output(f'fila-regla-{i}', 'className') for i in range(len(riesgo['reglas']))],
                      Input('regla', 'value'))
        def cambiar_regla(i):
            reglas = riesgo['reglas']
            if i is None:
                return [[], '', *[''] * len(reglas)]
            return [detalle_regla(reglas[i]), reglas[i]['lectura'],
                    *['seleccionada' if i == j else '' for j in range(len(reglas))]]

    @app.callback(Output('prioridades', 'children'), Input('periodo', 'value'))
    def priorizar(periodo):
        def consultar(mes, dimension):
            return (*datos_historico(train, mes, dimension), None)
        return tarjetas_ventas(prioridades(historico or consultar, periodo))

    @app.callback(Output('kpis', 'children'), Output('segmentos', 'figure'), Output('tendencia', 'figure'),
                  Output('tabla-segmentos', 'children'), Output('nota-comercial', 'children'),
                  Input('periodo', 'value'), Input('segmento', 'value'), Input('analisis', 'value'))
    def actualizar(periodo, segmento, modo):
        return resumen_historico(train, periodo, segmento, historico=historico, modo=modo, con_nota=True)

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
    def ejemplo(clics):
        _, datos = ejemplo_solicitud(clics)
        return datos['LTV'], datos['EMPLOYMENT_TYPE'], datos['DELINQUENT_ACCTS_IN_LAST_SIX_MONTHS'], 'si', *(datos[c] for c in campos_ampliados)

    @app.callback(Output('ejemplo', 'children'), Input('ejemplo', 'n_clicks'), prevent_initial_call=True)
    def indicar_ejemplo(clics):
        nombre, _ = ejemplo_solicitud(clics)
        numero = (clics - 1) % len(EJEMPLOS_SOLICITUD) + 1
        return [icono('reiniciar'), f'{numero}/4 - {nombre} | Siguiente']

    @app.callback(Output('puntaje', 'value'), Output('puntaje', 'disabled'), Input('historial', 'value'),
                  Input('ejemplo', 'n_clicks'), State('puntaje', 'value'))
    def historial(estado, clics, actual):
        if ctx.triggered_id == 'ejemplo':
            return ejemplo_solicitud(clics)[1]['PERFORM_CNS_SCORE'], False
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
