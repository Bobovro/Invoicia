"""Validación de solicitudes e inferencia a partir de parámetros entrenados."""
from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from typing import Literal, Protocol

import pandas as pd

from .datos import (CONSULTAS, CUENTAS_PRIMARIAS, EMPLEOS, ENTRADAS_AMPLIADAS as CAMPOS_BASE, HISTORIAL_MESES, MONTO, MORA,
                    VENCIDAS_PRIMARIAS)

from .datos import ACTIVAS, COSTO, CUOTA, FABRICANTE, LIMITE, NUEVAS

from .variables_avanzadas import (SALDO, EDAD_CUENTAS, SECUNDARIAS, VENCIDAS_SEC, SUCURSAL, EXTRAS, EJEMPLOS)

PROVEEDOR = 'SUPPLIER_ID'
ENTRADAS_AMPLIADAS = CAMPOS_BASE | EXTRAS | {PROVEEDOR: 'Proveedor del vehículo'}
IMPORTES = {MONTO, COSTO, CUOTA, LIMITE, SALDO}
DATOS_VEHICULO = (COSTO, MONTO, FABRICANTE, SUCURSAL, PROVEEDOR)
EJEMPLO_AMPLIADO = {CONSULTAS: 1, HISTORIAL_MESES: 24, MONTO: 55000,
                   CUENTAS_PRIMARIAS: 3, VENCIDAS_PRIMARIAS: 1,
                   COSTO: 70000, FABRICANTE: 86, ACTIVAS: 2, NUEVAS: 1, CUOTA: 2600, LIMITE: 85000, **EJEMPLOS, PROVEEDOR: 18166}
ETIQUETAS_ENTRADA = {'LTV': 'LTV reportado', 'PERFORM_CNS_SCORE': 'Puntaje de buró',
                     'EMPLOYMENT_TYPE': 'Tipo de empleo', MORA: 'Cuentas con mora reciente', **ENTRADAS_AMPLIADAS}
ENTRADA_EJEMPLO = {'LTV': 82, 'EMPLOYMENT_TYPE': 'Salaried', 'PERFORM_CNS_SCORE': 650,
                   MORA: 1, **EJEMPLO_AMPLIADO}
EJEMPLOS_SOLICITUD = (
    ('Revisión prioritaria', ENTRADA_EJEMPLO),
    ('Sin alerta: financiamiento bajo', ENTRADA_EJEMPLO | {
        'LTV': 50, MONTO: 35000, 'PERFORM_CNS_SCORE': 820, MORA: 0,
        CONSULTAS: 0, VENCIDAS_PRIMARIAS: 0, NUEVAS: 0,
    }),
    ('Sin alerta: buen historial', ENTRADA_EJEMPLO | {
        'LTV': 65, MONTO: 45500, 'PERFORM_CNS_SCORE': 750, MORA: 0,
        CONSULTAS: 0, VENCIDAS_PRIMARIAS: 0,
    }),
    ('Revisión prioritaria: mora reciente', ENTRADA_EJEMPLO | {
        'LTV': 90, MONTO: 63000, 'PERFORM_CNS_SCORE': 450, MORA: 3,
        CONSULTAS: 4, VENCIDAS_PRIMARIAS: 2, NUEVAS: 3,
    }),
)


def ejemplo_solicitud(clics):
    return EJEMPLOS_SOLICITUD[(max(1, clics or 0) - 1) % len(EJEMPLOS_SOLICITUD)]


ENTRADA_REFERENCIA = ENTRADA_EJEMPLO | {
    'LTV': 70, 'PERFORM_CNS_SCORE': 700, MORA: 0, CONSULTAS: 0, VENCIDAS_PRIMARIAS: 0,
}
ETIQUETAS_METRICAS = {'accuracy': 'Exactitud', 'precision': 'Precisión de alertas',
                      'recall': 'Sensibilidad', 'f1': 'F1', 'roc_auc': 'ROC AUC', 'brier': 'Brier'}


def valor_entendido(campo, valor):
    if campo == PROVEEDOR and valor == 0:
        return 'Sin proveedor conocido'
    if campo == SUCURSAL and valor == 0:
        return 'Sin sucursal conocida'
    if campo == FABRICANTE and valor == 999:
        return 'Otro fabricante'
    if campo == 'EMPLOYMENT_TYPE':
        return EMPLEOS[valor]
    if campo == 'PERFORM_CNS_SCORE' and valor < 300:
        return 'Sin historial' if valor == 0 else 'Buró sin calificación'
    valor = float(valor)
    texto = f'{valor:,.2f}'.rstrip('0').rstrip('.').translate(str.maketrans(',.', '.,'))
    return texto + ' %' if campo == 'LTV' else texto


def validar_solicitud(ltv, score, empleo, mora):
    valores = [ltv, score, mora]
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and isfinite(v) for v in valores):
        raise ValueError('Completa el LTV, el puntaje y las cuentas con mora usando números válidos.')
    if empleo not in EMPLEOS:
        raise ValueError('Selecciona el tipo de empleo.')
    if not 0 < ltv <= 100:
        raise ValueError('El LTV debe ser mayor que 0 y no superar 100 %.')
    if not 0 <= score <= 890 or score != int(score):
        raise ValueError('El puntaje debe ser un entero entre 0 y 890.')
    if not 0 <= mora <= 20 or mora != int(mora):
        raise ValueError('Las cuentas con mora deben ser un entero entre 0 y 20.')
    return pd.DataFrame([{'LTV': ltv, 'PERFORM_CNS_SCORE': score, 'EMPLOYMENT_TYPE': empleo, MORA: mora}])


@dataclass(frozen=True)
class SolicitudCredito:
    ltv: float
    puntaje: int
    empleo: str
    cuentas_mora: int
    con_historial: bool
    consultas: int | None = None
    historial_meses: int | None = None
    monto: float | None = None
    cuentas_primarias: int | None = None
    vencidas_primarias: int | None = None
    costo: float | None = None
    fabricante: int | None = None
    activas: int | None = None
    nuevas: int | None = None
    cuota: float | None = None
    limite: float | None = None
    saldo: float | None = None
    antiguedad: int | None = None
    secundarias: int | None = None
    vencidas_sec: int | None = None
    sucursal: int | None = None
    proveedor: int = 0

    def __post_init__(self):
        validar_solicitud(self.ltv, self.puntaje, self.empleo, self.cuentas_mora)
        if not isinstance(self.con_historial, bool):
            raise ValueError('Selecciona si existe historial crediticio.')
        if self.con_historial != (self.puntaje > 0):
            raise ValueError('Sin historial corresponde a puntaje 0; con historial requiere un puntaje mayor que 0.')
        for campo, valor in self.senales_ampliadas().items():
            if valor is None:
                continue
            if (not isinstance(valor, (int, float)) or isinstance(valor, bool) or not isfinite(valor)
                    or (valor < 0 and campo != SALDO) or (campo in (COSTO, MONTO, FABRICANTE) and valor == 0)
                    or (campo not in IMPORTES and int(valor) != valor)):
                raise ValueError(f'Revisa el valor de {ENTRADAS_AMPLIADAS[campo].lower()}.')
        if (self.cuentas_primarias is not None and self.vencidas_primarias is not None
                and self.vencidas_primarias > self.cuentas_primarias):
            raise ValueError('Las cuentas primarias vencidas deben estar incluidas en el total de cuentas primarias.')

        if self.activas is not None and self.cuentas_primarias is not None and self.activas > self.cuentas_primarias:
            raise ValueError('El número de cuentas activas supera el total de cuentas primarias.')

        if self.secundarias is not None and self.vencidas_sec is not None and self.vencidas_sec > self.secundarias:
            raise ValueError('Las cuentas secundarias vencidas superan el total de secundarias.')

    def senales_ampliadas(self):
        return {CONSULTAS: self.consultas, HISTORIAL_MESES: self.historial_meses, MONTO: self.monto,
                CUENTAS_PRIMARIAS: self.cuentas_primarias, VENCIDAS_PRIMARIAS: self.vencidas_primarias,
                COSTO: self.costo, FABRICANTE: self.fabricante, ACTIVAS: self.activas,
                NUEVAS: self.nuevas, CUOTA: self.cuota, LIMITE: self.limite, SALDO: self.saldo,
                EDAD_CUENTAS: self.antiguedad, SECUNDARIAS: self.secundarias,
                VENCIDAS_SEC: self.vencidas_sec, SUCURSAL: self.sucursal, PROVEEDOR: self.proveedor}

    def a_dataframe(self):
        return validar_solicitud(self.ltv, self.puntaje, self.empleo, self.cuentas_mora).assign(
            **self.senales_ampliadas()
        )


@dataclass(frozen=True)
class ResultadoEvaluacion:
    estado: Literal['pendiente', 'estimado']
    mensaje: str
    probabilidad: float | None = None
    version: str | None = None
    advertencias: tuple[str, ...] = ()
    umbral: float | None = None
    bajo_umbral: bool | None = None
    tramo: dict | None = None
    contrastes: tuple[tuple[str, str, float], ...] = ()

    def __post_init__(self):
        if self.estado not in ('pendiente', 'estimado'):
            raise ValueError('Estado de evaluación desconocido.')
        if self.estado == 'pendiente' and self.probabilidad is not None:
            raise ValueError('Una evaluación pendiente no debe tener probabilidad.')
        if self.estado == 'estimado' and (
            self.probabilidad is None or not isfinite(self.probabilidad)
            or not 0 <= self.probabilidad <= 1
        ):
            raise ValueError('La probabilidad estimada debe estar entre 0 y 1.')
        if self.umbral is not None and (
            not isfinite(self.umbral) or not 0 <= self.umbral <= 1 or self.probabilidad is None
            or self.bajo_umbral != (self.probabilidad < self.umbral)
        ):
            raise ValueError('La clasificación debe corresponder a la probabilidad y al umbral.')


class ServicioEvaluacion(Protocol):
    modo: str

    def evaluar(self, solicitud: SolicitudCredito) -> ResultadoEvaluacion: ...


class ServicioBoceto:
    modo = 'boceto'

    def evaluar(self, solicitud: SolicitudCredito) -> ResultadoEvaluacion:
        return ResultadoEvaluacion(
            estado='pendiente',
            mensaje='Los campos están completos. La estimación estará disponible al integrar y validar el modelo.',
        )


class ServicioModeloLocal:
    """Adaptador del experimento existente. No se activa en app.py.

    Una futura implementación puede sustituir este adaptador sin tocar las vistas.
    El modelo y su preparación se cargan una vez y se reutilizan para inferencia.
    """
    modo = 'experimental'

    def __init__(self, ruta_modelo: Path, ruta_train: Path):
        from .modelos import Modelo, Preparador

        bundle = json.loads(Path(ruta_modelo).read_text(encoding='utf-8'))
        if bundle['train_sha256'] != sha256(Path(ruta_train).read_bytes()).hexdigest():
            raise ValueError('El artefacto no corresponde al CSV de entrenamiento actual.')
        self.preparador = Preparador.from_dict(bundle['preparador'])
        self.modelo = Modelo.from_dict(bundle['modelo'])
        self.rangos = bundle['rangos']
        self.version = str(bundle['version']) + ' · ' + bundle['creado_utc']

    def evaluar(self, solicitud: SolicitudCredito) -> ResultadoEvaluacion:
        entrada = solicitud.a_dataframe()
        probabilidad = float(self.modelo.predict_proba(self.preparador.transform(entrada))[0])
        fuera = [c for c, (lo, hi) in self.rangos.items() if not lo <= float(entrada.iloc[0][c]) <= hi]
        return ResultadoEvaluacion(
            estado='estimado', probabilidad=probabilidad, version=self.version,
            mensaje='Estimación experimental de incumplimiento de la primera cuota; requiere revisión.',
            advertencias=('Probabilidades sin recalibración. Consulta la evaluación del experimento.',)
            + (('Valores fuera del rango de entrenamiento: ' + ', '.join(fuera) + '.',) if fuera else ()),
        )


class ServicioModeloPortable:
    """Evalúa con los parámetros e información del modelo seleccionado."""

    modo = 'experimental'

    def __init__(self, modelo, informe):
        self.modelo = modelo
        self.informe = informe

    @property
    def campos_ampliados(self):
        return tuple(campo for campo in ENTRADAS_AMPLIADAS if campo in self.modelo['columnas']
                     or (campo == FABRICANTE and 'FAB_45' in self.modelo['columnas'])
                     or (campo == SUCURSAL and self.modelo.get('sucursales'))
                     or (campo == PROVEEDOR and self.modelo.get('proveedores')))

    @property
    def escenarios(self):
        return self.informe.get('escenarios_octubre', ())

    @property
    def metricas_validacion(self):
        metricas = self.informe.get('metricas_validacion')
        if metricas is None:
            metricas = self.informe.get('octubre_retrospectivo', {}).get(self.informe['elegido'], {})
        campos = ('umbral', 'accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'brier')
        return {campo: metricas[campo] for campo in campos if campo in metricas}

    @property
    def referencias_explicacion(self):
        campos_caso = [campo for campo in ENTRADA_EJEMPLO if campo in self.campos_ampliados
                       or campo not in ENTRADAS_AMPLIADAS]
        cuentas = [c for c in (CUENTAS_PRIMARIAS, VENCIDAS_PRIMARIAS, ACTIVAS) if c in campos_caso]
        operacion = [c for c in ('LTV', MONTO, COSTO) if c in campos_caso] if COSTO in campos_caso else []
        referencias = [{'etiqueta': ETIQUETAS_ENTRADA[campo], 'valores': {campo: ENTRADA_REFERENCIA[campo]},
                        'referencia': valor_entendido(campo, ENTRADA_REFERENCIA[campo])}
                       for campo in campos_caso if campo not in cuentas + operacion + [SECUNDARIAS, VENCIDAS_SEC, SUCURSAL, PROVEEDOR]]
        if SECUNDARIAS in campos_caso:
            referencias.append(dict(etiqueta='Cuentas secundarias', referencia='Sin cuentas',
                                    valores={SECUNDARIAS: 0, VENCIDAS_SEC: 0}))
        if PROVEEDOR in campos_caso:
            referencias.append(dict(etiqueta='Proveedor', referencia='Media del entrenamiento', valores={PROVEEDOR: 0}))
        if SUCURSAL in campos_caso:
            referencias.append(dict(etiqueta='Sucursal', referencia='Media del entrenamiento', valores={SUCURSAL: 0}))
        if operacion:
            referencias.append({
                'etiqueta': 'Financiamiento',
                'valores': {'LTV': 70, MONTO: 47000, COSTO: 70000},
                'referencia': '70 % · 47.000 de 70.000',
            })
        if cuentas:
            referencias.append({
                'etiqueta': 'Cuentas primarias',
                'valores': {campo: ENTRADA_REFERENCIA[campo] for campo in cuentas},
                'referencia': ', '.join(f'{ENTRADA_REFERENCIA[campo]} {etiqueta}'
                                        for campo, etiqueta in [(CUENTAS_PRIMARIAS, 'totales'),
                                                                 (VENCIDAS_PRIMARIAS, 'vencidas'),
                                                                 (ACTIVAS, 'activas')]
                                        if campo in cuentas),
            })
        return referencias

    @property
    def resumen_calibracion(self):
        tramos = self.informe.get('calibracion_octubre', [])
        if not tramos:
            return ''
        n = sum(t['n'] for t in tramos)
        def tasa(c):
            return f"{100 * sum(t['n'] * t[c] for t in tramos) / n:.2f}".replace('.', ',') + ' %'
        return f"En octubre de 2018 el modelo estimó {tasa('predicha')} en promedio. Se observó {tasa('real')}."

    @property
    def ficha(self):
        entradas = ['Porcentaje financiado (LTV)', 'tipo de empleo', 'puntaje o estado del buró',
                    'cuentas con mora en los últimos seis meses']
        entradas.extend(ENTRADAS_AMPLIADAS[campo].lower() for campo in self.campos_ampliados)
        elegido = self.informe['elegido']
        tipo = (' Con este método, varios árboles se ajustan de forma sucesiva para mejorar la estimación.'
                if self.modelo['tipo'] == 'HistGradientBoostingClassifier' else '')
        protocolo = self.informe.get('protocolo_activo',
            'Los candidatos se entrenaron con agosto de 2018 y se compararon en septiembre por Brier, '
            'que mide el error de las probabilidades. Después se reajustaron con agosto y septiembre. '
            'Octubre se usó para la evaluación retrospectiva.')
        if self.modelo['tipo'] == 'BoostingAvanzado':
            tipo = ' ' + self.modelo['nombre'] + ' · ' + ', '.join(dict.fromkeys(
                c['familia'] for c in self.modelo['componentes'])) + '.'
        ficha = [
            ('Qué estima', 'La probabilidad de incumplir la primera cuota de la solicitud ingresada.'),
            ('Qué datos usa', ', '.join(entradas[:-1]) + ' y ' + entradas[-1] + '.'),
            ('Cómo se evaluó', protocolo),
            ('Modelo seleccionado', elegido + '.' + tipo),
        ]
        if self.resumen_calibracion:
            ficha.append(('Calibración de octubre', self.resumen_calibracion))
        if self.modelo.get('sucursales'):
            ficha.append(('Sucursal', 'Se usa su tasa histórica suavizada. Una sucursal desconocida recibe el promedio del entrenamiento. Puede reflejar diferencias geográficas y requiere revisión de equidad.'))
        corte = ('Se maximiza F1 con sensibilidad mínima de 67 % en el control de septiembre. '
                 if self.modelo['tipo'] == 'BoostingAvanzado' else 'Se maximiza F1 en septiembre. ')
        if self.modelo.get('proveedores'):
            minimo = self.modelo['proveedores']['minimo']
            ficha.append(('Proveedor', f'Se usa el promedio general si falta el código o hay menos de {minimo} créditos de ajuste. '
                          'Con más historial se usa una tasa suavizada. Falta confirmar cuándo estaban disponibles los pagos y revisar diferencias entre zonas.'))
            corte = 'El umbral equilibra las mejoras de sensibilidad, precisión, exactitud y F1 en septiembre. '
            alternativas = self.informe.get('alternativas_octubre', {})
            if alternativas:
                datos = alternativas['0.75']
                def porcentaje_clave(k):
                    return f"{100 * datos[k]:.2f}".replace('.', ',') + ' %'
                falsas = f"{datos['fp']:,}".replace(',', '.')
                texto = (f"Con un umbral de {porcentaje_clave('umbral')} se detectó el {porcentaje_clave('recall')} "
                         f"de los impagos de octubre, con una precisión del {porcentaje_clave('precision')} "
                         f"y {falsas} falsas alertas.")
                ficha.append(('Si se prioriza detectar más impagos', texto))
        ficha.append(('Alcance', 'Simulación histórica de 2018. ' + corte
                      + ('Se aplicó calibración isotónica.' if 'x' in (self.modelo.get('calibracion') or {}) else
                         'Se aplicó calibración sigmoide.' if self.modelo.get('calibracion') else
                         'Se conservan las probabilidades originales del modelo.')))
        revision = self.informe.get('revision_20_octubre', {})
        nombre_anterior = self.informe.get('referencia_activa', 'Gradient Boosting')
        anterior = revision.get(nombre_anterior)
        actual = revision.get(elegido)
        if elegido != nombre_anterior and anterior and actual:
            inicial, final = (f"{m['precision'] * 100:.2f}".replace('.', ',') + ' %'
                              for m in (anterior, actual))
            ficha.append(('Cómo cambió la precisión', 'Al revisar el 20 % de créditos de mayor riesgo estimado '
                          f'en octubre, la precisión pasó de {inicial} a {final}.'))
        return ficha

    def evaluar(self, solicitud: SolicitudCredito) -> ResultadoEvaluacion:
        from .modelo_portable import predecir_portable

        entrada = solicitud.a_dataframe()
        faltantes = [ENTRADAS_AMPLIADAS[campo].lower() for campo in self.campos_ampliados
                     if solicitud.senales_ampliadas()[campo] is None]
        if faltantes:
            raise ValueError('Completa: ' + ', '.join(faltantes) + '.')
        caso = entrada.iloc[0].to_dict()
        umbral = self.metricas_validacion.get('umbral')
        referencias = [
            referencia for referencia in self.referencias_explicacion
            if any(caso[campo] != valor for campo, valor in referencia['valores'].items())
        ] if umbral is not None else []
        filas = [caso, *[caso | ref['valores'] for ref in referencias]]
        probabilidad, *alternativas = map(float, predecir_portable(self.modelo, pd.DataFrame(filas)))
        diferencias = [(ref['etiqueta'], ref['referencia'], 100 * (probabilidad - alternativa))
                       for ref, alternativa in zip(referencias, alternativas, strict=True)
                       if abs(probabilidad - alternativa) >= .0005]
        diferencias.sort(key=lambda fila: -abs(fila[2]))
        nombre = self.informe['elegido']
        fuera = [f"{ETIQUETAS_ENTRADA[campo]} de {valor_entendido(campo, caso[campo])} fuera del rango observado "
                 f"({valor_entendido(campo, lo)} a {valor_entendido(campo, hi)})."
                 for campo, (lo, hi) in self.informe['rangos'].items()
                 if not lo <= float(caso[campo]) <= hi]
        return ResultadoEvaluacion(
            estado='estimado', probabilidad=probabilidad, version=nombre,
            umbral=umbral, bajo_umbral=probabilidad < umbral if umbral is not None else None,
            tramo=next((t for t in self.informe.get('calibracion_octubre', [])
                        if 'desde' in t and t['desde'] <= probabilidad <= t['hasta']), None),
            contrastes=tuple(diferencias[:3]),
            mensaje='Riesgo estimado de impago de la primera cuota.',
            advertencias=tuple(fuera),
        )


class ServicioModeloComparado(ServicioModeloPortable):
    """Carga y coteja los artefactos locales de la comparación temporal."""

    def __init__(self, carpeta_artefactos: Path, ruta_train: Path):
        from .modelo_portable import huella

        carpeta = Path(carpeta_artefactos)
        ruta_modelo = carpeta / 'modelo_comparacion.json'
        informe = json.loads((carpeta / 'evaluacion_comparacion.json').read_text(encoding='utf-8'))
        if informe['train_sha256'] != huella(ruta_train):
            raise ValueError('La comparación se entrenó con otro train.csv.')
        if informe['modelo_sha256'] != huella(ruta_modelo):
            raise ValueError('El modelo y su informe no pertenecen a la misma ejecución.')
        modelo = json.loads(ruta_modelo.read_text(encoding='utf-8'))
        super().__init__(modelo, informe)
