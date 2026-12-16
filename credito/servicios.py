"""Contrato de evaluación independiente de Dash y del algoritmo de aprendizaje.

La aplicación usa ServicioBoceto por defecto. Un artefacto en disco nunca activa
predicciones por sí solo. El adaptador local se conecta de forma explícita después
de revisar el experimento; no entrena ni decide aprobaciones.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from typing import Literal, Protocol

import pandas as pd

from .datos import EMPLEOS, MORA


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

    def __post_init__(self):
        validar_solicitud(self.ltv, self.puntaje, self.empleo, self.cuentas_mora)
        if not isinstance(self.con_historial, bool):
            raise ValueError('Selecciona si existe historial crediticio.')
        if self.con_historial != (self.puntaje > 0):
            raise ValueError('Sin historial corresponde a puntaje 0; con historial requiere un puntaje mayor que 0.')

    def a_dataframe(self):
        return validar_solicitud(self.ltv, self.puntaje, self.empleo, self.cuentas_mora)


@dataclass(frozen=True)
class ResultadoEvaluacion:
    estado: Literal['pendiente', 'estimado']
    mensaje: str
    probabilidad: float | None = None
    version: str | None = None
    advertencias: tuple[str, ...] = ()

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

    def evaluar(self, solicitud: SolicitudCredito) -> ResultadoEvaluacion:
        from .modelo_portable import predecir_portable

        entrada = solicitud.a_dataframe()
        probabilidad = float(predecir_portable(self.modelo, entrada)[0])
        nombre = self.informe['elegido']
        fuera = [c for c, (lo, hi) in self.informe['rangos'].items()
                 if not lo <= float(entrada.iloc[0][c]) <= hi]
        return ResultadoEvaluacion(
            estado='estimado', probabilidad=probabilidad, version=nombre,
            mensaje='Estimación de incumplimiento de la primera cuota para la demostración académica.',
            advertencias=('Probabilidad sin recalibración para un período posterior.',)
            + (('Valores fuera del rango observado: ' + ', '.join(fuera) + '.',) if fuera else ()),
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
