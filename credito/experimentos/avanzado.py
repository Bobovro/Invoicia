"""Referencia histórica de 20 campos."""
from concurrent.futures import ProcessPoolExecutor

from credito.avanzado import ANTERIOR, ejecutar
from credito.busqueda import FAMILIAS, buscar

ARCHIVOS = ('modelo_comparacion.json', 'evaluacion_comparacion.json')


def asegurar_referencia():
    if all((ANTERIOR / f).exists() for f in ARCHIVOS):
        return
    from .comparacion import ejecutar as comparar
    comparar()


def ejecutar_avanzado(reusar_busqueda=False):
    asegurar_referencia()
    if not reusar_busqueda:
        with ProcessPoolExecutor(max_workers=4) as pool:
            list(pool.map(buscar, FAMILIAS))
    return ejecutar()
