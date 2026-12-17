"""Flujo del ensamble de 21 campos y activación local tras verificarlo."""
import shutil
from tempfile import TemporaryDirectory
from pathlib import Path

from .ajuste_final import DESTINO, entrenar, revisar, leer, huella, ROOT
from .servicios import ServicioModeloComparado

ARCHIVOS = {'modelo': 'modelo_comparacion.json', 'informe': 'evaluacion_comparacion.json'}


def activar():
    from exportar_pages import main as exportar

    control = leer(DESTINO / 'verificacion.json')
    if any(control[k] != huella(DESTINO / f) for k, f in ARCHIVOS.items()):
        raise ValueError('El modelo y el informe no coinciden con la verificación.')
    servicio = ServicioModeloComparado(DESTINO, ROOT / 'train.csv')
    carpeta = ROOT / 'artifacts'
    destinos = [carpeta / f for f in ARCHIVOS.values()]
    # Si la exportación falla, restaurar juntos el modelo y las vistas dependientes.
    afectados = destinos + [carpeta / 'invoicia_demo.json', ROOT / 'pages/datos.js',
                            ROOT / 'outputs/Invoicia.html']
    with TemporaryDirectory(dir=carpeta) as tmp:
        respaldo = Path(tmp)
        for archivo in afectados:
            if archivo.exists():
                shutil.copy2(archivo, respaldo / archivo.name)
        try:
            for destino in destinos:
                nuevo = respaldo / (destino.name + '.nuevo')
                shutil.copyfile(DESTINO / destino.name, nuevo)
                nuevo.replace(destino)
            exportar()
        except BaseException:
            for archivo in afectados:
                anterior = respaldo / archivo.name
                if anterior.exists():
                    anterior.replace(archivo)
                else:
                    archivo.unlink(missing_ok=True)
            raise
    print('Modelo activo', servicio.informe['elegido'])


def ejecutar_final(*, reusar=False, solo_comparar=False):
    if not reusar:
        print('Preparando los datos y entrenando las seis variantes…', flush=True)
        entrenar()
    print('Validando la selección de septiembre y la inferencia de octubre…', flush=True)
    informe = revisar()
    if solo_comparar:
        print('Resultados en', DESTINO, '· Modelo activo sin cambios.')
    else:
        activar()
    return informe
