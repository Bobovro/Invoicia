"""Entrena, comprueba y conecta la selección avanzada. Ejecutar desde la raíz."""
import argparse
import shutil
from concurrent.futures import ProcessPoolExecutor

from credito.avanzado import ANTERIOR, CARPETA, ejecutar, leer
from credito.busqueda import FAMILIAS, buscar
from credito.datos import ROOT, cargar_datos
from credito.modelo_portable import huella

ARCHIVOS = ('modelo_comparacion.json', 'evaluacion_comparacion.json')


def asegurar_referencia():
    if all((ANTERIOR / f).exists() for f in ARCHIVOS):
        return
    from credito.comparacion import comparar, guardar_comparacion
    referencia, informe, _, _ = comparar(cargar_datos()[0])
    guardar_comparacion(referencia,informe,ROOT/'train.csv',ANTERIOR)


def activar():
    from credito.servicios import ServicioModeloComparado, SolicitudCredito
    from exportar_pages import main
    servicio = ServicioModeloComparado(CARPETA, ROOT/'train.csv')
    if not servicio.informe['estudio_avanzado']['promover']:
        raise ValueError('El candidato no superó los criterios de septiembre. Se mantiene la referencia.')
    control = leer(CARPETA/'verificacion.json')
    if control['modelo'] != huella(CARPETA/ARCHIVOS[0]) or control['informe'] != huella(CARPETA/ARCHIVOS[1]):
        raise ValueError('Falta comprobar esta versión con los estimadores originales.')
    ejemplo = SolicitudCredito(82,650,'Salaried',1,True,1,24,55000,3,1,70000,86,2,1,2600,85000,
                               34000,16,0,0,67)
    print('Ejemplo de control',servicio.evaluar(ejemplo).probabilidad)
    for f in ARCHIVOS:
        tmp = ROOT/'artifacts'/(f+'.nuevo')
        shutil.copyfile(CARPETA/f,tmp)
        tmp.replace(ROOT/'artifacts'/f)
    main()


def main_cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reusar-busqueda',action='store_true',help='Reajustar los finalistas con la búsqueda local.')
    parser.add_argument('--activar-verificado',action='store_true',help='Usar los parámetros ya verificados.')
    parser.add_argument('--solo-comparar',action='store_true',help='Conservar el modelo activo.')
    args = parser.parse_args()
    if not args.activar_verificado:
        asegurar_referencia()
        if not args.reusar_busqueda:
            with ProcessPoolExecutor(max_workers=4) as pool:
                list(pool.map(buscar,FAMILIAS))
        ejecutar()
    if not args.solo_comparar:
        activar()


if __name__ == '__main__':
    main_cli()
