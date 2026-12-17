"""Entrenamiento, verificación y activación de la última comparación de Invoicia."""
import argparse
import shutil
from credito.ajuste_final import DESTINO, entrenar, revisar, leer, huella, ROOT
from credito.servicios import ServicioModeloComparado


def activar():
    control = leer(DESTINO/'verificacion.json')
    archivos = {'modelo':'modelo_comparacion.json', 'informe':'evaluacion_comparacion.json'}
    if any(control[k]!=huella(DESTINO/f) for k,f in archivos.items()):
        raise ValueError('El modelo y el informe no coinciden con la verificación.')
    servicio = ServicioModeloComparado(DESTINO,ROOT/'train.csv')
    from exportar_pages import main
    carpeta = ROOT/'artifacts'
    backup = carpeta/'antes_ajuste_final'
    backup.mkdir(exist_ok=True)
    for archivo in archivos.values():
        if (carpeta/archivo).exists() and not (backup/archivo).exists():
            shutil.copyfile(carpeta/archivo,backup/archivo)
        tmp = carpeta/(archivo+'.nuevo')
        shutil.copyfile(DESTINO/archivo,tmp)
        tmp.replace(carpeta/archivo)
    main()
    print('Modelo activo',servicio.informe['elegido'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--solo-comparar',action='store_true')
    parser.add_argument('--reusar-ajuste',action='store_true',help='Reutiliza los árboles y predicciones locales ya calculados.')
    args = parser.parse_args()
    if not args.reusar_ajuste:
        entrenar()
    revisar()
    if not args.solo_comparar:
        activar()
