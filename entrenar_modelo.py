"""Entrena y verifica el ensamble de Invoicia o reproduce un experimento aislado."""
import argparse

from credito.experimentos import EXPERIMENTOS, ejecutar_experimento


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--solo-comparar', action='store_true',
                        help='Verifica el ensamble sin cambiar el tablero ni su exportación.')
    parser.add_argument('--reusar-ajuste', action='store_true',
                        help='Revalida los seis candidatos locales sin volver a ajustar los árboles.')
    parser.add_argument('--experimento', choices=EXPERIMENTOS,
                        help='Reproduce un estudio anterior. Nunca cambia el modelo activo.')
    parser.add_argument('--reusar-busqueda', action='store_true',
                        help='Con --experimento avanzado, reutiliza la búsqueda de hiperparámetros.')
    args = parser.parse_args(argv)
    if args.reusar_busqueda and args.experimento != 'avanzado':
        parser.error('--reusar-busqueda requiere --experimento avanzado.')
    if args.experimento and args.reusar_ajuste:
        parser.error('--reusar-ajuste solo corresponde al ensamble final.')

    if args.experimento:
        ejecutar_experimento(args.experimento, args.reusar_busqueda)
        print('Experimento terminado. El modelo activo sigue intacto.')
        return

    from credito.entrenamiento import ejecutar_final
    ejecutar_final(reusar=args.reusar_ajuste, solo_comparar=args.solo_comparar)


if __name__ == '__main__':
    main()
