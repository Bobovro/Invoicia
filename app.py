"""Inicia Invoicia. Carga el modelo entrenado salvo que se indique --boceto."""
import argparse

from credito.datos import ROOT
from credito.servicios import ServicioModeloComparado
from credito.tablero import crear_app


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8050)
    modo = parser.add_mutually_exclusive_group()
    modo.add_argument('--modelo', action='store_true', help='Usa el modelo entrenado (predeterminado)')
    modo.add_argument('--boceto', action='store_true', help='Abrir solo la cartera y el formulario')
    args = parser.parse_args()
    try:
        servicio = ServicioModeloComparado(ROOT / 'artifacts', ROOT / 'train.csv') if not args.boceto else None
    except (OSError, ValueError, ImportError) as error:
        parser.error(f'No se pudo cargar el modelo: {error}. Revisa dependencias y ejecuta python entrenar_modelo.py.')
    app = crear_app(servicio=servicio)
    app.run(host=args.host, port=args.port, debug=False)
else:
    app = crear_app(servicio=ServicioModeloComparado(ROOT / "artifacts", ROOT / "train.csv"))
    server = app.server
