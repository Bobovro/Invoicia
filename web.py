"""Punto de entrada WSGI de la demo pública."""
from os import environ

from credito.demo import cargar_demo
from credito.tablero import crear_app

archivo_demo = environ.get('INVOICIA_DEMO_FILE', '/etc/secrets/invoicia_demo.json')
historico, servicio = cargar_demo(archivo_demo)
app = crear_app(historico=historico, servicio=servicio)
server = app.server


@server.get('/health')
def health():
    return 'ok'
