"""Contratos del comando único y aislamiento de los estudios históricos."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import entrenar_modelo as cli
from credito import entrenamiento as flujo
from credito.experimentos import comparacion


class ComandoUnico(unittest.TestCase):
    def test_por_defecto_entrena_verifica_y_activa_en_orden(self):
        llamadas = []
        with patch.object(flujo, 'entrenar', lambda: llamadas.append('ajuste')), \
             patch.object(flujo, 'revisar', lambda: llamadas.append('control')), \
             patch.object(flujo, 'activar', lambda: llamadas.append('activación')), \
             redirect_stdout(StringIO()):
            cli.main([])
        self.assertEqual(llamadas, ['ajuste', 'control', 'activación'])

    def test_comparar_no_activa_y_reusar_siempre_verifica(self):
        with patch.object(flujo, 'entrenar') as entrenar, patch.object(flujo, 'revisar') as revisar, \
             patch.object(flujo, 'activar') as activar, redirect_stdout(StringIO()):
            cli.main(['--solo-comparar'])
            cli.main(['--solo-comparar', '--reusar-ajuste'])
            entrenar.assert_called_once()
            self.assertEqual(revisar.call_count, 2)
            activar.assert_not_called()

    def test_fallo_de_verificacion_impide_activar(self):
        with patch.object(flujo, 'revisar', side_effect=ValueError('huella')), \
             patch.object(flujo, 'activar') as activar, redirect_stdout(StringIO()):
            with self.assertRaisesRegex(ValueError, 'huella'):
                cli.main(['--reusar-ajuste'])
            activar.assert_not_called()

    def test_los_experimentos_estan_aislados(self):
        with patch.object(cli, 'ejecutar_experimento') as ejecutar, \
             patch.object(flujo, 'ejecutar_final') as final, redirect_stdout(StringIO()):
            for nombre in cli.EXPERIMENTOS:
                cli.main(['--experimento', nombre])
                ejecutar.assert_called_with(nombre, False)
            cli.main(['--experimento', 'avanzado', '--reusar-busqueda'])
            ejecutar.assert_called_with('avanzado', True)
            final.assert_not_called()

    def test_comparacion_no_escribe_el_modelo_activo(self):
        informe = dict(elegido='A', validacion_integral=dict(elegido='A', calibrado=False),
                       octubre_retrospectivo={'A':dict(brier=.1, precision=.5, recall=.6)})
        with patch.object(comparacion, 'cargar_datos', return_value=(None, None)), \
             patch.object(comparacion, 'comparar', return_value=(None, informe, None, None)), \
             patch.object(comparacion, 'guardar_comparacion') as guardar, redirect_stdout(StringIO()):
            cli.main(['--experimento', 'comparacion'])
            self.assertEqual(guardar.call_args.args[-1], flujo.ROOT / 'artifacts/previo_15_campos')

    def test_opciones_incompatibles(self):
        with redirect_stderr(StringIO()):
            for args in [['--reusar-busqueda'], ['--experimento', 'avanzado', '--reusar-ajuste']]:
                with self.assertRaises(SystemExit) as error:
                    cli.main(args)
                self.assertEqual(error.exception.code, 2)

    def test_restaura_archivos_si_falla_la_exportacion(self):
        with TemporaryDirectory() as temporal:
            raiz = Path(temporal)
            activos = raiz / 'artifacts'
            final = activos / 'final'
            final.mkdir(parents=True)
            web = raiz / 'pages/datos.js'
            web.parent.mkdir()
            web.write_bytes(b'anterior')
            for nombre in flujo.ARCHIVOS.values():
                (activos / nombre).write_bytes(b'anterior')
                (final / nombre).write_bytes(b'nuevo')
            control = {k:flujo.huella(final / f) for k, f in flujo.ARCHIVOS.items()}

            def fallo():
                self.assertEqual((activos / 'modelo_comparacion.json').read_bytes(), b'nuevo')
                (activos / 'invoicia_demo.json').write_bytes(b'nuevo')
                web.write_bytes(b'incompleto')
                raise OSError('exportación interrumpida')

            with patch.object(flujo, 'ROOT', raiz), patch.object(flujo, 'DESTINO', final), \
                 patch.object(flujo, 'leer', return_value=control), \
                 patch.object(flujo, 'ServicioModeloComparado'), patch('exportar_pages.main', fallo):
                with self.assertRaisesRegex(OSError, 'interrumpida'):
                    flujo.activar()
            self.assertEqual(web.read_bytes(), b'anterior')
            self.assertFalse((activos / 'invoicia_demo.json').exists())
            for nombre in flujo.ARCHIVOS.values():
                self.assertEqual((activos / nombre).read_bytes(), b'anterior')
