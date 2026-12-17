"""Experimentos reproducibles con carpetas separadas del modelo activo."""
EXPERIMENTOS = ('inicial', 'comparacion', 'avanzado', 'estabilidad', 'proveedor', 'conjunto')


def ejecutar_experimento(nombre, reusar_busqueda=False):
    if nombre == 'inicial':
        from .inicial import entrenar
        entrenar()
    elif nombre == 'comparacion':
        from .comparacion import ejecutar
        ejecutar()
    elif nombre == 'avanzado':
        from .avanzado import ejecutar_avanzado
        ejecutar_avanzado(reusar_busqueda)
    elif nombre == 'estabilidad':
        from .. import estabilidad
        estabilidad.entrenar()
        estabilidad.analizar()
    elif nombre == 'proveedor':
        from .. import estabilidad, perfil_proveedor
        if not (estabilidad.CARPETA / 'control.json').exists():
            estabilidad.entrenar()
        perfil_proveedor.entrenar()
        perfil_proveedor.evaluar_perfil()
        perfil_proveedor.verificar_mixto()
    elif nombre == 'conjunto':
        from .. import mejora_conjunta
        if not (mejora_conjunta.ROOT / 'artifacts/final/verificacion.json').exists():
            from ..entrenamiento import ejecutar_final
            ejecutar_final(solo_comparar=True)
        mejora_conjunta.entrenar()
        mejora_conjunta.evaluar_ensayo()
    else:
        raise ValueError(f'Experimento desconocido: {nombre}')
