"""Comparación histórica de cinco clasificadores."""

from credito.comparacion import comparar, guardar_comparacion
from credito.datos import ROOT, cargar_datos


def ejecutar():
    train, _ = cargar_datos()
    modelo, informe, _, _ = comparar(train)
    guardar_comparacion(modelo, informe, ROOT / 'train.csv', ROOT / 'artifacts' / 'previo_15_campos')
    print(f"Referencia de 15 campos: {informe['elegido']}")
    mejora = informe['validacion_integral']
    print(f"Variante candidata: {mejora['elegido']}. Calibración: {mejora['calibrado']}.")
    for nombre in [informe.get('referencia_activa'), informe['elegido']]:
        if nombre:
            m = informe['octubre_retrospectivo'][nombre]
            print(f"{nombre} | Brier {m['brier']:.6f} | precisión {m['precision']:.2%} | sensibilidad {m['recall']:.2%}")
