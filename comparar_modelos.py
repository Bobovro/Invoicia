"""Entrena los candidatos y guarda el modelo que puede abrir Invoicia."""

from credito.comparacion import comparar, guardar_comparacion
from credito.datos import ROOT, cargar_datos


if __name__ == '__main__':
    train, _ = cargar_datos()
    modelo, informe, _, _ = comparar(train)
    guardar_comparacion(modelo, informe, ROOT / 'train.csv', ROOT / 'artifacts')
    print(f"Elegido por Brier en septiembre: {informe['elegido']}")
