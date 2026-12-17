# Invoicia · Evaluación de la estabilidad del modelo

**Decisión.** Mantener el formulario publicado. El candidato mejora modestamente la priorización de revisiones. Su regla de alerta añade 207 falsos positivos por 13 impagos detectados adicionales en octubre de 2018.

### Comparación de octubre

98.364 créditos desembolsados, 23.130 incumplimientos de primera cuota. Las dos alternativas se comparan con sus propios umbrales de septiembre y, como control, con el mismo umbral.

| Indicador | Publicado | Mixto con corte propio | Mixto con corte publicado |
|---|---:|---:|---:|
| Umbral | 19,54 % | 19,48 % | 19,54 % |
| Sensibilidad | 63,67 % | 63,72 % | 63,46 % |
| Precisión | 31,97 % | 31,85 % | 31,87 % |
| Exactitud | 59,60 % | 59,41 % | 59,51 % |
| F1 | 0,4257 | 0,4247 | 0,4243 |
| Impagos detectados | 14.726 | 14.739 | 14.678 |
| Falsas alertas | 31.332 | 31.539 | 31.376 |

### Orden de riesgo y probabilidades

Se revisan las 19.672 operaciones con mayor riesgo de cada modelo. Las listas pueden diferir. La cantidad de impagos identificados pasa de 7.385 a 7.411 y la precisión a ese cupo pasa de 37,54 % a 37,67 %. El ROC AUC pasa de 0,64952 a 0,65050 y la precisión promedio de 0,34918 a 0,35069.

El Brier baja de 0,172257 a 0,172149. Mejora en 21 de 29 fechas de desembolso. El intervalo descriptivo del 95 % de la diferencia de Brier, con 4.000 remuestreos pareados de días, se sitúa entre −0,000173 y −0,000046. Octubre ya se exploró en el proyecto y estas fechas pertenecen a un único mes. No es una garantía sobre períodos futuros. El riesgo medio estimado baja de 19,92 % a 19,86 % ante un 23,51 % observado, lo que agrava ligeramente la subestimación.

### Método y reproducción

Se utilizan exclusivamente los CSV del reto. Se conserva el mismo formulario de 21 campos. Se ajustaron 28 clasificadores en siete ensambles, incluida la referencia. Cada una de las seis alternativas también se promedió con la referencia. El ajuste usa datos hasta el 15 de septiembre. En los períodos 16–24 y 25–30 de septiembre se exigió menor Brier y mantener o mejorar AUC y precisión promedio en ambos. El umbral maximiza la menor diferencia frente a la referencia en precisión, sensibilidad, exactitud y F1 en ambos períodos. Se reserva octubre para la comparación retrospectiva.

Los cambios de profundidad y de precios por fabricante no superaron el filtro. La alternativa elegida promedia el ensamble publicado y uno con tasas de proveedor calculadas en cinco repeticiones de diez pliegues y seis variables relativas a las condiciones habituales de cada proveedor. Se usan las medianas de entrenamiento y se recurre a la mediana general si el proveedor tiene menos de 30 operaciones. El resultado de cada fila se excluye de su propia tasa. La disponibilidad histórica de las etiquetas y los posibles efectos geográficos requieren validación adicional. Noviembre no tiene etiquetas y no se usó para medir el desempeño.

Desde la raíz del proyecto con las dependencias de requirements-avanzado.txt y los CSV locales, ejecutar en orden

```powershell
.venv/Scripts/python.exe -m credito.estabilidad
.venv/Scripts/python.exe -m credito.perfil_proveedor
.venv/Scripts/python.exe -m unittest discover -s tests -q
```

Los módulos guardan tablas en `outputs/estabilidad` y parámetros en `artifacts/estabilidad`. El modelo de prueba está en `proveedor/mixto.json` dentro de esa carpeta. Se puede evaluar con `credito.modelo_portable.predecir_portable` usando los datos originales de las operaciones. No se activa en el tablero ni se publica. La validación del archivo exportado reprodujo la clasificación de las 98.364 operaciones de octubre.
