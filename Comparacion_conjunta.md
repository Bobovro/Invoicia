# Invoicia | Reentrenamiento y volumen de revisión

**Decisión.** Conservar la versión publicada en el formulario. Ninguna de las 34 combinaciones consiguió igualar o mejorar simultáneamente la detección y las falsas alertas en los dos tramos de septiembre con un único umbral. La alternativa más cercana se conserva para análisis local.

## Comparación de octubre de 2018

Se usaron los mismos 98.364 créditos, de los cuales 23.130 incumplieron la primera cuota. Una alerta es un crédito marcado para revisión. Una falsa alerta es un crédito marcado que sí pagó la primera cuota.

| Regla | Alertas | Impagos detectados | Falsas alertas | Sensibilidad | Precisión | Exactitud | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Publicado, umbral 19,5357 % | 46.058 | 14.726 | 31.332 | 63,67 % | 31,97 % | 59,60 % | 42,57 % |
| Nuevo, umbral 19,4853 % | 46.147 | 14.735 | 31.412 | 63,71 % | 31,93 % | 59,53 % | 42,54 % |
| Nuevo, umbral del publicado | 45.973 | 14.697 | 31.276 | 63,54 % | 31,97 % | 59,63 % | 42,54 % |
| Nuevo, mismo volumen de revisión que el publicado | 46.058 | 14.714 | 31.344 | 63,61 % | 31,95 % | 59,58 % | 42,53 % |
| Publicado, 20 % de mayor riesgo | 19.672 | 7.385 | 12.287 | 31,93 % | 37,54 % | 71,50 % | 34,51 % |
| Nuevo, 20 % de mayor riesgo | 19.672 | 7.395 | 12.277 | 31,97 % | 37,59 % | 71,52 % | 34,55 % |

Los porcentajes se redondean solo para lectura. El ROC AUC pasó de 0,64952 a 0,65032 y el Brier bajó de 0,172257 a 0,172155. El error cuadrático medio de las probabilidades bajó ligeramente. La media estimada se alejó de la tasa real del 23,51 % al pasar de 19,92 % a 19,90 %.

## Por qué pueden subir las cuatro métricas a la vez

En el mismo lote, al mantener fijo el número de revisiones, cada impago adicional identificado desplaza una falsa alerta. Así suben sensibilidad, precisión, exactitud y F1, en magnitudes distintas. Al cambiar un umbral para una solicitud individual, también cambia el número de alertas y desaparece esa relación.

Con el cupo del 20 % el candidato identificó 9 y 2 impagos adicionales en los dos tramos de septiembre y 10 en octubre. Es una diferencia pequeña y exploratoria. Revisar solo el 20 % detecta aproximadamente un tercio de los impagos, frente a casi dos tercios con la regla publicada. El 20 % es un escenario de capacidad del equipo, no un umbral de probabilidad ni una recomendación para rechazar créditos.

## Método y reproducción

- Solo se usaron los campos disponibles en el proyecto. Se derivaron indicadores de riesgo por proveedor respecto a sus sucursales, con menor peso si hay poco historial. Cada fila de entrenamiento se excluyó del cálculo de sus propias tasas mediante cinco pliegues.
- El ajuste abarcó agosto y la primera mitad de septiembre. Se entrenaron tres variantes con LightGBM, CatBoost, XGBoost e HistGradientBoosting. Se combinaron con el modelo publicado en pasos de 25 %.
- La elección se hizo en dos tramos de septiembre, del 16 al 24 y del 25 al 30. Se compararon los umbrales sin separar empates. Se exigió mantener las cuatro métricas, el ordenamiento por riesgo, el Brier, la diferencia entre el promedio pronosticado y la tasa real, los aciertos y las falsas alertas. Sin opciones aptas, se examinó la mezcla con el mejor margen mínimo entre las que mantuvieron o mejoraron el Brier en ambos tramos.
- La prueba por cupo ordena los riesgos dentro de cada lote. Los empates se resuelven por el orden de entrada. Con el volumen del publicado ninguna mezcla superó el filtro en septiembre. Ambas pruebas eligieron para diagnóstico 50 % del publicado, 25 % de Contexto y 25 % de Perfil regularizado.
- Octubre ya se había explorado en iteraciones anteriores. Los resultados son retrospectivos y requieren otro período etiquetado para confirmar su estabilidad.

Desde la raíz del proyecto, con el entorno de entrenamiento y los archivos de referencia en `artifacts/final`, ejecutar `python -m credito.mejora_conjunta`. Para recalcular las tablas sin entrenar de nuevo, añadir `--reusar`. Los resultados se guardan en `outputs/mejora_conjunta/metricas.csv` y `outputs/mejora_conjunta/cupos.csv`. Los modelos y las selecciones se conservan en `artifacts/mejora_conjunta`. Ningún comando de este ensayo publica el modelo.
