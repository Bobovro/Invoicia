# Invoicia · Créditos vehiculares · reto UPC

Invoicia se puede abrir en GitHub Pages y ejecutar localmente con Python y Dash.
La aplicación ofrece **Cartera** y **Evaluar solicitud**. Por defecto, `app.py`
verifica las huellas del archivo de entrenamiento y de los parámetros antes de
cargar el modelo seleccionado. Para consultar solo la cartera y validar campos
sin un modelo local se puede ejecutar `app.py --boceto`. La versión HTML usa
las mismas transformaciones y parámetros. Ninguna vista guarda solicitudes.

## Cómo leer el tablero

- **Cartera** compara la participación de cada segmento en el monto desembolsado con su tasa de incumplimiento. El monto es la suma de `DISBURSED_AMOUNT` y el ticket es su media por crédito. Se conservan las unidades originales. Los tramos de monto y valor del vehículo son agrupaciones descriptivas fijas, no criterios de crédito. La evolución mensual siempre muestra agosto, septiembre y octubre.
- **Simulación de cartera** compara nueve reglas sobre los mismos desembolsos de octubre. La tasa sin alerta divide los impagos sin alerta entre los créditos sin alerta. El porcentaje monetario usa el monto total de octubre como denominador. El 20 % se calcula ordenando el lote, con desempate por orden de entrada. La precisión es indefinida si no hay alertas. Cambiar el escenario no modifica el formulario.
- **Evaluar solicitud** compara el riesgo individual con el corte validado en septiembre. «Revisión prioritaria» y «Sin alerta del modelo» orientan al analista. La muestra excluye solicitudes rechazadas y no demuestra un incremento de aprobaciones.

### Cómo leer los escenarios y la calibración

En **Cartera** ingresa el máximo de impago tolerado entre los créditos sin alerta. El 17 % inicial es un ejemplo editable. Entre los escenarios disponibles se destaca el de mayor número de créditos sin alerta que habría respetado ese límite en octubre, excluyendo el corte ajustado con el propio octubre. La comparación utiliza los recuentos exactos antes de redondear. Si ninguno cumple, se informa sin proponer una alternativa por encima del límite. La comparación manual del desplegable no modifica el cálculo principal.

El **límite de cartera** es la proporción de impagos que se tolera en el grupo. El **umbral individual** indica a partir de qué riesgo estimado se envía una solicitud a revisión. El porcentaje de septiembre corresponde al volumen sin alerta buscado al fijar ese umbral.

El selector de octubre es independiente del filtro de período de Ventas. La regla activa usa el umbral elegido en septiembre (19,54 %). El corte exploratorio del equipo (22,27 %) se ajustó con los impagos del propio octubre para alcanzar 53 % de sensibilidad. Sirve para comparar volúmenes retrospectivos y no constituye validación independiente. Ninguna regla estima cuánto crecerían las aprobaciones.

Las cuatro comparaciones de Ventas seleccionan los extremos de impago entre grupos que representan al menos 3 % de los créditos del período. Se excluye la categoría residual de fabricantes. La inicial se aproxima como 100 % menos LTV. Son análisis separados, sin inferir el riesgo de combinar los cuatro atributos.

Ejecuta `python -m credito.calibracion_temporal` con los artefactos del ajuste final. Se ajustaron tres transformaciones con 23.719 créditos del 16 al 24 de septiembre. Se eligió el menor error de Brier en 20.595 créditos del 25 al 30. Octubre solo se usa para el contraste retrospectivo de las probabilidades.

| Método | Brier de control | Brier de octubre |
|---|---:|---:|
| Original | 0,154671 | 0,172257 |
| Ajuste del intercepto | 0,154946 | 0,174427 |
| Sigmoide | 0,154947 | 0,174457 |
| Isotónica | 0,154944 | 0,174476 |

Se mantuvo la estimación original. En octubre la media estimada fue 19,92 % y la observada 23,51 %. La diferencia de 3,59 puntos porcentuales describe el conjunto y no debe sumarse mecánicamente a cada solicitud.

## Modelo activo · Ensamble con proveedor

[Probar Invoicia en GitHub Pages](https://bobovro.github.io/Invoicia/#solicitud) · [Abrir el análisis final](notebooks/UPC_03_Ajuste_Final_Invoicia.ipynb)

En **Evaluar solicitud → Cargar ejemplo → Calcular riesgo** el caso de demostración obtiene 32,78 % de riesgo con el umbral de 19,54 %. La simulación usa 21 campos, incluido el proveedor opcional. Los códigos desconocidos o con menos de 30 operaciones de ajuste reciben la media global. La publicación contiene tasas agregadas suavizadas por sucursal y proveedor, árboles y estadísticas de cartera. Los CSV y las predicciones individuales quedan fuera del repositorio.

| Métrica en octubre de 2018 | Referencia de 20 campos | Versión activa |
| --- | ---: | ---: |
| Sensibilidad | 63,19 % | 63,67 % |
| Precisión | 31,63 % | 31,97 % |
| Exactitud | 59,22 % | 59,60 % |
| F1 | 0,4215 | 0,4257 |
| ROC AUC | 0,6470 | 0,6495 |
| Precisión promedio (AP) | 0,3460 | 0,3492 |
| Brier, menor es mejor | 0,17248 | 0,17226 |
| Impagos detectados | 14.615 | 14.726 |
| Falsas alertas | 31.595 | 31.332 |
| Riesgo promedio estimado | 20,02 % | 19,92 % |

El ensamble promedia LightGBM, CatBoost, XGBoost e HistGradientBoosting. Se probaron seis configuraciones con datos del reto, variando los pesos de clase y el suavizado de las tasas del proveedor. La elegida usa peso de clase 1 y un peso equivalente a 35 observaciones para el promedio global. La tasa de cada fila de entrenamiento se calcula excluyendo su pliegue. El ajuste termina el 15 de septiembre. Del 25 al 30 se elige el umbral que maximiza la menor mejora en sensibilidad, precisión, F1 y exactitud. Se compara el Brier entre las variantes que mantienen o mejoran estas cuatro métricas, AUC, AP y precisión al revisar el 20 % de mayor riesgo. El corte alternativo de 17,53 % alcanzó 70,72 % de sensibilidad y 30,59 % de precisión en octubre con 5.778 falsas alertas adicionales.

En octubre hubo 23.130 impagos entre 98.364 desembolsos (23,51 %). El modelo subestimó la tasa en 3,59 puntos porcentuales. Octubre ya se había estudiado y noviembre carece de etiquetas. Se desconoce cuándo podía consultarse cada resultado de pago. Antes de considerar cualquier uso fuera de la simulación debe revisarse ese desfase, la calibración y el posible efecto geográfico del proveedor y de la sucursal.

### Reproducir la versión activa en VS Code

Con Python 3.11 o posterior y ambos CSV en la raíz, ejecuta en PowerShell

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements-avanzado.txt
.venv/Scripts/python.exe entrenar_modelo.py
.venv/Scripts/python.exe app.py --port 8052
```

### Un solo comando de entrenamiento

`python entrenar_modelo.py` prepara los datos, calcula las variables, ajusta seis variantes con los parámetros de `credito/parametros_v6.json`, selecciona en septiembre y verifica la inferencia sobre 98.364 créditos de octubre. Solo después actualiza el modelo local, el informe, la demo y los archivos web. Si falla la exportación se restaura la versión local anterior. La publicación en GitHub se hace aparte.

Para abrir el tablero con el modelo ya generado basta con `python app.py`. Si usas PowerShell sin activar el entorno, sustituye `python` por `.venv/Scripts/python.exe`.

| Qué quieres hacer | Comando |
| --- | --- |
| Entrenar y actualizar Invoicia localmente | `python entrenar_modelo.py` |
| Entrenar y revisar resultados sin cambiar el tablero | `python entrenar_modelo.py --solo-comparar` |
| Verificar los candidatos de `artifacts/final/` sin reentrenar ni activar | `python entrenar_modelo.py --reusar-ajuste --solo-comparar` |
| Activar el ajuste ya calculado después de verificarlo de nuevo | `python entrenar_modelo.py --reusar-ajuste` |

Los experimentos se ejecutan por separado y no pueden activar sus resultados. El flujo normal utiliza los parámetros seleccionados previamente para evitar repetir la búsqueda completa en cada ejecución.

| Experimento | Comando | Carpeta dentro de `artifacts/` |
| --- | --- | --- |
| Regresión logística y Naive Bayes | `python entrenar_modelo.py --experimento inicial` | `inicial/` |
| Comparación de cinco clasificadores | `python entrenar_modelo.py --experimento comparacion` | `previo_15_campos/` |
| Búsqueda de hiperparámetros para 20 campos | `python entrenar_modelo.py --experimento avanzado` | `avanzado/` |
| Estabilidad de las variables del vehículo | `python entrenar_modelo.py --experimento estabilidad` | `estabilidad/` |
| Perfil del proveedor | `python entrenar_modelo.py --experimento proveedor` | `estabilidad/proveedor/` |
| Comparación de 34 combinaciones | `python entrenar_modelo.py --experimento conjunto` | `mejora_conjunta/` |

- [01 · Indicadores por operación](notebooks/UPC_01_Variables_Equipo_Colab.ipynb)
- [02 · Comparación de variables](notebooks/UPC_02_Comparacion_Variables_Equipo.ipynb)
- [03 · Ajuste de pesos, selección de umbral y evaluación](notebooks/UPC_03_Ajuste_Final_Invoicia.ipynb)

## Referencia de 20 campos · Ensamble de cuatro clasificadores

El [notebook de optimización](notebooks/UPC_Optimizacion_Avanzada_Invoicia.ipynb) reproduce la selección y compara las métricas. Los otros notebooks conservan la exploración y los modelos de referencia.

El ensamble promedia las probabilidades de LightGBM, CatBoost, XGBoost e HistGradientBoosting. Usa 20 datos de entrada. Incluye saldo primario, antigüedad media de las cuentas, cuentas secundarias totales y vencidas y sucursal. Cuando falta la sucursal se usa la media histórica del ajuste. No se usa el identificador del cliente. La tasa de la sucursal se suaviza hacia la media del entrenamiento con peso equivalente a 300 créditos. Para cada fila de entrenamiento se excluye su partición mediante cinco pliegues. En períodos posteriores se reutilizan solo los valores aprendidos hasta el 15 de septiembre.

Se probaron 25 configuraciones por familia con Optuna, se revalidaron las cuatro mejores de cada una en la semana siguiente y se compararon especialistas por puntaje, variantes sin sucursal y promedios. Se ordenaron por AUC + AP − 4 × Brier, una puntuación experimental. Las alternativas de calibración isotónica y sigmoide empeoraron el Brier del ensamble en el control de septiembre. Para activar el candidato se exigió mejorar Brier sin retroceder en AUC ni en precisión del 20 % superior en ese control. El corte de 19,66 % maximiza F1 con sensibilidad mínima de 67 % del 25 al 30 de septiembre. No garantiza esa sensibilidad en otros meses.

### Octubre de 2018 · 98.364 desembolsos observados

| Métrica | Modelo de 15 campos | Ensamble |
| --- | ---: | ---: |
| Exactitud | 58,37 % | 59,22 % |
| Precisión | 30,65 % | 31,63 % |
| Sensibilidad | 61,04 % | 63,19 % |
| F1 | 0,4081 | 0,4215 |
| ROC AUC | 0,6275 | 0,6470 |
| AP | 0,3266 | 0,3460 |
| Brier | 0,17422 | 0,17248 |
| Aciertos entre 19.672 alertas | 6.838 | 7.335 |
| Precisión a ese cupo | 34,76 % | 37,29 % |
| Riesgo promedio estimado | 20,64 % | 20,02 % |

El incumplimiento observado fue 23,51 %. A pesar del mejor Brier, el ensamble subestimó la frecuencia media en 3,50 puntos porcentuales. Sin sucursal el AUC fue 0,6305. Hay que evaluar los posibles efectos geográficos, el desfase de las etiquetas y la estabilidad temporal antes de usar el modelo fuera de la demostración. La tasa histórica por sucursal forma parte de los parámetros exportados. Revisar su distribución antes de cualquier publicación.

### Reproducción en Windows

Desde el entorno del proyecto, con los CSV en la raíz, ejecutar

```powershell
.venv/Scripts/python.exe -m pip install -r requirements-avanzado.txt
.venv/Scripts/python.exe entrenar_modelo.py --experimento avanzado
```

El proceso crea o reutiliza la referencia en `artifacts/previo_15_campos`, guarda los ensayos en `artifacts/avanzado` y comprueba la inferencia portable. Añadir `--reusar-busqueda` permite aprovechar las 100 configuraciones locales. El ensamble de 21 campos sigue activo.

## Referencia de 15 campos · Gradient Boosting con vehículo y buró

El modelo seleccionado usa 15 campos. A los nueve anteriores se agregaron
el valor del vehículo, fabricante, cuentas activas, nuevas cuentas, cuota y
monto autorizado primario. Se codifica el fabricante por categorías. Los códigos
minoritarios se representan con la categoría residual. Se conserva el LTV de la
fuente y se modela su diferencia respecto al desembolso y al costo. El caso de
ejemplo es ilustrativo. Los cambios en puntos porcentuales son contrastes con
valores de referencia y no identifican causas.

Se compararon cuatro grupos de variables y cuatro configuraciones de árboles
con dos cortes temporales de septiembre de 2018 (1–7 y 8–15). Se entrenó cada
corte con las fechas anteriores y se eligió el menor Brier medio. La combinación
seleccionada usa 165 iteraciones, hasta 25 hojas, mínimo 100 registros por hoja,
tasa de aprendizaje 0,045 y regularización L2 de 12. Tras entrenar hasta el 15,
la calibración sigmoide del 16 al 24 empeoró el Brier en el control del 25 al 30
(0,15720 frente a 0,15684), por lo que se conservó la probabilidad original.
La regla de promoción exigió menor Brier y precisión igual o superior para el
20 % de mayor riesgo. El corte por F1 se fijó en el control de septiembre.

### Comparación retrospectiva en los 98.364 desembolsos de octubre de 2018

| Indicador | Nueve campos | Quince campos |
| --- | ---: | ---: |
| Umbral por F1 | 19,72 % | 21,00 % |
| Precisión de alertas | 29,08 % | 30,65 % |
| Sensibilidad | 69,29 % | 61,04 % |
| Exactitud | 53,03 % | 58,37 % |
| F1 | 0,4096 | 0,4081 |
| ROC AUC | 0,6180 | 0,6275 |
| Brier | 0,17476 | 0,17422 |
| Precisión entre los 19.672 casos de mayor riesgo | 33,36 % | 34,76 % |
| Riesgo medio estimado | 21,16 % | 20,64 % |

La tasa observada fue 23,51 %. La clasificación mejoró en precisión, pero
detectó menos incumplimientos al usar el corte por F1. La subestimación media
aumentó de 2,35 a 2,88 puntos porcentuales. El panel muestra la frecuencia
observada en el decil de riesgo de octubre correspondiente, si existe.
La comparación se limita a desembolsos históricos. Octubre ya se había explorado,
se desconoce la disponibilidad de etiquetas en cada fecha y noviembre carece de
etiquetas. Se requiere validación posterior antes de cualquier uso en decisiones reales.

## Presentación sin conexión

Abre `outputs/Invoicia.html` con doble clic. El archivo incluye Plotly, los estilos,
los gráficos, el modelo y los agregados. Se regenera al ejecutar `exportar_pages.py`.
No contiene los CSV ni registros individuales. Los parámetros del modelo son visibles
para quien tenga una copia del HTML.

## Abrir y publicar con GitHub Pages

Abre `index.html` en el navegador para probar la versión web. Los filtros, la
descarga de agregados y la evaluación se ejecutan en el navegador. Los gráficos
cargan Plotly por internet.

Si el repositorio ya publica `main` desde `/ (root)`, sube estos cambios para que
GitHub Pages use `index.html` como portada.

```powershell
git add -u -- '*.py'
git add entrenar_modelo.py app.py index.html pages/ assets/ credito/ exportar_pages.py requirements-avanzado.txt notebooks/ tests/ README.md
git commit -m "Actualizar entrenamiento y tablero de Invoicia"
git push origin main
```

Espera a que termine el despliegue de Pages en **Actions** y abre
[Invoicia](https://bobovro.github.io/Invoicia/). Prueba **Evaluar solicitud →
Cargar ejemplo → Calcular riesgo**. El valor de ejemplo cambia si se actualiza
el modelo.

El archivo `pages/datos.js` contiene agregados por período y segmento,
figuras y parámetros del modelo. Los visitantes pueden descargar ese archivo.
Los CSV originales y las predicciones individuales se mantienen en local.
Cuando cambien el entrenamiento o las agregaciones, regenera los datos con
`.venv/Scripts/python.exe exportar_pages.py` desde la raíz del repositorio.

## Preguntas de negocio y notebooks

Coloca `train.csv` y `test.csv` del reto en la raíz de tu copia local. El repositorio
versiona el código, el notebook y los datos agregados y parámetros de la demo
pública. Los CSV, las predicciones por fila y los artefactos de entrenamiento
se guardan localmente.

- **Pregunta general.** Qué volumen de la cartera histórica se habría conservado
  con distintos umbrales y qué tasa observada habría tenido. La tabla
  **Comparación de reglas** compara cortes de septiembre y un cupo de revisión del 20 % sobre los
  créditos desembolsados en octubre. El objetivo comercial de aumentar
  aprobaciones requiere observar el universo de solicitudes.
- **Riesgos.** ¿Qué probabilidad tiene un cliente de incumplir el pago de su primera cuota?
  **Evaluar solicitud** presenta la estimación individual, la referencia histórica de su tramo,
  los factores que modifican el resultado y una señal para revisión humana.
- **Ventas.** Qué grupos por empleo e historial, fabricante y LTV combinan volumen
  con tasas históricas menores. Se muestran los códigos de fabricante de la fuente.

El [notebook de exploración](notebooks/UPC_EDA_y_Preparacion_Invoicia.ipynb)
incorpora el análisis de **Misión Académica (2)** y llama a las mismas reglas
de lectura, duraciones y agregación del tablero. El
[notebook de comparación](notebooks/UPC_Comparacion_Modelos_Invoicia.ipynb)
incorpora las ideas de **Copia de Análisis dataset** y ejecuta el mismo módulo
`credito/comparacion.py` que genera la referencia histórica de 15 campos.

Para ejecutarlos en Colab, clona el repositorio actualizado, coloca los CSV en
la carpeta del proyecto y usa esa copia del notebook. Para ejecutarlos en VS Code,
abre el repositorio y usa un kernel con `requirements-avanzado.txt`, Matplotlib y Seaborn.

## Ejecutar en Windows / PowerShell

El entorno `.venv` pertenece a este proyecto. No hace falta activarlo:

```powershell
python3 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements-avanzado.txt
# En una copia nueva con ambos CSV en la raíz
.venv/Scripts/python.exe entrenar_modelo.py
.venv/Scripts/python.exe app.py
```

Abrir **http://127.0.0.1:8050**. Si el puerto está ocupado:

```powershell
.venv/Scripts/python.exe app.py --port 8051
```

Detener con Ctrl+C. **No es necesario entrenar para abrir el boceto.** Si `.venv`
ya existe con las dependencias, basta con ejecutar el último comando. La app no
entrena al abrirse ni al pulsar «Calcular riesgo».

Después de modificar archivos `.py`, detener la instancia anterior y volver a
iniciar `app.py`; luego recargar el navegador con Ctrl+Shift+R. Un proceso antiguo
puede seguir sirviendo una interfaz anterior con los estilos nuevos.

## Organización

| Archivo | Responsabilidad |
| --- | --- |
| `app.py` | Inicia Dash y expone `server` para un servidor WSGI. |
| `credito/datos.py` | Carga, controles de calidad, reglas deterministas y partición temporal. |
| `credito/modelos.py` | Preparador ajustado solo con entrenamiento, regresión logística L2, Gaussian Naive Bayes y métricas. |
| `entrenar_modelo.py` | Entrada única para entrenar y reproducir estudios. |
| `credito/entrenamiento.py` y `credito/ajuste_final.py` | Preparación, ajuste, validación y activación del ensamble. |
| `credito/experimentos/` | Estudios anteriores con salidas aisladas. |

| `explore_data.py` | Genera estadísticas y seis gráficos HTML de exploración. |
| `credito/tablero.py` | Vistas, navegación y callbacks de la interfaz. |
| `credito/componentes.py` | Componentes visuales compartidos. |
| `credito/analitica.py` | Agregaciones, filtros y figuras del histórico. |
| `credito/servicios.py` | Contrato de evaluación, modo boceto y adaptador explícito del experimento. |
| `assets/style.css` | Estilos adaptables de la interfaz. |
| `assets/icons/` | Iconos SVG locales; no requiere recursos de terceros. |
| `tests/` | Comprobaciones de cálculos, preparación, filtros e inferencia. |

## Regenerar la referencia anterior de 15 campos

```powershell
.venv/Scripts/python.exe entrenar_modelo.py --experimento comparacion
```

Esta comparación queda en `artifacts/previo_15_campos/`. Para consultar el modelo activo, abre el tablero con `python app.py`.

En **Evaluar solicitud**, pulsa **Cargar ejemplo** y **Calcular riesgo**.
Abre **Cómo funciona el modelo**, debajo del formulario, para consultar las
variables, la validación y el cambio de precisión del modelo activo.
El resultado compara el riesgo estimado con el umbral elegido en
septiembre, muestra la clasificación simulada y detalla las entradas y las
métricas retrospectivas de octubre. Las comparaciones cambian un dato o un grupo
de datos por una referencia ilustrativa y expresan el cambio en puntos porcentuales.
El inicio con `--modelo` comprueba el CSV y la correspondencia entre el modelo y
el informe. Los parámetros se exportan una vez y la inferencia usa NumPy en Dash
y JavaScript en GitHub Pages. Los candidatos adicionales distinguen los códigos
de buró sin calificación y evalúan consultas, duración del historial y monto a
desembolsar. Los umbrales del tablero son escenarios académicos.

### Referencia anterior de nueve campos

Como referencia, se comparan ocho variantes de Gradient Boosting. Mantiene una
familia con siete campos y añade otra con cuentas primarias totales, cuentas
primarias vencidas y su proporción. Los hiperparámetros se comparan por AP del
1 al 15 de septiembre con modelos entrenados en agosto.

Se reajusta el candidato con datos hasta el 15 de septiembre. Se estima la
calibración sigmoide del 16 al 24 y se comprueba por Brier del 25 al 30.
En ese experimento se elegía el modelo ajustado si mejoraba el Brier o la precisión entre
el 20 % de mayor riesgo en ese control y mantiene al menos el valor de la otra
métrica. El umbral de alerta se determina por F1 en el mismo control.
Octubre aporta métricas retrospectivas, y el protocolo original se conserva como
referencia en las tablas de comparación.

Para reproducir el notebook en el kernel local de VS Code:

```powershell
.venv/Scripts/python.exe -m pip install matplotlib seaborn ipykernel
```

Selecciona `.venv` como kernel de
[UPC_Comparacion_Modelos_Invoicia.ipynb](notebooks/UPC_Comparacion_Modelos_Invoicia.ipynb).

## Publicar la demo en Render

Render ejecuta Dash y crea el enlace público a partir del código en GitHub. La
demo usa agregados de la cartera y parámetros del modelo. Los CSV del reto y las
predicciones individuales se quedan en tu equipo. El formulario sirve para probar
el modelo con solicitudes de ejemplo.

1. Desde PowerShell, genera el archivo de la demo con el modelo ya entrenado.

   ```powershell
   .venv/Scripts/python.exe -m credito.demo
   ```

2. Sube a GitHub los archivos de este cambio.

   ```powershell
   git add README.md credito/analitica.py credito/demo.py credito/servicios.py credito/tablero.py requirements.txt requirements-web.txt web.py
   git commit -m "Preparar demo web de Invoicia"
   git push origin main
   ```

3. Abre el [panel de Render](https://dashboard.render.com/), elige **New → Web
   Service** y conecta el repositorio **Bobovro/Invoicia** y su rama **main**.
   Configura **Python 3** y el tipo de instancia **Free**.

   | Campo | Valor |
   | --- | --- |
   | Build Command | `pip install -r requirements-web.txt` |
   | Start Command | `gunicorn --bind 0.0.0.0:$PORT web:server` |
   | Health Check Path | `/health` |

4. En **Advanced → Secret Files**, crea `invoicia_demo.json` y pega el contenido
   completo de `artifacts/invoicia_demo.json`. Puedes copiarlo al portapapeles con
   `Get-Content -Raw -Encoding UTF8 .\artifacts\invoicia_demo.json | Set-Clipboard`.
5. Pulsa **Deploy Web Service**. Cuando aparezca como **Live**, abre el enlace
   `onrender.com`, cambia el filtro del tablero y prueba **Cargar ejemplo → Calcular
   riesgo**. Comparte ese enlace.

La instancia gratuita se suspende tras 15 minutos sin tráfico y se reanuda cuando
alguien abre el enlace. Consulta la [guía de Render](https://render.com/docs/free).

## Cómo se conecta el aprendizaje

El flujo está separado en tres responsabilidades:

```text
CSV → preparación y entrenamiento → modelo + transformaciones + evaluación
                                        ↓ conexión explícita
Formulario → SolicitudCredito → ServicioEvaluacion → ResultadoEvaluacion → vista
```

`crear_app()` utiliza `ServicioBoceto`. El contrato de entrada valida LTV, puntaje,
empleo, cuentas con mora y coherencia del historial. El resultado separa el estado
`pendiente` (sin probabilidad) de `estimado` (probabilidad, versión y advertencias).
Un servicio futuro puede implementar `evaluar(solicitud)` y sustituirse mediante
`crear_app(servicio=servicio)`, sin cambiar los callbacks ni el diseño.

Existe `ServicioModeloLocal(ruta_modelo, ruta_train)` como adaptador del experimento
previo. Verifica la huella del CSV y reutiliza la preparación guardada. Está
desconectado de `app.py` deliberadamente. No basta con tener un archivo de modelo
para considerarlo validado o listo para usar.

## Datos y preparación

Los archivos originales no se modifican ni se mezclan con etiquetas inventadas.
`LOAN_DEFAULT=1` representa incumplimiento de la primera cuota, no impago durante
toda la vida del crédito. `test.csv` no tiene etiquetas y no sirve para calcular
métricas de desempeño.

El modelo inicial usa LTV, puntaje del buró, empleo y cuentas con mora en los seis
meses previos. Se añade un indicador de ausencia de historial. Los ceros del puntaje
se conservan; el empleo vacío se representa como `Sin dato`. La mediana para imputar
y la media y desviación para escalar se ajustan exclusivamente con entrenamiento.
El número de cuentas con mora se transforma con `log(1+x)`. El identificador individual y el indicador de móvil constante se excluyen.

LTV no coincide exactamente con `100 * DISBURSED_AMOUNT / ASSET_COST` en estos
datos. Se conserva el valor original; hace falta confirmar su definición antes de
permitir que un usuario lo calcule a partir de otros montos. No se presupone moneda.
Los saldos negativos se registran en el perfil de calidad, sin eliminarlos por defecto;
no entran en este modelo inicial.

## Experimento previo y alcance

Se conserva como referencia técnica. No se reentrenó como parte del rediseño y no
se presenta como el modelo final en la interfaz. Para reproducirlo por separado:

```powershell
.venv/Scripts/python.exe entrenar_modelo.py --experimento inicial
```

1. Agosto de 2018: ajuste de candidatos y sus transformaciones.
2. Septiembre: selección por menor Brier.
3. Agosto + septiembre: nuevo ajuste del candidato seleccionado y su preparación.
4. Octubre: evaluación final retrospectiva con ROC AUC, AP, Brier y curva de calibración.
5. Noviembre (`test.csv`): predicciones sin evaluación de desempeño.

**Octubre ya se observó en este experimento.** Si sus resultados orientan nuevos
ajustes o selección de variables, no puede seguir presentándose como una prueba
independiente intacta. Hay que definir de nuevo la estrategia de validación o
declarar el alcance exploratorio. Tampoco se conoce cuándo estuvieron disponibles
las etiquetas; la separación temporal por sí sola no prueba una simulación real
de producción.

Se comparan regresión logística con regularización L2 y Gaussian Naive Bayes.
Esta versión usa implementaciones pequeñas en NumPy. Es un punto de partida
distinto del boosting del notebook, no una reproducción de sus resultados.
El modelo JSON incluye sus parámetros, preparación, rango de entrada y huella
del CSV de entrenamiento; no requiere ejecutar un objeto pickle al cargarlo.

Se generan:

- `artifacts/inicial/modelo.json`: modelo y preparación del experimento, desconectados del boceto.
- `artifacts/inicial/evaluacion.json`: candidatos, particiones, desempeño y limitaciones.
- `artifacts/inicial/calidad_datos.json`: perfil de los CSV y tratamientos.
- `artifacts/inicial/predicciones_test.csv`: probabilidades por UNIQUEID de noviembre.

Las probabilidades no están recalibradas. El modelo tiene discriminación limitada
y puede subestimar el riesgo de octubre. No hay umbrales arbitrarios de aprobación,
estimaciones de rentabilidad ni decisiones automáticas. Los datos contienen créditos
desembolsados: no muestran solicitudes rechazadas. Tampoco se conoce cuándo estuvo
disponible cada etiqueta, por lo que la evaluación temporal es retrospectiva.

## Comprobar

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

Las pruebas verifican métricas contra resultados conocidos, empates, persistencia,
separación temporal, filtros, exportación, navegación, validación y la conexión de
un servicio alternativo mediante callbacks Dash. También comprueban que el boceto
no carga modelos y nunca retorna una probabilidad pendiente. No reemplazan las
pruebas visuales y de uso con personas de riesgo y ventas.

Para generar la exploración por separado:

```powershell
.venv/Scripts/python.exe explore_data.py
```

Los CSV de estadísticas y gráficos HTML se guardan en `outputs/exploracion/`.
Conserva `plotly.min.js` junto a los HTML para abrirlos sin conexión. Los recortes
y muestras se indican en los títulos; las estadísticas se calculan con el histórico
completo. Son salidas de análisis, no un reporte académico redactado.

## Pendientes del reto

- Acordar y sustentar preguntas de negocio con el equipo.
- Investigar la calibración sin reutilizar octubre para ajustar y evaluar el mismo cambio.
- Evaluar utilidad para ventas con las limitaciones de los datos disponibles.
- Completar pruebas de uso con los equipos de ventas y riesgos.
- Desplegar en un ambiente de pruebas en la nube. El código expone `app:server`;
  en Linux se puede iniciar con `gunicorn app:server --bind 0.0.0.0:8050`.
  Antes de publicar debe revisarse qué datos pueden distribuirse con la aplicación.
- Preparar el reporte, presentación y reparto de roles según el enunciado.

Este README es documentación técnica del código, no el reporte académico final.
El desarrollo recibió asistencia de IA generativa. Los integrantes deben revisar
el código, comprender sus decisiones y declarar su uso; los documentos y diapositivas
finales corresponden a los miembros del equipo conforme al enunciado.
