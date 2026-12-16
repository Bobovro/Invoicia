# Invoicia · Créditos vehiculares · reto UPC

Invoicia se puede abrir en GitHub Pages y ejecutar localmente con Python y Dash.
La versión de GitHub Pages muestra la cartera histórica y usa el modelo de la
comparación para evaluar casos de ejemplo. En Dash, el modo local sin argumentos
usa los CSV originales y muestra **Modelo pendiente** en el formulario. Con
`--modelo` activa la estimación.

La interfaz tiene dos vistas dirigidas a riesgo y ventas: **Dashboard** y
**Evaluar solicitud**. Los filtros y la descarga de segmentos funcionan con el
histórico real. La evaluación no guarda solicitudes. La demo con `--modelo` usa el modelo de la comparación. La calidad de datos,
preparación, entrenamiento y validación se documentan y ejecutan fuera de la
interfaz, en los scripts y artefactos del proyecto.

## Abrir y publicar con GitHub Pages

Abre `index.html` en el navegador para probar la versión web. Los filtros, la
descarga de agregados y la evaluación se ejecutan en el navegador. Los gráficos
cargan Plotly por internet.

Si el repositorio ya publica `main` desde `/ (root)`, sube estos cambios para que
GitHub Pages use `index.html` como portada.

```powershell
git add .nojekyll index.html pages/ assets/style.css exportar_pages.py README.md
git commit -m "Publicar Invoicia en GitHub Pages"
git push origin main
```

Espera a que termine el despliegue de Pages en **Actions** y abre
[Invoicia](https://bobovro.github.io/Invoicia/). Prueba **Evaluar solicitud →
Cargar ejemplo → Revisar solicitud**. La estimación del caso de ejemplo con el
modelo actual es 21,2 %.

El archivo `pages/datos.js` contiene agregados por período y segmento,
figuras y parámetros del modelo. Los visitantes pueden descargar ese archivo.
Los CSV originales y las predicciones individuales se mantienen en local.
Cuando cambien el entrenamiento o las agregaciones, regenera los datos con
`.venv/Scripts/python.exe exportar_pages.py` desde la raíz del repositorio.

## Datos y notebook

Coloca `train.csv` y `test.csv` del reto en la raíz de tu copia local. El repositorio
versiona el código, el notebook y los datos agregados y parámetros de la demo
pública. Los CSV, las predicciones por fila y los artefactos de entrenamiento
se guardan localmente.

[Notebook de comparación](notebooks/UPC_Comparacion_Modelos_Invoicia.ipynb)
reproduce las métricas y los gráficos con esos dos CSV. Sigue el apartado de demo
para generar los artefactos que utiliza el formulario.

## Ejecutar en Windows / PowerShell

El entorno `.venv` pertenece a este proyecto. No hace falta activarlo:

```powershell
python3 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe app.py
```

Abrir **http://127.0.0.1:8050**. Si el puerto está ocupado:

```powershell
.venv/Scripts/python.exe app.py --port 8051
```

Detener con Ctrl+C. **No es necesario entrenar para abrir el boceto.** Si `.venv`
ya existe con las dependencias, basta con ejecutar el último comando. La app no
entrena al abrirse ni al pulsar «Revisar solicitud».

Después de modificar archivos `.py`, detener la instancia anterior y volver a
iniciar `app.py`; luego recargar el navegador con Ctrl+Shift+R. Un proceso antiguo
puede seguir sirviendo una interfaz anterior con los estilos nuevos.

## Organización

| Archivo | Responsabilidad |
| --- | --- |
| `app.py` | Inicia Dash y expone `server` para un servidor WSGI. |
| `credito/datos.py` | Carga, controles de calidad, reglas deterministas y partición temporal. |
| `credito/modelos.py` | Preparador ajustado solo con entrenamiento, regresión logística L2, Gaussian Naive Bayes y métricas. |
| `train_model.py` | Reproduce el experimento previo en NumPy. |
| `comparar_modelos.py` y `credito/comparacion.py` | Comparan cinco clasificadores y guardan el modelo de la demo. |
| `explore_data.py` | Genera estadísticas y seis gráficos HTML de exploración. |
| `credito/tablero.py` | Vistas, navegación y callbacks de la interfaz. |
| `credito/componentes.py` | Componentes visuales compartidos. |
| `credito/analitica.py` | Agregaciones, filtros y figuras del histórico. |
| `credito/servicios.py` | Contrato de evaluación, modo boceto y adaptador explícito del experimento. |
| `assets/style.css` | Estilos adaptables de la interfaz. |
| `assets/icons/` | Iconos SVG locales; no requiere recursos de terceros. |
| `tests/` | Comprobaciones de cálculos, preparación, filtros e inferencia. |

## Demo con el modelo de la comparación

```powershell
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe comparar_modelos.py
.venv/Scripts/python.exe app.py --modelo
```

Si el entrenamiento ya generó `artifacts/modelo_comparacion.json` y
`artifacts/evaluacion_comparacion.json`, basta con el último comando. En
**Evaluar solicitud**, pulsa **Cargar ejemplo** y **Revisar solicitud**.
El inicio con `--modelo` comprueba el CSV y la correspondencia entre el modelo y el informe. Los parámetros se guardan en JSON y se evalúan con NumPy. `comparar_modelos.py` elige por Brier en septiembre y reporta
octubre como evaluación retrospectiva. Los umbrales son didácticos.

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
   `onrender.com`, cambia el filtro del tablero y prueba **Cargar ejemplo → Revisar
   solicitud**. Comparte ese enlace.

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

Orden recomendado para el siguiente trabajo:

1. Confirmar preguntas de negocio, definición del resultado y variables disponibles
   antes del desembolso. Los cuatro campos actuales son una selección provisional.
2. Revisar calidad, distribución, faltantes y valores especiales; acordar reglas
   reproducibles sin modificar los CSV originales.
3. Diseñar la validación y separar los datos **antes de ajustar** imputaciones,
   escalas o modelos. `test.csv` ya es otro período y no tiene la respuesta.
4. Comparar candidatos con una referencia sencilla, revisar discriminación,
   calibración y utilidad para el equipo. Registrar limitaciones y versiones.
5. Congelar el modelo y sus transformaciones, conectar un `ServicioEvaluacion` y
   probar el recorrido completo. El entrenamiento ocurre fuera de la interfaz;
   el formulario solo ejecutará inferencia.

Los límites actuales del formulario (LTV 0–100, puntaje 0–890, mora 0–20) son
reglas provisionales de captura de este prototipo, no una política crediticia.
Revisarlos al fijar el contrato y la selección final de variables.

## Datos y preparación

Los archivos originales no se modifican ni se mezclan con etiquetas inventadas.
`LOAN_DEFAULT=1` representa incumplimiento de la primera cuota, no impago durante
toda la vida del crédito. `test.csv` no tiene etiquetas y no sirve para calcular
métricas de desempeño.

El modelo inicial usa LTV, puntaje del buró, empleo y cuentas con mora en los seis
meses previos. Se añade un indicador de ausencia de historial. Los ceros del puntaje
se conservan; el empleo vacío se representa como `Sin dato`. La mediana para imputar
y la media y desviación para escalar se ajustan exclusivamente con entrenamiento.
El número de cuentas con mora se transforma con `log(1+x)`. Los códigos identificadores
y el indicador de móvil constante no entran al modelo.

LTV no coincide exactamente con `100 * DISBURSED_AMOUNT / ASSET_COST` en estos
datos. Se conserva el valor original; hace falta confirmar su definición antes de
permitir que un usuario lo calcule a partir de otros montos. No se presupone moneda.
Los saldos negativos se registran en el perfil de calidad, sin eliminarlos por defecto;
no entran en este modelo inicial.

## Experimento previo y alcance

Se conserva como referencia técnica. No se reentrenó como parte del rediseño y no
se presenta como el modelo final en la interfaz. Para reproducirlo por separado:

```powershell
.venv/Scripts/python.exe train_model.py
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

- `artifacts/modelo.json`: modelo y preparación del experimento, desconectados del boceto.
- `artifacts/evaluacion.json`: candidatos, particiones, desempeño y limitaciones.
- `artifacts/calidad_datos.json`: perfil de los CSV y tratamientos.
- `artifacts/predicciones_test.csv`: probabilidades por UNIQUEID de noviembre.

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
- Ampliar y documentar la selección de variables y las comparaciones de modelos.
- Investigar la calibración sin reutilizar octubre para ajustar y evaluar el mismo cambio.
- Evaluar utilidad para ventas con las limitaciones de los datos disponibles.
- Completar la inspección visual en escritorio y móvil y las pruebas de uso.
- Desplegar en un ambiente de pruebas en la nube. El código expone `app:server`;
  en Linux se puede iniciar con `gunicorn app:server --bind 0.0.0.0:8050`.
  Antes de publicar debe revisarse qué datos pueden distribuirse con la aplicación.
- Preparar el reporte, presentación y reparto de roles según el enunciado.

Este README es documentación técnica del código, no el reporte académico final.
El desarrollo recibió asistencia de IA generativa. Los integrantes deben revisar
el código, comprender sus decisiones y declarar su uso; los documentos y diapositivas
finales corresponden a los miembros del equipo conforme al enunciado.
