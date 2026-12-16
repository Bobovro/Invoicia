"use strict";

const nodo = id => document.getElementById(id);
const demo = window.INVOICIA;
const formatoNumero = new Intl.NumberFormat("es-CO", { useGrouping: "always" });
const formatoPorcentaje = new Intl.NumberFormat("es-CO", {
  minimumFractionDigits: 1,
  maximumFractionDigits: 1,
});
const numero = valor => formatoNumero.format(valor);
const porcentaje = valor => formatoPorcentaje.format(100 * valor) + " %";

function opciones(id, etiquetas, placeholder) {
  const select = nodo(id);
  if (placeholder) select.add(new Option(placeholder, ""));
  for (const [valor, nombre] of Object.entries(etiquetas)) {
    select.add(new Option(nombre, valor));
  }
}

function vistaActiva() {
  if (location.hash === "#contenido") return;
  const actual = location.hash === "#solicitud" ? "solicitud" : "historico";
  for (const vista of ["historico", "solicitud"]) {
    const activa = vista === actual;
    nodo(vista).hidden = !activa;
    const enlace = nodo("nav-" + vista);
    enlace.classList.toggle("activo", activa);
    if (activa) enlace.setAttribute("aria-current", "page");
    else enlace.removeAttribute("aria-current");
  }
  nodo("ruta-actual").textContent = actual === "historico" ? "Dashboard" : "Evaluar solicitud";
  window.scrollTo(0, 0);
  if (actual === "historico") dibujarGraficos();
}

function seleccion() {
  const periodo = nodo("periodo").value;
  const segmento = nodo("segmento").value;
  return { periodo, segmento, datos: demo.periodos[periodo][segmento] };
}

function actualizarCartera() {
  const { datos } = seleccion();
  const { indicadores, segmentos } = datos;
  nodo("creditos").textContent = numero(indicadores.creditos);
  nodo("incumplimientos").textContent = numero(indicadores.incumplimientos);
  nodo("tasa").textContent = porcentaje(indicadores.tasa);
  nodo("ltv-mediano").textContent = porcentaje(indicadores.ltv_mediano);

  const filas = segmentos.data.map(([n, incumplimientos, tasa, participacion], i) => {
    const fila = document.createElement("tr");
    const valores = [segmentos.index[i], numero(n), porcentaje(participacion), numero(incumplimientos), porcentaje(tasa)];
    valores.forEach(valor => { fila.insertCell().textContent = valor; });
    fila.lastElementChild.className = "tasa-celda";
    return fila;
  });
  nodo("tabla-segmentos").replaceChildren(...filas);
  dibujarGraficos();
}

function cargarGraficos() {
  const script = document.createElement("script");
  script.src = "https://cdn.plot.ly/plotly-basic-4.1.1.min.js";
  script.onload = dibujarGraficos;
  script.onerror = informarGraficos;
  document.head.append(script);
}

function dibujarGraficos() {
  if (!window.Plotly || nodo("historico").hidden) return;
  const { periodo, datos } = seleccion();
  const figuras = { tendencia: demo.tendencias[periodo], segmentos: datos.grafico };
  for (const [id, figura] of Object.entries(figuras)) {
    const { data, layout } = structuredClone(figura);
    Plotly.react(nodo(id), data, layout, { displayModeBar: false, responsive: true })
      .catch(informarGraficos);
  }
}

function informarGraficos() {
  const aviso = nodo("estado-graficos");
  aviso.textContent = "No se pudieron cargar los gráficos. Consulta las cifras en la tabla de segmentos.";
  aviso.hidden = false;
  nodo("graficos-cartera").classList.add("sin-graficos");
}

function exportarCSV() {
  const { periodo, segmento, datos } = seleccion();
  const tabla = datos.segmentos;
  const filas = [["periodo", "dimension", "segmento", ...tabla.columns, "fuente", "definicion_tasa"]];
  tabla.data.forEach((fila, i) => {
    filas.push([
      demo.etiquetas.periodos[periodo], demo.etiquetas.segmentos[segmento], tabla.index[i], ...fila,
      "train.csv", "incumplimientos de primera cuota / creditos; proporcion de 0 a 1",
    ]);
  });
  const csv = filas.map(fila => fila.map(valor => '"' + String(valor).replaceAll('"', '""') + '"').join(",")).join("\r\n");
  const url = URL.createObjectURL(new Blob(["\ufeff", csv], { type: "text/csv;charset=utf-8" }));
  const enlace = document.createElement("a");
  enlace.href = url;
  enlace.download = "cartera_" + periodo + "_" + segmento + ".csv";
  enlace.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function limpiarResultado() {
  nodo("probabilidad").textContent = "—";
  nodo("mensaje-resultado").textContent = "Completa los datos para revisar la solicitud.";
  nodo("detalle-resultado").hidden = true;
}

function actualizarHistorial() {
  const puntaje = nodo("puntaje");
  puntaje.disabled = nodo("historial").value === "no";
  if (puntaje.disabled) puntaje.value = 0;
  else if (puntaje.value === "0") puntaje.value = "";
}

function cargarEjemplo() {
  nodo("ltv").value = 82;
  nodo("empleo").value = "Salaried";
  nodo("historial").value = "si";
  nodo("puntaje").value = 650;
  nodo("mora").value = 1;
  actualizarHistorial();
  limpiarResultado();
}

function evaluar(evento) {
  evento.preventDefault();
  const solicitud = {
    ltv: nodo("ltv").valueAsNumber,
    empleo: nodo("empleo").value,
    puntaje: nodo("puntaje").valueAsNumber,
    mora: nodo("mora").valueAsNumber,
  };
  let probabilidad;
  try {
    probabilidad = predecirModelo(demo.modelo, solicitud);
    if (!Number.isFinite(probabilidad)) throw new Error("Resultado inválido.");
  } catch (error) {
    limpiarResultado();
    nodo("mensaje-resultado").textContent = "El modelo no pudo calcular la estimación.";
    return;
  }
  const campos = {
    LTV: ["LTV", solicitud.ltv],
    PERFORM_CNS_SCORE: ["puntaje de buró", solicitud.puntaje],
    DELINQUENT_ACCTS_IN_LAST_SIX_MONTHS: ["cuentas con mora", solicitud.mora],
  };
  const fuera = Object.entries(demo.informe.rangos)
    .filter(([campo, [min, max]]) => campos[campo][1] < min || campos[campo][1] > max)
    .map(([campo]) => campos[campo][0]);
  nodo("probabilidad").textContent = porcentaje(probabilidad);
  nodo("mensaje-resultado").textContent = "Estimación experimental de la primera cuota.";
  nodo("resultado-ltv").textContent = porcentaje(solicitud.ltv / 100);
  nodo("resultado-empleo").textContent = demo.etiquetas.empleos[solicitud.empleo];
  nodo("resultado-puntaje").textContent = solicitud.puntaje ? numero(solicitud.puntaje) : "Sin historial";
  nodo("resultado-mora").textContent = numero(solicitud.mora);
  nodo("resultado-modelo").textContent = "Modelo: " + demo.informe.elegido;
  nodo("resultado-aviso").textContent = "Probabilidad sin recalibración para un período posterior."
    + (fuera.length ? " Fuera del rango observado: " + fuera.join(", ") + "." : "");
  nodo("detalle-resultado").hidden = false;
  if (matchMedia("(max-width: 760px)").matches) nodo("resultado").scrollIntoView({ block: "nearest" });
}

if (demo?.version === 1) {
  opciones("periodo", demo.etiquetas.periodos);
  opciones("segmento", demo.etiquetas.segmentos);
  opciones("empleo", demo.etiquetas.empleos, "Selecciona una opción");
  nodo("periodo").addEventListener("change", actualizarCartera);
  nodo("segmento").addEventListener("change", actualizarCartera);
  nodo("exportar").addEventListener("click", exportarCSV);
  nodo("ejemplo").addEventListener("click", cargarEjemplo);
  nodo("historial").addEventListener("change", actualizarHistorial);
  nodo("formulario-solicitud").addEventListener("input", limpiarResultado);
  nodo("formulario-solicitud").addEventListener("submit", evaluar);
  window.addEventListener("hashchange", vistaActiva);
  actualizarCartera();
  vistaActiva();
  cargarGraficos();
} else {
  nodo("estado-pagina").textContent = "No se pudieron cargar los datos de la demo. Revisa que pages/datos.js esté publicado.";
  nodo("estado-pagina").hidden = false;
  nodo("exportar").disabled = true;
  nodo("evaluar").disabled = true;
}
