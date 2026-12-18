"use strict";

const nodo = id => document.getElementById(id);
const demo = window.INVOICIA;
const camposAmpliados = demo?.campos_formulario ?? {};
const formatoNumero = new Intl.NumberFormat("es-CO", { useGrouping: "always" });
const formatoPorcentaje = new Intl.NumberFormat("es-CO", {
  minimumFractionDigits: 1,
  maximumFractionDigits: 1,
});
const numero = valor => formatoNumero.format(valor);
const porcentaje = valor => formatoPorcentaje.format(100 * valor) + " %";
const porcentajeRegla = valor => (100 * valor).toFixed(2).replace(".", ",") + " %";
const camposBase = {
  LTV: ["ltv", "LTV reportado"],
  EMPLOYMENT_TYPE: ["empleo", "Tipo de empleo"],
  PERFORM_CNS_SCORE: ["puntaje", "Puntaje de buró"],
  DELINQUENT_ACCTS_IN_LAST_SIX_MONTHS: ["mora", "Cuentas con mora reciente"],
};

function opciones(id, etiquetas, placeholder) {
  const select = nodo(id);
  if (placeholder) select.add(new Option(placeholder, ""));
  for (const [valor, nombre] of Object.entries(etiquetas)) {
    select.add(new Option(nombre, valor));
  }
}

function vistaActiva() {
  if (location.hash === "#contenido") return;
  const actual = location.hash === "#solicitud" ? location.hash.slice(1) : "historico";
  for (const vista of ["historico", "solicitud"]) {
    const activa = vista === actual;
    nodo(vista).hidden = !activa;
    const enlace = nodo("nav-" + vista);
    enlace.classList.toggle("activo", activa);
    if (activa) enlace.setAttribute("aria-current", "page");
    else enlace.removeAttribute("aria-current");
  }
  nodo("ruta-actual").textContent = nodo("nav-" + actual).textContent.trim();
  window.scrollTo(0, 0);
  if (actual === "historico") dibujarGraficos();
}

function seleccion() {
  const periodo = nodo("periodo").value;
  const segmento = nodo("segmento").value;
  return { periodo, segmento, datos: demo.periodos[periodo][segmento] };
}

function mostrarPrioridades(datos) {
  const elemento = (tipo, clase, texto) => {
    const el = document.createElement(tipo);
    el.className = clase;
    el.textContent = texto;
    return el;
  };
  const tarjetas = elemento("div", "prioridades", "");
  for (const t of datos.tarjetas) {
    const tarjeta = elemento("article", "panel prioridad", "");
    tarjeta.append(elemento("h3", "", t.titulo));
    for (const [clase, etiqueta] of [["bajo", "Menor impago"], ["alto", "Mayor impago"]]) {
      const fila = t[clase];
      if (!fila) {
        tarjeta.append(elemento("p", "ayuda", "Sin grupo en este rango."));
        continue;
      }
      const grupo = elemento("div", clase, "");
      grupo.append(elemento("small", "", etiqueta), elemento("strong", "", fila[0]),
                   elemento("span", "", fila[1] + " de impago · " + fila[2]));
      tarjeta.append(grupo);
    }
    tarjetas.append(tarjeta);
  }
  nodo("prioridades").replaceChildren(elemento("p", "ayuda", datos.referencia), tarjetas);
}

function actualizarCartera() {
  mostrarPrioridades(demo.prioridades[nodo("periodo").value]);
  const { datos } = seleccion();
  const { indicadores, segmentos } = datos;
  nodo("creditos").textContent = numero(indicadores.creditos);
  nodo("incumplimientos").textContent = numero(indicadores.incumplimientos);
  nodo("tasa").textContent = porcentaje(indicadores.tasa);
  nodo("ltv-mediano").textContent = porcentaje(indicadores.ltv_mediano);

  nodo("monto-total").textContent = numero(indicadores.monto);
  nodo("ticket").textContent = numero(Math.round(indicadores.ticket));
  const filas = segmentos.data.map(([n, incumplimientos, tasa, participacion, monto, ticket, cuota], i) => {
    const fila = document.createElement("tr");
    const valores = [segmentos.index[i], numero(n), porcentaje(participacion), numero(monto), numero(Math.round(ticket)), numero(incumplimientos), porcentaje(tasa)];
    valores.forEach(valor => { fila.insertCell().textContent = valor; });
    const barra = document.createElement("div");
    barra.className = "barra-monto";
    barra.appendChild(document.createElement("i")).style.width = cuota * 100 + "%";
    fila.cells[3].append(barra);
    fila.cells[3].title = porcentaje(cuota) + " del monto";
    fila.lastElementChild.className = "tasa-celda " + (tasa > indicadores.tasa ? "superior" : "inferior");
    return fila;
  });
  nodo("tabla-segmentos").replaceChildren(...filas);
  dibujarGraficos();
}

function mostrarEscenarios() {
  const vista = demo.riesgos;
  if (!vista) {
    nodo("riesgos").textContent = "Se necesita la evaluación del ensamble de octubre.";
    return;
  }
  nodo("universo").textContent = vista.universo;
  nodo("nota-calibracion").textContent = vista.calibracion +
    " Las alertas orientan la revisión humana. No representan rechazos.";
  const selector = nodo("regla");
  const filas = vista.reglas.map((regla, i) => {
    selector.add(new Option(regla.titulo, i));
    const fila = document.createElement("tr");
    regla.fila.forEach(valor => { fila.insertCell().textContent = valor; });
    return fila;
  });
  nodo("tabla-escenarios").replaceChildren(...filas);
  function actualizar() {
    const i = selector.value === "" ? -1 : Number(selector.value);
    const regla = vista.reglas[i];
    nodo("lectura-regla").textContent = regla?.lectura ?? "";
    filas.forEach((fila, j) => fila.classList.toggle("seleccionada", j === i));
    nodo("resumen-regla").hidden = !regla;
    if (!regla) return;
    nodo("barras-regla").replaceChildren(...regla.barras.map(([titulo, nota, valor, ancho]) => {
      const bloque = document.createElement("div");
      bloque.className = "medida";
      bloque.innerHTML = '<div class="fila-medida"><span></span><strong></strong></div><div class="pista"><i></i></div><small></small>';
      bloque.querySelector("span").textContent = titulo;
      bloque.querySelector("strong").textContent = valor;
      bloque.querySelector("small").textContent = nota;
      bloque.querySelector("i").style.width = ancho + "%";
      return bloque;
    }));
    mostrarDefiniciones("alertas-regla", regla.alertas);
  }
  const entrada = nodo("limite-impago");
  function simular() {
    const {limite, indice} = elegirEscenario(entrada.value, vista.reglas);
    const regla = vista.reglas[indice];
    selector.value = regla ? String(indice) : "";
    actualizar();
    const resultado = nodo("recomendacion");
    const texto = (tag, valor, clase = "") => {
      const el = document.createElement(tag);
      el.textContent = valor;
      el.className = clase;
      return el;
    };
    let leyenda = limite === null ? "" : "Línea naranja · Tu límite de " + String(limite).replace(".", ",") + " %";
    if (!regla) {
      resultado.replaceChildren(texto("p", limite === null
        ? "Escribe un porcentaje de 0 a 100 con hasta dos decimales."
        : "Ninguna estrategia cumplió este límite en octubre. Prueba un valor mayor.", "lectura"));
    } else {
      const cifras = texto("div", "", "resultado-limite");
      for (const [nombre, dato] of regla.resumen) {
        const grupo = document.createElement("div");
        grupo.append(texto("strong", dato), texto("span", nombre));
        cifras.append(grupo);
      }
      resultado.replaceChildren(cifras, texto("p", regla.estrategia, "estrategia"),
                                texto("p", regla.cambio, "ayuda-limite"));
      leyenda += " · Punto verde del escenario elegido";
    }
    nodo("leyenda-curva").textContent = leyenda;
    dibujarCurva();
  }
  document.querySelectorAll(".opciones-limite button").forEach(boton => {
    boton.addEventListener("click", () => {
      entrada.value = String(parseInt(boton.textContent, 10));
      simular();
    });
  });
  entrada.addEventListener("input", simular);
  selector.addEventListener("change", actualizar);
  simular();
}

function mostrarFichaModelo() {
  if (!demo.ficha_modelo?.length) return;
  const filas = demo.ficha_modelo.map(([titulo, texto]) => {
    const fila = document.createElement("div");
    const nombre = document.createElement("dt");
    const descripcion = document.createElement("dd");
    nombre.textContent = titulo;
    descripcion.textContent = texto;
    fila.append(nombre, descripcion);
    return fila;
  });
  nodo("contenido-ficha-modelo").replaceChildren(...filas);
  nodo("ficha-modelo").hidden = false;
}

function cargarGraficos() {
  if (window.Plotly) return;
  const script = document.createElement("script");
  script.src = "https://cdn.plot.ly/plotly-basic-4.1.1.min.js";
  script.onload = dibujarGraficos;
  script.onerror = informarGraficos;
  document.head.append(script);
}

function elegirEscenario(texto, reglas) {
  const valor = texto.trim().replace(",", ".");
  if (!/^[0-9]{1,3}(?:[.][0-9]{1,2})?$/.test(valor) || Number(valor) > 100) {
    return {limite: null, indice: null};
  }
  const centesimas = Math.round(Number(valor) * 100);
  let indice = null;
  reglas.forEach((r, i) => {
    if (r.automatico && r.minimo !== null && r.minimo <= centesimas &&
        (indice === null || r.cantidad > reglas[indice].cantidad)) indice = i;
  });
  return {limite: centesimas / 100, indice};
}

function dibujarCurva() {
  if (!window.Plotly || !demo.curvas || nodo("historico").hidden) return;
  const {limite, indice} = elegirEscenario(nodo("limite-impago").value, demo.riesgos.reglas);
  const {data, layout} = structuredClone(demo.curvas[indice] ?? demo.curva_neutra);
  if (limite !== null) layout.shapes = [{
    type: "line", xref: "x domain", x0: 0, x1: 1, y0: limite / 100, y1: limite / 100,
    line: {dash: "dot", width: 2, color: "#bd621d"}, layer: "below"
  }];
  Plotly.react(nodo("curva"), data, layout, {displayModeBar: false, responsive: true})
    .catch(informarGraficos);
}

function dibujarGraficos() {
  dibujarCurva();
  if (!window.Plotly || nodo("historico").hidden) return;
  const { periodo, datos } = seleccion();
  const volumen = document.querySelector("#analisis input:checked").value === "volumen";
  nodo("nota-comercial").textContent = volumen ? datos.nota : "Agosto a octubre de 2018 · Primera cuota no pagada al vencimiento.";
  const figuras = { tendencia: volumen ? datos.cruce : demo.tendencias[periodo], segmentos: datos.grafico };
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
  nodo("espera").hidden = false;
  nodo("referencia").hidden = nodo("medidor").hidden = true;
  nodo("probabilidad").textContent = "—";
  nodo("mensaje-resultado").textContent = "Completa los datos para revisar la solicitud.";
  nodo("clasificacion-caso").hidden = true;
  nodo("detalle-resultado").hidden = true;
}

function actualizarHistorial() {
  const puntaje = nodo("puntaje");
  const estado = nodo("historial").value;
  puntaje.disabled = estado !== "si";
  if (puntaje.disabled) puntaje.value = estado === "no" ? 0 : 11;
  else if (puntaje.value !== "" && puntaje.valueAsNumber < 300) puntaje.value = "";
}

function montarCamposAmpliados() {
  const primarias = ["PRI_NO_OF_ACCTS","PRI_ACTIVE_ACCTS","PRI_OVERDUE_ACCTS","PRIMARY_INSTAL_AMT","PRI_SANCTIONED_AMOUNT","PRI_CURRENT_BALANCE"];
  const vehiculo = ["ASSET_COST", "DISBURSED_AMOUNT", "MANUFACTURER_ID", "BRANCH_ID", "SUPPLIER_ID"];
  const inicio = nodo("vehiculo").firstElementChild;
  const claves = [...vehiculo, ...Object.keys(camposAmpliados).filter(k => !vehiculo.includes(k) && !primarias.includes(k)), ...primarias];
  for (const id of claves) {
    const campo = camposAmpliados[id];
    if (!campo) continue;
    const grupo = document.createElement("div");
    grupo.className = "campo";
    const etiqueta = document.createElement("label");
    etiqueta.htmlFor = id;
    etiqueta.textContent = campo.etiqueta;
    const fabricante = id === "MANUFACTURER_ID";
    const control = document.createElement(fabricante || id === "BRANCH_ID" || id === "SUPPLIER_ID" ? "select" : "input");
    control.id = id;
    if (id === "SUPPLIER_ID") {
      control.add(new Option("Sin proveedor conocido", "0"));
      for (const codigo of Object.keys(demo.modelo.proveedores.tasas)) {
        control.add(new Option("Proveedor " + codigo, codigo));
      }
    } else if (id === "BRANCH_ID") {
      control.add(new Option("Selecciona la sucursal", ""));
      control.add(new Option("Sin sucursal conocida", "0"));
      for (const codigo of Object.keys(demo.modelo.sucursales.tasas)) {
        control.add(new Option("Sucursal " + codigo, codigo));
      }
    } else if (fabricante) {
      control.add(new Option("Selecciona un código", ""));
      for (const clave of demo.modelo.columnas.filter(k => k.startsWith("FAB_"))) {
        control.add(new Option("Fabricante " + clave.slice(4), clave.slice(4)));
      }
      control.add(new Option("Otro fabricante", "999"));
    } else {
      control.type = "number";
      if (id !== "PRI_CURRENT_BALANCE") control.min = vehiculo.includes(id) ? ".01" : "0";
      control.step = campo.importe ? "any" : "1";
      control.placeholder = "Ej. " + numero(campo.ejemplo);
    }
    if (fabricante) etiqueta.textContent = "Fabricante · obligatorio";
    if (id === "BRANCH_ID") etiqueta.textContent = "Sucursal de origen · obligatoria";
    control.required = true;
    grupo.append(etiqueta, control);
    if (id === "SUPPLIER_ID") {
      const ayuda = document.createElement("small");
      ayuda.textContent = "Si el código no aparece, usa «Sin proveedor conocido».";
      grupo.append(ayuda);
    }
    if (campo.vehiculo) nodo("vehiculo").insertBefore(grupo, inicio);
    else if (primarias.includes(id)) nodo("campos-ampliados").append(grupo);
    else nodo("buro").append(grupo);
  }
  nodo("primarias").hidden = !nodo("campos-ampliados").childElementCount;
}

let indiceEjemplo = 0;

function cargarEjemplo() {
  nodo("historial").value = "si";
  const [nombre, caso] = demo.ejemplos_solicitud[indiceEjemplo];
  const ejemplo = caso ?? {
    LTV: 82, EMPLOYMENT_TYPE: "Salaried", PERFORM_CNS_SCORE: 650, DELINQUENT_ACCTS_IN_LAST_SIX_MONTHS: 1,
  };
  for (const [campo, [id]] of Object.entries(camposBase)) nodo(id).value = ejemplo[campo];
  for (const [id, campo] of Object.entries(camposAmpliados)) nodo(id).value = ejemplo[id] ?? campo.ejemplo;
  actualizarHistorial();
  limpiarResultado();
  const boton = nodo("ejemplo");
  boton.lastChild.textContent = ` ${indiceEjemplo + 1}/4 - ${nombre} | Siguiente`;
  indiceEjemplo = (indiceEjemplo + 1) % demo.ejemplos_solicitud.length;
}

function valorEntendido(campo, valor) {
  if (campo === "SUPPLIER_ID" && valor === 0) return "Sin proveedor conocido";
  if (campo === "BRANCH_ID" && valor === 0) return "Sin sucursal conocida";
  if (campo === "MANUFACTURER_ID" && valor === 999) return "Otro fabricante";
  if (campo === "LTV") return porcentaje(valor / 100);
  if (campo === "EMPLOYMENT_TYPE") return demo.etiquetas.empleos[valor];
  if (campo === "PERFORM_CNS_SCORE" && valor < 300) return valor === 0 ? "Sin historial" : "Buró sin calificación";
  return numero(valor);
}

function mostrarDefiniciones(destino, pares) {
  const filas = pares.map(([titulo, texto]) => {
    const fila = document.createElement("div");
    const etiqueta = document.createElement("dt");
    const valor = document.createElement("dd");
    etiqueta.textContent = titulo;
    valor.textContent = texto;
    fila.append(etiqueta, valor);
    return fila;
  });
  nodo(destino).replaceChildren(...filas);
}

function mostrarClasificacion(solicitud, probabilidad, valores) {
  const { umbral, ...metricas } = demo.informe.metricas_validacion ?? {};
  const disponible = Number.isFinite(umbral);
  for (const id of ["clasificacion-caso", "explicacion-caso", "metricas-caso"]) nodo(id).hidden = !disponible;
  if (!disponible) return;

  const cumple = probabilidad < umbral;
  const etiqueta = cumple ? "Sin alerta del modelo" : "Revisión prioritaria";
  const comparacion = cumple ? "está por debajo" : "alcanza o supera";
  nodo("clasificacion-caso").className = "clasificacion-caso " + (cumple ? "cumple" : "fuera-criterio");
  nodo("decision-caso").textContent = etiqueta;
  nodo("razon-caso").textContent = "La probabilidad estimada de " + porcentajeRegla(probabilidad)
    + " " + comparacion + " el umbral de " + porcentajeRegla(umbral) + ".";

  const contrastes = [];
  for (const referencia of demo.referencias_explicacion ?? []) {
    if (Object.entries(referencia.valores).every(([campo, valor]) => valores[campo] === valor)) continue;
    const variante = { ...solicitud, ampliada: { ...solicitud.ampliada } };
    for (const [campo, valor] of Object.entries(referencia.valores)) {
      if (Object.hasOwn(camposBase, campo)) variante[camposBase[campo][0]] = valor;
      else variante.ampliada[campo] = valor;
    }
    const cambio = 100 * (probabilidad - predecirModelo(demo.modelo, variante));
    if (Math.abs(cambio) >= .05) contrastes.push({ ...referencia, cambio });
  }
  contrastes.sort((a, b) => Math.abs(b.cambio) - Math.abs(a.cambio));
  const filas = contrastes.slice(0, 3).map(({ etiqueta, referencia, cambio }) => {
    const fila = document.createElement("tr");
    const celda = document.createElement("th");
    celda.scope = "row";
    celda.textContent = etiqueta;
    fila.append(celda);
    fila.insertCell().textContent = referencia;
    fila.insertCell().textContent = (cambio > 0 ? "+" : "") + cambio.toFixed(1).replace(".", ",") + " pp";
    return fila;
  });
  nodo("filas-contrastes").replaceChildren(...filas);
  nodo("tabla-contrastes").hidden = !filas.length;
  nodo("sin-contrastes").hidden = Boolean(filas.length);

  mostrarDefiniciones("lista-metricas-caso", Object.entries(demo.etiquetas_metricas ?? {})
    .filter(([campo]) => Number.isFinite(metricas[campo]))
    .map(([campo, titulo]) => [titulo, ["accuracy", "precision", "recall"].includes(campo)
      ? porcentaje(metricas[campo]) : metricas[campo].toFixed(3).replace(".", ",")]));
}

function evaluar(evento) {
  evento.preventDefault();
  const solicitud = {
    ltv: nodo("ltv").valueAsNumber,
    empleo: nodo("empleo").value,
    puntaje: nodo("puntaje").valueAsNumber,
    mora: nodo("mora").valueAsNumber,
    ampliada: Object.fromEntries(Object.keys(camposAmpliados).map(id => [id, Number(nodo(id).value)])),
  };
  if (solicitud.ampliada.PRI_OVERDUE_ACCTS > solicitud.ampliada.PRI_NO_OF_ACCTS) {
    limpiarResultado();
    nodo("mensaje-resultado").textContent = "Las cuentas primarias vencidas deben estar incluidas en el total de cuentas primarias.";
    return;
  }
  if (solicitud.ampliada.PRI_ACTIVE_ACCTS > solicitud.ampliada.PRI_NO_OF_ACCTS) {
    limpiarResultado();
    nodo("mensaje-resultado").textContent = "El número de cuentas activas supera el total de cuentas primarias.";
    return;
  }
  if (solicitud.ampliada.SEC_OVERDUE_ACCTS > solicitud.ampliada.SEC_NO_OF_ACCTS) {
    limpiarResultado();
    nodo("mensaje-resultado").textContent = "Las cuentas secundarias vencidas superan el total de secundarias.";
    return;
  }
  let probabilidad;
  try {
    probabilidad = predecirModelo(demo.modelo, solicitud);
    if (!Number.isFinite(probabilidad)) throw new Error("Resultado inválido.");
  } catch (error) {
    limpiarResultado();
    nodo("mensaje-resultado").textContent = "El modelo no pudo calcular la estimación.";
    return;
  }
  const valores = Object.fromEntries(Object.entries(camposBase).map(([campo, [id]]) => [campo, solicitud[id]]));
  Object.assign(valores, solicitud.ampliada);
  const etiquetas = Object.fromEntries(Object.entries(camposBase).map(([campo, [, titulo]]) => [campo, titulo]));
  Object.entries(camposAmpliados).forEach(([campo, meta]) => { etiquetas[campo] = meta.etiqueta; });
  const fuera = Object.entries(demo.informe.rangos)
    .filter(([campo, [min, max]]) => valores[campo] < min || valores[campo] > max)
    .map(([campo, [min, max]]) => etiquetas[campo] + " de " + valorEntendido(campo, valores[campo])
      + " fuera del rango observado (" + valorEntendido(campo, min) + " a " + valorEntendido(campo, max) + ").");
  nodo("probabilidad").textContent = porcentaje(probabilidad);
  nodo("espera").hidden = true;
  nodo("medidor").hidden = false;
  const umbral = demo.informe.metricas_validacion.umbral;
  nodo("nivel").style.width = (100 * probabilidad) + "%";
  nodo("corte").style.left = (100 * umbral) + "%";
  nodo("valor-corte").textContent = "Umbral " + porcentaje(umbral);
  const tramo = demo.informe.calibracion_octubre?.find(t => probabilidad >= t.desde && probabilidad <= t.hasta);
  nodo("referencia").hidden = !tramo;
  if (tramo) nodo("grupo-historico").textContent = "De " + numero(tramo.n) + " créditos con riesgo estimado entre "
    + porcentaje(tramo.desde) + " y " + porcentaje(tramo.hasta) + ", el " + porcentaje(tramo.real)
    + " incumplió. El promedio estimado fue " + porcentaje(tramo.predicha) + ".";
  mostrarDefiniciones("datos-caso", Object.entries(valores)
    .map(([campo, valor]) => [etiquetas[campo], valorEntendido(campo, valor)]));
  mostrarClasificacion(solicitud, probabilidad, valores);
  nodo("resultado-modelo").textContent = "Modelo: " + demo.informe.elegido;
  nodo("resultado-aviso").hidden = !fuera.length;
  nodo("resultado-aviso").textContent = fuera.join(" ");
  nodo("detalle-resultado").hidden = false;
  const y = nodo("resultado").getBoundingClientRect().top;
  if (y < 0 || y > innerHeight * .55) nodo("resultado").scrollIntoView({ block: "start" });
}

if (demo?.version === 1) {
  opciones("periodo", demo.etiquetas.periodos);
  opciones("segmento", demo.etiquetas.segmentos);
  opciones("empleo", demo.etiquetas.empleos, "Selecciona una opción");
  nodo("nombre-algoritmo").textContent = demo.modelo.nombre ?? "Gradient Boosting";
  nodo("calibracion-modelo").textContent = demo.ficha_modelo?.find(t => t[0] === "Calibración de octubre")?.[1] ?? "";
  montarCamposAmpliados();
  mostrarEscenarios();
  mostrarFichaModelo();
  nodo("analisis").addEventListener("change", dibujarGraficos);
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
