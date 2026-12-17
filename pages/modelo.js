"use strict";

// Misma preparación y recorridos que credito/modelo_portable.py.
function predecirModelo(modelo, solicitud) {
  const entrada = {
    LTV: solicitud.ltv,
    PERFORM_CNS_SCORE: solicitud.puntaje,
    MORA_LOG: Math.log1p(solicitud.mora),
    SIN_HISTORIAL_BURO: Number(solicitud.puntaje === 0),
    PUNTAJE_CALIFICADO: solicitud.puntaje >= 300 && solicitud.puntaje <= 890 ? solicitud.puntaje : 0,
    NO_CALIFICADO: Number(solicitud.puntaje !== 0 && (solicitud.puntaje < 300 || solicitud.puntaje > 890)),
    DELINQUENT_ACCTS_IN_LAST_SIX_MONTHS: solicitud.mora,
    ...solicitud.ampliada,
  };
  if (modelo.columnas.includes("PROPORCION_PRIMARIAS_VENCIDAS")) {
    const total = entrada.PRI_NO_OF_ACCTS;
    entrada.PROPORCION_PRIMARIAS_VENCIDAS = total === 0
      ? 0
      : Math.max(0, Math.min(1, entrada.PRI_OVERDUE_ACCTS / total));
  }
  if (modelo.columnas.includes("DIFERENCIA_LTV")) {
    entrada.DIFERENCIA_LTV = entrada.LTV - 100 * entrada.DISBURSED_AMOUNT / entrada.ASSET_COST;
    entrada.DIFERENCIA_MONTO = entrada.LTV * entrada.ASSET_COST / 100 - entrada.DISBURSED_AMOUNT;
  }
  if (modelo.columnas.includes("CUOTA_RELATIVA")) {
    entrada.CUOTA_RELATIVA = entrada.PRIMARY_INSTAL_AMT / entrada.DISBURSED_AMOUNT;
    entrada.ACTIVAS_RELATIVAS = entrada.PRI_ACTIVE_ACCTS / Math.max(1, entrada.PRI_NO_OF_ACCTS);
  }
  for (const campo of modelo.columnas) {
    if (campo.startsWith("FAB_")) entrada[campo] = Number(entrada.MANUFACTURER_ID === Number(campo.slice(4)));
  }
  if (modelo.tipo === "BoostingAvanzado") return avanzado(modelo, entrada, solicitud.empleo);
  const valores = modelo.columnas.map((campo, i) => {
    const valor = Number.isFinite(entrada[campo]) ? entrada[campo] : modelo.medianas[i];
    return (valor - modelo.media[i]) / modelo.escala[i];
  });
  valores.push(...modelo.empleos.map(empleo => Number(empleo === solicitud.empleo)));

  switch (modelo.tipo) {
    case "HistGradientBoostingClassifier": {
      const probabilidad = sigmoide(modelo.arboles.reduce((logit, arbol) => logit + recorrerArbol(arbol, valores), modelo.base));
      if (!modelo.calibracion) return probabilidad;
      const p = Math.max(1e-12, Math.min(1 - 1e-12, probabilidad));
      const logit = Math.log(p) - Math.log1p(-p);
      return sigmoide(modelo.calibracion.intercepto + modelo.calibracion.pendiente * logit);
    }
    case "DecisionTreeClassifier":
    case "RandomForestClassifier": {
      const valores32 = valores.map(Math.fround);
      const suma = modelo.arboles.reduce((total, arbol) => total + recorrerArbol(arbol, valores32), 0);
      return suma / modelo.arboles.length;
    }
    case "LogisticRegression":
      return sigmoide(modelo.coef.reduce((logit, peso, i) => logit + peso * valores[i], modelo.sesgo));
    case "MLPClassifier": {
      let capa = valores;
      modelo.pesos.forEach((pesos, i) => {
        const ultima = i === modelo.pesos.length - 1;
        capa = modelo.sesgos[i].map((sesgo, j) => {
          const activacion = capa.reduce((total, valor, k) => total + valor * pesos[k][j], sesgo);
          return ultima ? activacion : Math.max(0, activacion);
        });
      });
      return sigmoide(capa[0]);
    }
    default:
      throw new Error("Modelo incompatible.");
  }
}

function recorrerArbol(arbol, valores) {
  let nodo = 0;
  while (arbol.izquierda[nodo] >= 0) {
    nodo = valores[arbol.variable[nodo]] <= arbol.umbral[nodo]
      ? arbol.izquierda[nodo]
      : arbol.derecha[nodo];
  }
  return arbol.valor[nodo];
}

function sigmoide(valor) {
  return 1 / (1 + Math.exp(-valor));
}


function avanzado(modelo, e, empleo) {
  e.FRACCION_NUEVAS = e.NEW_ACCTS_IN_LAST_SIX_MONTHS / Math.max(1, e.PRI_NO_OF_ACCTS + e.SEC_NO_OF_ACCTS);
  e.CONSULTAS_NUEVAS = e.NO_OF_INQUIRIES / (1 + e.NEW_ACCTS_IN_LAST_SIX_MONTHS);
  e.USO_CREDITO = e.PRI_CURRENT_BALANCE / Math.max(1, e.PRI_SANCTIONED_AMOUNT);
  e.SALDO_RELATIVO = e.PRI_CURRENT_BALANCE / e.DISBURSED_AMOUNT;
  e.VENCIDAS_SEC_PCT = e.SEC_OVERDUE_ACCTS / Math.max(1, e.SEC_NO_OF_ACCTS);
  e.INTENSIDAD_MORA = e.DELINQUENT_ACCTS_IN_LAST_SIX_MONTHS / (1 + e.CREDIT_HISTORY_LENGTH_MONTHS);
  e.LTV_PUNTAJE = e.LTV * e.PUNTAJE_CALIFICADO;
  e.CUOTA_SALDO = e.PRIMARY_INSTAL_AMT / Math.max(1, e.PRI_CURRENT_BALANCE);
  e.ANTIGUEDAD_RELATIVA = e.AVERAGE_ACCT_AGE_MONTHS / Math.max(1, e.CREDIT_HISTORY_LENGTH_MONTHS);
  for (const tipo of ["Salaried", "Self employed", "Sin dato"]) e["EMPLEO_" + tipo] = Number(empleo === tipo);
  if (modelo.sucursales) {
    e.TASA_SUCURSAL = modelo.sucursales.tasas[e.BRANCH_ID] ?? modelo.sucursales.media;
  }
  if (modelo.proveedores) {
    e.TASA_PROVEEDOR = modelo.proveedores.tasas[e.SUPPLIER_ID] ?? modelo.proveedores.media;
  }
  const x = modelo.columnas.map(k => Math.fround(e[k]));
  if (!x.every(Number.isFinite)) throw new Error("Faltan variables del modelo");
  const pred = modelo.componentes.map(c => {
    let suma = c.base;
    for (const t of c.arboles ?? []) suma += recorrerArbol(t, x);
    for (const t of c.simetricos ?? []) {
      let hoja = 0;
      t.variable.forEach((j, i) => { if (x[j] > t.umbral[i]) hoja |= 1 << i; });
      suma += t.valor[hoja];
    }
    const prob = sigmoide(suma);
    return prob / (prob + (modelo.peso_positivo ?? 1) * (1 - prob));
  });
  const p = modelo.especialistas ? pred[Number(e.PUNTAJE_CALIFICADO > 0)] : pred.reduce((a,b) => a+b,0) / pred.length;
  const c = modelo.calibracion;
  if (!c) return p;
  if (!c.x) {
    const q = Math.min(1-1e-12,Math.max(1e-12,p));
    return sigmoide(c.intercepto + c.pendiente * (Math.log(q) - Math.log1p(-q)));
  }
  const i = c.x.findIndex(v => v >= p);
  if (i < 0) return c.y.at(-1);
  if (i === 0) return c.y[0];
  return c.y[i-1] + (p-c.x[i-1]) * (c.y[i]-c.y[i-1]) / (c.x[i]-c.x[i-1]);
}
