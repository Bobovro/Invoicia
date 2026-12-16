"use strict";

// Misma preparación y recorridos que credito/modelo_portable.py.
function predecirModelo(modelo, solicitud) {
  const entrada = {
    LTV: solicitud.ltv,
    PERFORM_CNS_SCORE: solicitud.puntaje,
    MORA_LOG: Math.log1p(solicitud.mora),
    SIN_HISTORIAL_BURO: Number(solicitud.puntaje === 0),
    DELINQUENT_ACCTS_IN_LAST_SIX_MONTHS: solicitud.mora,
  };
  const valores = modelo.columnas.map((campo, i) => (entrada[campo] - modelo.media[i]) / modelo.escala[i]);
  valores.push(...modelo.empleos.map(empleo => Number(empleo === solicitud.empleo)));

  switch (modelo.tipo) {
    case "HistGradientBoostingClassifier":
      return sigmoide(modelo.arboles.reduce((logit, arbol) => logit + recorrerArbol(arbol, valores), modelo.base));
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
