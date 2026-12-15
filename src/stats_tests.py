"""Brier por sitio y prueba de signos exacta unilateral de la Entrega 3."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from . import guardar_csv


def evaluar_hipotesis(predicciones, *, prueba_rapida, nivel=0.05, tolerancia=1e-12):
    """Calcula Brier por sitio y contrasta si la mediana gana en más sitios."""
    estandar = "PCEN estándar"
    mediana = "PCEN con mediana móvil"
    metodos = ["Log-Mel", estandar, mediana]
    ventana = ["filename", "start", "end"]
    columnas = [*ventana, "sitio", "etiqueta", "metodo", "prob_original", "prob_ruido"]
    faltantes = sorted(set(columnas) - set(predicciones.columns))
    if faltantes:
        raise ValueError(f"Faltan columnas en la tabla de predicciones: {', '.join(faltantes)}")

    tabla = predicciones.loc[:, columnas].copy()
    if tabla.empty or tabla.isna().any().any():
        raise ValueError("La tabla de predicciones debe tener datos y todas sus columnas completas.")
    if set(tabla["metodo"]) != set(metodos):
        raise ValueError("Se requieren predicciones de Log-Mel y las dos variantes de PCEN.")
    if tabla.duplicated([*ventana, "metodo"]).any():
        raise ValueError("Hay más de una predicción del mismo método para un intervalo.")

    grupos = tabla.groupby(ventana, sort=False, observed=True)
    if (grupos.size() != len(metodos)).any():
        raise ValueError("Cada intervalo debe corresponder a los mismos tres métodos.")
    if (grupos[["sitio", "etiqueta"]].nunique() != 1).any().any():
        raise ValueError("El sitio y la etiqueta de un intervalo deben coincidir entre métodos.")

    tabla["etiqueta"] = pd.to_numeric(tabla["etiqueta"], errors="raise")
    if not tabla["etiqueta"].isin([0, 1]).all():
        raise ValueError("Las etiquetas para calcular Brier deben ser 0 o 1.")
    for columna in ("prob_original", "prob_ruido"):
        tabla[columna] = pd.to_numeric(tabla[columna], errors="raise").astype(float)
        if not tabla[columna].between(0, 1).all():
            raise ValueError(f"Las probabilidades de {columna} deben ser números finitos entre 0 y 1.")

    tabla["error_original"] = (tabla["prob_original"] - tabla["etiqueta"]) ** 2
    tabla["error_ruido"] = (tabla["prob_ruido"] - tabla["etiqueta"]) ** 2
    tabla["metodo"] = pd.Categorical(tabla["metodo"], categories=metodos, ordered=True)
    brier_por_sitio = (
        tabla.groupby(["sitio", "metodo"], observed=True, sort=True)
        .agg(
            n_fragmentos=("etiqueta", "size"),
            brier_original=("error_original", "mean"),
            brier_ruido=("error_ruido", "mean"),
        )
        .reset_index()
    )
    brier_por_sitio["deterioro"] = brier_por_sitio["brier_ruido"] - brier_por_sitio["brier_original"]

    comparacion_por_sitio = (
        brier_por_sitio.pivot(index="sitio", columns="metodo", values="deterioro")
        .loc[:, [estandar, mediana]]
        .rename(columns={estandar: "deterioro_estandar", mediana: "deterioro_mediana"})
        .rename_axis(columns=None)
        .reset_index()
    )
    diferencia = comparacion_por_sitio["deterioro_estandar"] - comparacion_por_sitio["deterioro_mediana"]
    comparacion_por_sitio["diferencia_estandar_menos_mediana"] = diferencia
    gana_mediana = diferencia > tolerancia
    gana_estandar = diferencia < -tolerancia
    comparacion_por_sitio["resultado"] = np.select(
        [gana_mediana, gana_estandar], ["Gana mediana móvil", "Gana PCEN estándar"], default="Empate"
    )

    victorias = int(gana_mediana.sum())
    derrotas = int(gana_estandar.sum())
    n_sin_empate = victorias + derrotas
    valor_p = float(binomtest(victorias, n_sin_empate, p=0.5, alternative="greater").pvalue) if n_sin_empate else None

    if prueba_rapida:
        interpretacion = "Prueba rápida de funcionamiento. La decisión sobre la hipótesis requiere la ejecución completa."
    elif valor_p is None:
        interpretacion = "Todos los sitios empataron. La prueba de signos requiere al menos un sitio sin empate."
    elif valor_p <= nivel:
        interpretacion = (
            "Hay evidencia de que PCEN con mediana móvil presenta menor deterioro "
            "en más del 50 % de los sitios sin empate, al nivel establecido."
        )
    else:
        interpretacion = (
            "Con esta evaluación, la evidencia es insuficiente para sostener que PCEN con mediana móvil "
            "presenta menor deterioro en más del 50 % de los sitios sin empate."
        )

    resumen = {
        "prueba_rapida": bool(prueba_rapida),
        "n_sitios_evaluados": int(len(comparacion_por_sitio)),
        "n_sitios_sin_empate": n_sin_empate,
        "n_empates": int(len(comparacion_por_sitio)) - n_sin_empate,
        "victorias_mediana_movil": victorias,
        "victorias_pcen_estandar": derrotas,
        "proporcion_victorias_mediana": victorias / n_sin_empate if n_sin_empate else None,
        "tolerancia_empate": tolerancia,
        "nivel_significacion": nivel,
        "valor_p_unilateral": valor_p,
        "interpretacion": interpretacion,
    }
    return brier_por_sitio, comparacion_por_sitio, resumen


def guardar_resultados(predicciones, resultados, *, prueba_rapida):
    """Guarda las dos tablas, el contraste y la figura que se muestran en el cuaderno."""
    import matplotlib.pyplot as plt

    brier, signos, resumen = evaluar_hipotesis(predicciones, prueba_rapida=prueba_rapida)
    resultados = Path(resultados)
    guardar_csv(brier, resultados / "metrics_summary.csv")
    guardar_csv(signos, resultados / "prueba_signos_por_sitio.csv")
    (resultados / "resumen_hipotesis.json").write_text(
        json.dumps(resumen, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    diferencia = signos["diferencia_estandar_menos_mediana"]
    colores = signos["resultado"].map({
        "Gana mediana móvil": "#17676F", "Gana PCEN estándar": "#A54F2E", "Empate": "#777777",
    })
    fig, ax = plt.subplots(figsize=(9, 3.8), layout="constrained")
    ax.bar(signos["sitio"], diferencia, color=colores)
    ax.axhline(0, color="#333333", linewidth=1)
    ax.set(title="Diferencia de deterioro por sitio", xlabel="Sitio de grabación",
           ylabel="Deterioro estándar − mediana móvil")
    fig.savefig(resultados / "deterioro_por_sitio.png", dpi=150)
    return brier, signos, resumen, fig
