"""Diagnósticos probabilísticos y prueba de signos del prototipo final."""

import numpy as np
from scipy.stats import binomtest, rankdata


def brier(probabilidades, etiquetas):
    return float(np.mean((np.asarray(probabilidades, dtype=np.float64) - etiquetas) ** 2))


def diagnostico_probabilidades(probabilidades, etiquetas, prob_referencia):
    """Resume discriminación y Brier frente a una predicción fija de entrenamiento."""
    p = np.asarray(probabilidades, dtype=np.float64).reshape(-1)
    y = np.asarray(etiquetas).reshape(-1)
    if len(p) != len(y) or not len(p):
        raise ValueError("Se requiere una probabilidad por cada etiqueta.")
    if not (np.isfinite(p) & (p >= 0) & (p <= 1)).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Se requieren probabilidades válidas y etiquetas binarias.")
    n_positivos = int(np.count_nonzero(y == 1))
    n_negativos = len(y) - n_positivos
    auc = None
    if n_positivos and n_negativos:
        rangos_positivos = rankdata(p, method="average")[y == 1].sum()
        auc = float((rangos_positivos - n_positivos * (n_positivos + 1) / 2)
                    / (n_positivos * n_negativos))
    brier_modelo = brier(p, y)
    brier_referencia = float(np.mean((prob_referencia - y) ** 2))
    amplitud = float(np.ptp(p))
    return {
        "n_fragmentos": len(y), "n_positivos": n_positivos,
        "prob_min": float(p.min()), "prob_max": float(p.max()),
        "prob_std": float(p.std()), "prob_rango": amplitud,
        "roc_auc": auc, "brier": brier_modelo,
        "prob_referencia": prob_referencia, "brier_referencia": brier_referencia,
        "mejora_brier": brier_referencia - brier_modelo,
        "casi_constante": amplitud <= 1e-6,
    }


def interpretar_diagnostico(datos):
    if datos["casi_constante"]:
        return "El modelo produjo probabilidades casi constantes en este conjunto."
    auc = datos["roc_auc"]
    if auc is not None and auc > 0.5 and datos["mejora_brier"] > 0:
        return ("Las probabilidades variaron, el ROC-AUC superó 0,50 y el Brier "
                "fue menor que el de la referencia constante en este conjunto.")
    return ("Las probabilidades variaron. El ROC-AUC y el Brier frente a la referencia "
            "se deben considerar juntos al interpretar la capacidad de clasificación.")


def evaluar_hipotesis(predicciones, *, prueba_rapida, nivel=0.05, tolerancia=1e-12):
    """Calcula Brier por sitio y contrasta si la mediana gana en más sitios."""
    import pandas as pd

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


def diagnosticar_campo(predicciones, metodos, prob_referencia):
    """Resume las predicciones de campo por método y condición."""
    diagnosticos_campo = []
    for metodo in metodos:
        filas = predicciones.loc[predicciones["metodo"] == metodo]
        for condicion, columna in [("original", "prob_original"), ("ruido rosa", "prob_ruido")]:
            indicadores = diagnostico_probabilidades(filas[columna], filas["etiqueta"], prob_referencia)
            diagnosticos_campo.append({"metodo": metodo, "condicion": condicion, **indicadores})

    return diagnosticos_campo
