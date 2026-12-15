"""Experimentación con BirdCLEF y utilidades para exportar sus resultados."""

import pandas as pd


def guardar_csv(tabla, ruta):
    tabla.to_csv(ruta, sep=";", decimal=",", encoding="utf-8-sig", index=False, lineterminator="\r\n")


def leer_csv(ruta):
    """Lee los resultados actuales y los CSV de ejecuciones anteriores."""
    with open(ruta, encoding="utf-8-sig", newline="") as archivo:
        formato_regional = ";" in archivo.readline()
        archivo.seek(0)
        return pd.read_csv(
            archivo, sep=";" if formato_regional else ",",
            decimal="," if formato_regional else ".", float_precision="round_trip",
        )
