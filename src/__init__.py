"""Experimentación con BirdCLEF y utilidades para exportar sus resultados."""


def guardar_csv(tabla, ruta):
    """Guarda los resultados del prototipo en UTF-8 con BOM."""
    tabla.to_csv(ruta, index=False, encoding="utf-8-sig")


def leer_csv(ruta):
    """Lee los resultados actuales y los CSV de ejecuciones anteriores."""
    import pandas as pd

    with open(ruta, encoding="utf-8-sig", newline="") as archivo:
        formato_regional = ";" in archivo.readline()
        archivo.seek(0)
        return pd.read_csv(
            archivo, sep=";" if formato_regional else ",",
            decimal="," if formato_regional else ".", float_precision="round_trip",
        )
