"""Carga y preparación de los datos BirdCLEF del prototipo final."""

import ast
import hashlib
import io
import json
import re
from dataclasses import dataclass
from math import gcd
from pathlib import Path, PurePosixPath
from urllib.parse import parse_qs, urlsplit
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly

FRECUENCIA = 32_000
SEGUNDOS = 5
N_MUESTRAS = FRECUENCIA * SEGUNDOS
TABLAS_REQUERIDAS = ("train.csv", "taxonomy.csv", "train_soundscapes_labels.csv")


def obtener_ruta_datos(ruta, url):
    """Usa una fuente local, una URL autorizada o la carga manual de Colab."""
    ruta = Path(ruta).expanduser()
    if ruta.exists():
        return ruta
    url = url.strip()
    if url:
        enlace = urlsplit(url)
        if enlace.scheme != "https":
            raise ValueError("URL_DATOS debe ser un enlace HTTPS al ZIP.")
        identificador = hashlib.sha256(url.encode("utf-8")).hexdigest()[:12]
        destino = Path(f"BirdCLEF_2026_{identificador}.zip")
        if destino.is_file():
            return destino
        temporal = destino.with_suffix(".part.zip")
        try:
            if enlace.hostname in {"drive.google.com", "docs.google.com"}:
                import gdown

                codigo = parse_qs(enlace.query).get("id", [""])[0]
                if not codigo:
                    coincidencia = re.search(r"/d/([\w-]+)(?:/|$)", enlace.path)
                    codigo = coincidencia.group(1) if coincidencia else ""
                if not re.fullmatch(r"[A-Za-z0-9_-]+", codigo):
                    raise ValueError("Copia el enlace de un archivo ZIP de Google Drive.")
                if gdown.download(id=codigo, output=str(temporal), quiet=False) is None:
                    raise RuntimeError("No se pudo descargar el ZIP de Google Drive.")
            else:
                urlretrieve(url, temporal)
            with ZipFile(temporal) as descarga:
                por_nombre = set(descarga.namelist())
                prefijos = [n.removesuffix("taxonomy.csv") for n in por_nombre
                            if PurePosixPath(n).name == "taxonomy.csv"]
                if not any(all(prefijo + tabla in por_nombre for tabla in TABLAS_REQUERIDAS)
                           for prefijo in prefijos):
                    raise ValueError("El ZIP descargado no contiene las tablas requeridas de BirdCLEF.")
            temporal.replace(destino)
        except Exception as error:
            print(f"Descarga automática de BirdCLEF: {error}")
        else:
            return destino
        finally:
            temporal.unlink(missing_ok=True)

    try:
        from google.colab import files
    except ImportError:
        raise FileNotFoundError(
            f"No existe {ruta}. Configura RUTA_DATOS con la carpeta o el ZIP."
        ) from None
    print("Sube el ZIP de datos de la Entrega 4 cuando aparezca el botón.")
    archivos = files.upload()
    nombres_zip = [nombre for nombre in archivos if nombre.lower().endswith(".zip")]
    if len(nombres_zip) != 1:
        raise ValueError("Selecciona un solo archivo ZIP con los datos BirdCLEF.")
    return Path(nombres_zip[0])


class FuenteBirdCLEF:
    """Lee la descarga extraída o directamente desde su ZIP."""

    def __init__(self, ruta):
        self.ruta = Path(ruta)
        self.zip = None
        if self.ruta.is_dir():
            if all((self.ruta / nombre).is_file() for nombre in TABLAS_REQUERIDAS):
                return
            raices = {
                archivo.parent for archivo in self.ruta.rglob("taxonomy.csv")
                if all((archivo.parent / nombre).is_file() for nombre in TABLAS_REQUERIDAS)
            }
            if len(raices) != 1:
                raise ValueError("La carpeta debe contener las tres tablas originales de BirdCLEF.")
            self.ruta = raices.pop()
            return

        self.zip = ZipFile(self.ruta)
        self.contenido = set(self.zip.namelist())
        prefijos = {
            nombre.removesuffix("taxonomy.csv") for nombre in self.contenido
            if PurePosixPath(nombre).name == "taxonomy.csv"
        }
        prefijos = {
            prefijo for prefijo in prefijos
            if all(prefijo + nombre in self.contenido for nombre in TABLAS_REQUERIDAS)
        }
        if len(prefijos) != 1:
            self.zip.close()
            raise ValueError("El ZIP debe contener train.csv, taxonomy.csv y train_soundscapes_labels.csv.")
        self.prefijo = prefijos.pop()

    def existe(self, nombre):
        if self.zip is None:
            return self.ruta.joinpath(*PurePosixPath(nombre).parts).is_file()
        return self.prefijo + nombre in self.contenido

    def abrir(self, nombre):
        if self.zip is None:
            return self.ruta.joinpath(*PurePosixPath(nombre).parts).open("rb")
        return self.zip.open(self.prefijo + nombre)

    def tabla(self, nombre):
        with self.abrir(nombre) as stream:
            return pd.read_csv(stream, dtype=str, keep_default_na=False, encoding="utf-8-sig")

    def audio(self, nombre):
        if self.zip is None:
            return sf.SoundFile(str(self.ruta.joinpath(*PurePosixPath(nombre).parts)))
        with self.abrir(nombre) as stream:
            return sf.SoundFile(io.BytesIO(stream.read()))


def ruta_audio(carpeta, nombre):
    nombre = str(nombre)
    ruta = PurePosixPath(nombre)
    if not ruta.parts or ruta.is_absolute() or ".." in ruta.parts or "\\" in nombre or ":" in nombre:
        raise ValueError(f"Nombre de audio no válido {nombre!r}")
    return (PurePosixPath(carpeta) / ruta).as_posix()


def especies_anotadas(texto):
    """Admite listas de train.csv y códigos separados del CSV de campo."""
    texto = str(texto).strip()
    if not texto or texto in {"[]", "nan"}:
        return set()
    if texto.startswith("["):
        valores = ast.literal_eval(texto)
        if not isinstance(valores, (list, tuple, set)):
            raise ValueError(f"Lista de especies no válida {texto!r}")
        return {str(valor).strip() for valor in valores if str(valor).strip()}
    return {valor.strip() for valor in re.split(r"[;,]", texto) if valor.strip()}


def mm_ss_a_segundos(valor):
    partes = str(valor).strip().split(":")
    if not 1 <= len(partes) <= 3:
        raise ValueError(f"Marca de tiempo no válida {valor!r}")
    return sum(float(parte) * 60 ** i for i, parte in enumerate(reversed(partes)))


def leer_cinco_segundos(audio, inicio=None):
    """Lee un tramo exacto, mezcla canales y lleva el audio a 32 kHz."""
    cantidad = round(SEGUNDOS * audio.samplerate)
    inicio_muestra = (
        (audio.frames - cantidad) // 2 if inicio is None
        else round(inicio * audio.samplerate)
    )
    if inicio_muestra < 0 or inicio_muestra + cantidad > audio.frames:
        raise ValueError("La grabación no contiene los cinco segundos pedidos.")
    audio.seek(inicio_muestra)
    clip = audio.read(cantidad, dtype="float32", always_2d=True).mean(axis=1)
    if audio.samplerate != FRECUENCIA:
        divisor = gcd(audio.samplerate, FRECUENCIA)
        clip = resample_poly(clip, FRECUENCIA // divisor, audio.samplerate // divisor)
    if clip.shape != (N_MUESTRAS,) or not np.isfinite(clip).all():
        raise ValueError("El audio recortado tiene longitud incorrecta o valores no finitos.")
    return clip.astype(np.float32, copy=False)


def elegir_datos_focales(fuente, taxonomia, por_clase, semilla):
    tabla = fuente.tabla("train.csv")
    tabla = tabla.sort_values("filename", kind="stable")
    infracciones = tabla.groupby("filename")["primary_label"].nunique()
    if (infracciones > 1).any():
        raise ValueError("train.csv asigna especies principales distintas a una misma grabación.")
    tabla = tabla.drop_duplicates("filename")
    candidatos = {0: [], 1: []}
    for fila in tabla.itertuples(index=False):
        codigos = {fila.primary_label} | especies_anotadas(fila.secondary_labels)
        if not codigos <= taxonomia.keys():
            continue
        etiqueta = int(any(taxonomia[codigo] == "Aves" for codigo in codigos))
        ruta = ruta_audio("train_audio", fila.filename)
        if fuente.existe(ruta):
            candidatos[etiqueta].append((fila.filename, ruta))

    aleatorio = np.random.default_rng(semilla)
    seleccion = {}
    descartados = 0
    for etiqueta, opciones in candidatos.items():
        datos = []
        for indice in aleatorio.permutation(len(opciones)):
            nombre, ruta = opciones[indice]
            try:
                with fuente.audio(ruta) as audio:
                    datos.append((nombre, leer_cinco_segundos(audio)))
            except (sf.LibsndfileError, ValueError):
                descartados += 1
                continue
            if len(datos) == por_clase:
                break
        seleccion[etiqueta] = datos
    n = min(map(len, seleccion.values()))
    if n < 5:
        raise ValueError("Se necesitan al menos cinco audios válidos para cada etiqueta.")
    if n < por_clase:
        print(f"Disponibilidad de la fuente: se usarán {n} audios por clase.")
    n_val = max(1, round(n * 0.20))
    datos_train, datos_val = [], []
    for etiqueta, datos in seleccion.items():
        registros = [(nombre, etiqueta, clip) for nombre, clip in datos[:n]]
        datos_val.extend(registros[:n_val])
        datos_train.extend(registros[n_val:])
    aleatorio.shuffle(datos_train)
    aleatorio.shuffle(datos_val)
    print(f"Archivos focales ilegibles o demasiado cortos que se omitieron: {descartados}.")
    return datos_train, datos_val


def preparar_anotaciones_campo(fuente, taxonomia):
    tabla = fuente.tabla("train_soundscapes_labels.csv")
    registros = []
    for (nombre, inicio, fin), grupo in tabla.groupby(["filename", "start", "end"], sort=True):
        codigos = set().union(*(especies_anotadas(x) for x in grupo["primary_label"]))
        if not codigos <= taxonomia.keys():
            faltan = ", ".join(sorted(codigos - taxonomia.keys()))
            raise ValueError(f"Etiquetas de campo sin taxonomía: {faltan}")
        if not codigos:
            raise ValueError(f"El tramo {nombre} {inicio}–{fin} no tiene especies anotadas.")
        t_inicio, t_fin = mm_ss_a_segundos(inicio), mm_ss_a_segundos(fin)
        if not np.isclose(t_fin - t_inicio, SEGUNDOS) or t_inicio < 0:
            raise ValueError(f"Intervalo de campo incorrecto en {nombre} {inicio}–{fin}.")
        coincidencia = re.search(r"_(S\d+)_", nombre, flags=re.IGNORECASE)
        if not coincidencia:
            raise ValueError(f"No se encontró el código de sitio de {nombre}.")
        if not fuente.existe(ruta_audio("train_soundscapes", nombre)):
            raise FileNotFoundError(f"Falta la grabación anotada {nombre}.")
        registros.append({
            "filename": nombre, "start": inicio, "end": fin,
            "sitio": coincidencia.group(1).upper(),
            "etiqueta": int(any(taxonomia[codigo] == "Aves" for codigo in codigos)),
        })
    resultado = pd.DataFrame(registros, columns=["filename", "start", "end", "sitio", "etiqueta"])
    if len(resultado) != 739 or resultado["filename"].nunique() != 66:
        raise ValueError(
            f"Se esperaban 739 intervalos únicos de 66 grabaciones y se encontraron "
            f"{len(resultado)} intervalos de {resultado['filename'].nunique()} grabaciones."
        )
    return resultado


def desglosar_focales(registros):
    nombres = [nombre for nombre, _, _ in registros]
    etiquetas = np.asarray([etiqueta for _, etiqueta, _ in registros], dtype=np.int64)
    fragmentos = np.stack([clip for _, _, clip in registros])
    return nombres, fragmentos, etiquetas


@dataclass
class DatosBirdCLEF:
    """Fragmentos focales y metadatos del conjunto de campo reservado."""

    fuente: FuenteBirdCLEF
    campo: pd.DataFrame
    clips_train: np.ndarray
    y_train: np.ndarray
    clips_val: np.ndarray
    y_val: np.ndarray
    huella: str


def preparar_datos(ruta_datos, url_datos, audios_por_clase, semilla):
    """Prepara la partición focal y registra la huella utilizada por Optuna."""
    if type(audios_por_clase) is not int or audios_por_clase < 5:
        raise ValueError("AUDIOS_POR_CLASE debe ser un entero de al menos cinco.")

    fuente_audio = FuenteBirdCLEF(obtener_ruta_datos(ruta_datos, url_datos))
    tabla_taxonomia = fuente_audio.tabla("taxonomy.csv")
    taxonomia = dict(zip(tabla_taxonomia["primary_label"], tabla_taxonomia["class_name"]))
    field_meta = preparar_anotaciones_campo(fuente_audio, taxonomia)
    registros_train, registros_val = elegir_datos_focales(
        fuente_audio, taxonomia, audios_por_clase, semilla
    )
    nombres_train, clips_train, y_train = desglosar_focales(registros_train)
    nombres_val, clips_val, y_val = desglosar_focales(registros_val)
    del registros_train, registros_val

    if set(nombres_train) & set(nombres_val):
        raise RuntimeError("Hay grabaciones compartidas entre entrenamiento y validación.")

    huella = hashlib.sha256()
    huella.update(json.dumps(
        [nombres_train, nombres_val, y_train.tolist(), y_val.tolist(), FRECUENCIA, SEGUNDOS],
        ensure_ascii=True
    ).encode("utf-8"))
    for arreglo in (clips_train, clips_val):
        huella.update(memoryview(arreglo).cast("B"))
    huella_datos = huella.hexdigest()

    print(f"Entrenamiento: {len(y_train)} fragmentos con etiquetas 0/1 {np.bincount(y_train).tolist()}.")
    print(f"Validación: {len(y_val)} fragmentos con etiquetas 0/1 {np.bincount(y_val).tolist()}.")
    print(
        f"Evaluación de campo reservada: {len(field_meta)} tramos en "
        f"{field_meta['filename'].nunique()} grabaciones y {field_meta['sitio'].nunique()} sitios."
    )
    print("Identificador de los datos de ajuste:", huella_datos[:12])

    return DatosBirdCLEF(
        fuente=fuente_audio, campo=field_meta,
        clips_train=clips_train, y_train=y_train,
        clips_val=clips_val, y_val=y_val, huella=huella_datos,
    )


def cargar_campo(fuente_audio, field_meta):
    """Carga el conjunto de campo cuando empiece la evaluación final."""
    clips_field = np.empty((len(field_meta), N_MUESTRAS), dtype=np.float32)
    for nombre, grupo in field_meta.groupby("filename", sort=False):
        ruta = ruta_audio("train_soundscapes", nombre)
        with fuente_audio.audio(ruta) as audio:
            for indice, fila in grupo.iterrows():
                clips_field[indice] = leer_cinco_segundos(audio, mm_ss_a_segundos(fila["start"]))
    return clips_field, field_meta.copy()
