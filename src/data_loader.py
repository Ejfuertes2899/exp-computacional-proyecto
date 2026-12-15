"""Lectura reproducible de las grabaciones focales y de campo de BirdCLEF."""

import ast
import hashlib
import io
import json
import re
from dataclasses import dataclass
from math import gcd
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urlsplit
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
import pandas as pd
import soundfile as sf
from dask import compute, delayed
from scipy.signal import resample_poly


FRECUENCIA = 32_000
SEGUNDOS = 5
N_MUESTRAS = FRECUENCIA * SEGUNDOS
TABLAS_REQUERIDAS = ("train.csv", "taxonomy.csv", "train_soundscapes_labels.csv")
# Archivos seleccionados para la Entrega 3, también presentes en el ZIP original de Kaggle.
MUESTRA_FOCAL = """
1161364/iNat842139.ogg
1176823/iNat1269019.ogg
1176823/iNat1641731.ogg
1176823/iNat1708543.ogg
1176823/iNat730318.ogg
1176823/iNat829107.ogg
1176823/iNat845830.ogg
1595929/iNat1242529.ogg
22956/iNat1301818.ogg
22956/iNat1723893.ogg
22956/iNat879304.ogg
22961/iNat846512.ogg
22967/iNat1698104.ogg
22967/iNat1698107.ogg
22967/iNat321313.ogg
22967/iNat56387.ogg
22973/iNat1099468.ogg
22973/iNat1267679.ogg
22973/iNat1675887.ogg
22973/iNat28425.ogg
22973/iNat318716.ogg
22973/iNat331404.ogg
22973/iNat599375.ogg
22973/iNat887102.ogg
22983/iNat1243038.ogg
22983/iNat1243068.ogg
22983/iNat551114.ogg
22983/iNat585817.ogg
22985/iNat1421747.ogg
23158/iNat325681.ogg
23724/iNat249321.ogg
24279/iNat1258487.ogg
24279/iNat1346601.ogg
24279/iNat1366909.ogg
24279/iNat144573.ogg
24279/iNat322021.ogg
24279/iNat57810.ogg
24279/iNat592632.ogg
24279/iNat859126.ogg
24279/iNat903481.ogg
24285/iNat158068.ogg
24285/iNat1613381.ogg
24285/iNat583484.ogg
24285/iNat583815.ogg
24287/iNat347569.ogg
24321/iNat251887.ogg
244024/iNat1113920.ogg
244024/iNat1129161.ogg
244024/iNat1192376.ogg
244024/iNat1214951.ogg
244024/iNat1246858.ogg
244024/iNat125250.ogg
244024/iNat1260620.ogg
244024/iNat1273045.ogg
244024/iNat1406167.ogg
244024/iNat1550821.ogg
244024/iNat1571981.ogg
244024/iNat269695.ogg
244024/iNat269784.ogg
244024/iNat271945.ogg
244024/iNat272301.ogg
244024/iNat272323.ogg
244024/iNat313447.ogg
244024/iNat333213.ogg
244024/iNat346440.ogg
244024/iNat361156.ogg
244024/iNat477051.ogg
244024/iNat483161.ogg
244024/iNat488052.ogg
244024/iNat492101.ogg
244024/iNat497426.ogg
244024/iNat497916.ogg
244024/iNat66919.ogg
244024/iNat706618.ogg
244024/iNat706626.ogg
244024/iNat715201.ogg
244024/iNat771757.ogg
244024/iNat858493.ogg
244024/iNat858494.ogg
244024/iNat906356.ogg
25092/iNat1301466.ogg
25092/iNat887394.ogg
25214/iNat1242888.ogg
326272/iNat1256990.ogg
326272/iNat338897.ogg
326272/iNat805812.ogg
326272/iNat868538.ogg
41970/iNat1015848.ogg
43435/iNat1243479.ogg
43435/iNat1477433.ogg
47144/iNat1132658.ogg
47144/iNat1199534.ogg
47144/iNat420011.ogg
47144/iNat624420.ogg
47144/iNat635684.ogg
555123/iNat336366.ogg
555145/iNat1421758.ogg
555146/iNat320503.ogg
555146/iNat772492.ogg
555146/iNat772493.ogg
65377/iNat1195478.ogg
65377/iNat1243022.ogg
65377/iNat181417.ogg
65377/iNat348429.ogg
65377/iNat581606.ogg
65377/iNat791928.ogg
65377/iNat903692.ogg
65377/iNat935962.ogg
65380/iNat1181991.ogg
65380/iNat1291365.ogg
65380/iNat163944.ogg
65380/iNat1650639.ogg
65380/iNat196918.ogg
65380/iNat309375.ogg
65380/iNat578404.ogg
67107/iNat1644752.ogg
67107/iNat1668289.ogg
67107/iNat869726.ogg
70711/iNat1301472.ogg
760266/iNat379362.ogg
baffal1/iNat802668.ogg
baffal1/iNat942077.ogg
banana/iNat1105784.ogg
barant1/iNat1108107.ogg
barant1/iNat1195629.ogg
batbel1/iNat1254240.ogg
batbel1/iNat1649454.ogg
bbwduc/iNat1284589.ogg
bbwduc/iNat60752.ogg
bkcdon/iNat984968.ogg
blheag1/iNat857291.ogg
bncfly/iNat1319185.ogg
bncfly/iNat1503614.ogg
bncfly/iNat692985.ogg
bobfly1/iNat1232322.ogg
bobfly1/iNat148947.ogg
bobfly1/iNat531571.ogg
bobfly1/iNat864102.ogg
brnowl/iNat1267796.ogg
brnowl/iNat1513075.ogg
brnowl/iNat1548042.ogg
brnowl/iNat179174.ogg
brnowl/iNat365636.ogg
brnowl/iNat49726.ogg
bucmot4/iNat796186.ogg
burowl/iNat121143.ogg
burowl/iNat263100.ogg
chacha1/iNat635792.ogg
chbmoc1/iNat79802.ogg
chobla1/iNat397902.ogg
chobla1/iNat971696.ogg
chobla1/iNat986933.ogg
compau/iNat1613509.ogg
crbthr1/iNat591101.ogg
crebec1/iNat339010.ogg
epaori4/iNat614890.ogg
epaori4/iNat991884.ogg
eulfly1/iNat1728032.ogg
fepowl/iNat338214.ogg
gilhum1/iNat1593205.ogg
gilhum1/iNat240654.ogg
gilhum1/iNat291701.ogg
grasal3/iNat904083.ogg
greant1/iNat1281189.ogg
greant1/iNat172551.ogg
grekis/iNat1336498.ogg
grekis/iNat1340443.ogg
grekis/iNat1395884.ogg
grekis/iNat1739068.ogg
gretho2/iNat1493007.ogg
gretho2/iNat493006.ogg
gretho2/iNat786892.ogg
greyel/iNat1195902.ogg
greyel/iNat1304950.ogg
grfdov1/iNat1433337.ogg
houspa/iNat358583.ogg
houspa/iNat498478.ogg
limpki/iNat1237224.ogg
limpki/iNat519930.ogg
limpki/iNat587427.ogg
oliwoo1/iNat1212259.ogg
osprey/iNat1131047.ogg
osprey/iNat1183228.ogg
osprey/iNat1672198.ogg
osprey/iNat328114.ogg
osprey/iNat374578.ogg
osprey/iNat505790.ogg
osprey/iNat624555.ogg
pabspi1/iNat289651.ogg
paltan1/iNat1474268.ogg
paltan1/iNat871750.ogg
paltan1/iNat888597.ogg
pirfly1/iNat617910.ogg
plcjay1/iNat1613673.ogg
redjun/iNat1083233.ogg
roahaw/iNat193467.ogg
roahaw/iNat570819.ogg
roahaw/iNat818594.ogg
rubthr1/iNat1309794.ogg
rubthr1/iNat1695877.ogg
rubthr1/iNat1705142.ogg
rufhor2/iNat135527.ogg
rufhor2/iNat213565.ogg
rufnig1/iNat584891.ogg
saffin/iNat1257704.ogg
saffin/iNat1282802.ogg
saffin/iNat1715640.ogg
saytan1/iNat1324062.ogg
saytan1/iNat261125.ogg
saytan1/iNat811574.ogg
saytan1/iNat852516.ogg
shcfly1/iNat346729.ogg
smbani/iNat1613532.ogg
sobcac1/iNat1290712.ogg
sobtyr1/iNat856688.ogg
sobtyr1/iNat986842.ogg
socfly1/iNat275458.ogg
socfly1/iNat53092.ogg
sofspi1/iNat1196757.ogg
sofspi1/iNat1231753.ogg
soulap1/iNat1718324.ogg
soulap1/iNat936262.ogg
souscr1/iNat1126711.ogg
spispi1/iNat709822.ogg
spispi1/iNat907320.ogg
spispi1/iNat943225.ogg
strcuc1/iNat556909.ogg
strcuc1/iNat559507.ogg
swthum1/iNat577802.ogg
thlwre1/iNat1439826.ogg
trokin/iNat772454.ogg
trsowl/iNat1114354.ogg
whbant2/iNat1647777.ogg
whtdov/iNat1324679.ogg
yebela1/iNat1400815.ogg
yecpar/iNat1184402.ogg
yecpar/iNat211019.ogg
yecpar/iNat774648.ogg
yehcar1/iNat1341244.ogg
yeofly1/iNat227756.ogg
""".split()


def localizar_datos(ruta, enlace, cache):
    """Usa la copia local, el ZIP enlazado o el selector de archivos de Colab."""
    if ruta and Path(ruta).expanduser().exists():
        return Path(ruta).expanduser().resolve()
    enlace = enlace.strip()
    if enlace:
        url = urlsplit(enlace)
        if url.scheme != "https":
            raise ValueError("URL_DATOS debe ser un enlace HTTPS al archivo ZIP.")
        cache = Path(cache)
        cache.mkdir(parents=True, exist_ok=True)
        clave = hashlib.sha256(enlace.encode()).hexdigest()[:16]
        destino = cache / f"birdclef_{clave}.zip"
        if destino.is_file():
            return destino
        try:
            with TemporaryDirectory(dir=cache) as tmp:
                parcial = Path(tmp) / "datos.zip"
                if url.hostname in {"drive.google.com", "docs.google.com"}:
                    import gdown

                    identificador = parse_qs(url.query).get("id", [""])[0]
                    if not identificador:
                        match = re.search(r"/d/([\w-]+)(?:/|$)", url.path)
                        identificador = match.group(1) if match else ""
                    if not re.fullmatch(r"[\w-]+", identificador):
                        raise ValueError("Copia el enlace del archivo ZIP en Google Drive.")
                    descarga = gdown.download(id=identificador, output=str(parcial),
                                              quiet=False, use_cookies=False)
                    if descarga is None:
                        raise OSError("La descarga de Drive no terminó.")
                else:
                    urlretrieve(enlace, parcial)
                with FuenteBirdCLEF(parcial):
                    pass  # Comprueba que el archivo contiene las tres tablas antes de guardarlo.
                parcial.replace(destino)
            return destino
        except Exception as error:
            raise RuntimeError(
                "No se pudo descargar el ZIP de URL_DATOS. Comprueba que el enlace siga "
                "disponible sin iniciar sesión o indica una copia local en RUTA_DATOS."
            ) from error
    try:
        from google.colab import files
    except ImportError:
        raise FileNotFoundError("Indica en RUTA_DATOS una carpeta o un ZIP válido de BirdCLEF.") from None
    print("Selecciona BirdCLEF_2026_datos_Entrega_3.zip.")
    cargados = files.upload()
    nombres = [nombre for nombre in cargados if nombre.lower().endswith(".zip")]
    if len(nombres) != 1:
        raise ValueError("Selecciona un solo archivo ZIP.")
    return Path(nombres[0]).resolve()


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

    def __enter__(self):
        return self

    def __exit__(self, tipo, error, traza):
        if self.zip is not None:
            self.zip.close()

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


def taxonomia_de(fuente):
    tabla = fuente.tabla("taxonomy.csv")
    return dict(zip(tabla["primary_label"], tabla["class_name"]))


@delayed(pure=False)
def recortar_grabacion(fuente, ruta, inicios):
    """Una tarea Dask abre una grabación y lee todos sus intervalos pedidos."""
    with fuente.audio(ruta) as audio:
        return np.stack([leer_cinco_segundos(audio, inicio) for inicio in inicios])


@dataclass
class Focales:
    particion: pd.DataFrame
    clips_train: np.ndarray
    y_train: np.ndarray
    clips_val: np.ndarray
    y_val: np.ndarray
    huella: str


def preparar_focales(ruta, *, por_clase, semilla):
    """Reproduce la selección y el orden de entrenamiento y validación de la Entrega 3."""
    if por_clase not in (10, 120):
        raise ValueError("La prueba rápida usa 10 grabaciones por clase y la completa, 120.")
    generador = np.random.default_rng(semilla)
    train, val = [], []
    with FuenteBirdCLEF(ruta) as fuente:
        taxonomia = taxonomia_de(fuente)
        tabla = fuente.tabla("train.csv")
        tabla = tabla.loc[tabla["filename"].isin(MUESTRA_FOCAL)].sort_values("filename", kind="stable")
        if len(tabla) != 240 or not tabla["filename"].is_unique:
            raise ValueError("train.csv debe contener una fila para cada grabación de la muestra.")
        opciones = {0: [], 1: []}
        for fila in tabla.itertuples(index=False):
            codigos = {fila.primary_label} | especies_anotadas(fila.secondary_labels)
            if not codigos <= taxonomia.keys():
                raise ValueError(f"Falta una especie en taxonomy.csv para {fila.filename}.")
            etiqueta = int(any(taxonomia[codigo] == "Aves" for codigo in codigos))
            opciones[etiqueta].append(fila.filename)
        n_val = round(por_clase * 0.20)
        for etiqueta, nombres in opciones.items():
            if len(nombres) != 120:
                raise ValueError(f"La muestra requiere 120 grabaciones de la clase {etiqueta}.")
            indices = generador.permutation(len(nombres))[:por_clase]
            seleccion = [(nombres[i], etiqueta) for i in indices]
            val.extend(seleccion[:n_val])
            train.extend(seleccion[n_val:])
        generador.shuffle(train)
        generador.shuffle(val)
        particion = pd.DataFrame(train + val, columns=["filename", "etiqueta"])
        particion["grupo"] = ["entrenamiento"] * len(train) + ["validacion"] * len(val)
        clips = np.empty((len(particion), N_MUESTRAS), dtype=np.float32)
        for i in range(0, len(particion), 16):
            nombres = particion["filename"].iloc[i:i + 16]
            tareas = [recortar_grabacion(fuente, ruta_audio("train_audio", nombre), (None,))
                      for nombre in nombres]
            recortes = compute(*tareas, scheduler="threads", num_workers=4)
            clips[i:i + len(nombres)] = np.concatenate(recortes)
    etiquetas = particion["etiqueta"].to_numpy(dtype=np.int64)
    corte = len(train)
    y_train, y_val = etiquetas[:corte], etiquetas[corte:]
    huella = hashlib.sha256(json.dumps([
        particion["filename"][:corte].tolist(), particion["filename"][corte:].tolist(),
        y_train.tolist(), y_val.tolist(), FRECUENCIA, SEGUNDOS,
    ], ensure_ascii=True).encode("utf-8"))
    huella.update(memoryview(clips).cast("B"))
    return Focales(particion, clips[:corte], y_train, clips[corte:], y_val, huella.hexdigest())


def bloques_campo(ruta):
    """Entrega bloques en orden fijo, leyendo cuatro grabaciones en paralelo con Dask."""
    with FuenteBirdCLEF(ruta) as fuente:
        meta = preparar_anotaciones_campo(fuente, taxonomia_de(fuente))
        grupos = list(meta.groupby("filename", sort=False))
        for i in range(0, len(grupos), 4):
            bloque = grupos[i:i + 4]
            tareas = [
                recortar_grabacion(fuente, ruta_audio("train_soundscapes", nombre),
                                   tuple(grupo["start"].map(mm_ss_a_segundos)))
                for nombre, grupo in bloque
            ]
            ondas = compute(*tareas, scheduler="threads", num_workers=4)
            yield pd.concat([grupo for _, grupo in bloque], ignore_index=True), np.concatenate(ondas)
