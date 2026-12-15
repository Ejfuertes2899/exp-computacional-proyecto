"""Ajuste de hiperparámetros, entrenamiento y evaluación con los audios de campo."""

import gc
import hashlib
import json
from importlib.metadata import version

import numpy as np
import optuna
import pandas as pd
import tensorflow as tf
from numba import njit
from optuna.trial import TrialState
from scipy.signal import lfilter

from . import guardar_csv
from .data_loader import FRECUENCIA, N_MUESTRAS, bloques_campo


METODOS = ("Log-Mel", "PCEN estándar", "PCEN con mediana móvil")
ARCHIVOS_MODELO = dict(zip(METODOS, ("log_mel.keras", "pcen_estandar.keras", "pcen_mediana.keras")))
LOTE = 32
BUSQUEDA = {
    "tasa_aprendizaje": [0.0001, 0.0003, 0.001],
    "dropout": [0.1, 0.3, 0.5],
    "tiempo": [0.10, 0.25, 0.50, 0.75, 1.00],
    "ventana": [11, 25, 51, 75, 101],
}
PILOTO = {"tasa_aprendizaje": 0.0003, "dropout": 0.3, "tiempo": 0.50, "ventana": 51}


# Espectrogramas, PCEN y ruido rosa.
_FS_AUDIO = FRECUENCIA
_MUESTRAS_AUDIO = N_MUESTRAS
_VENTANA_AUDIO = 800  # 25 ms a 32 kHz
_SALTO_AUDIO = 320    # 10 ms a 32 kHz
_FFT_AUDIO = 1024
_BANDAS_MEL = 64
_TRAMAS_MEL = 1 + (_MUESTRAS_AUDIO - _VENTANA_AUDIO) // _SALTO_AUDIO

# Misma ventana Hann y mismas bandas Mel que en la Entrega 2.
_hann_audio = np.hanning(_VENTANA_AUDIO).astype(np.float32)
_frecuencias_fft = np.fft.rfftfreq(_FFT_AUDIO, d=1 / _FS_AUDIO)
_escala_mel_fft = 2595 * np.log10(1 + _frecuencias_fft / 700)
_bordes_mel = np.linspace(
    2595 * np.log10(1 + 50 / 700), 2595 * np.log10(1 + 14_000 / 700), _BANDAS_MEL + 2
)
_ascenso_mel = (_escala_mel_fft[None, :] - _bordes_mel[:-2, None]) / (
    _bordes_mel[1:-1] - _bordes_mel[:-2]
)[:, None]
_descenso_mel = (_bordes_mel[2:, None] - _escala_mel_fft[None, :]) / (
    _bordes_mel[2:] - _bordes_mel[1:-1]
)[:, None]
_filtros_mel = np.maximum(0, np.minimum(_ascenso_mel, _descenso_mel)).astype(np.float32)


def mel_batch(clips, cupy=None):
    """Devuelve espectrogramas de magnitud con forma (fragmentos, 64, 498)."""
    clips = np.asarray(clips)
    if clips.ndim != 2 or clips.shape[1] != _MUESTRAS_AUDIO:
        raise ValueError("Se requieren fragmentos mono de cinco segundos a 32 kHz.")
    mels = np.empty((len(clips), _BANDAS_MEL, _TRAMAS_MEL), dtype=np.float32)
    if cupy is not None:
        filtros = cupy.asarray(_filtros_mel)
        ventana = cupy.asarray(_hann_audio)
        for inicio in range(0, len(clips), 8):
            bloque = cupy.asarray(clips[inicio:inicio + 8])
            tramas = cupy.lib.stride_tricks.sliding_window_view(
                bloque, _VENTANA_AUDIO, axis=-1
            )[:, ::_SALTO_AUDIO]
            espectro = cupy.abs(cupy.fft.rfft(tramas * ventana, n=_FFT_AUDIO, axis=-1))
            mel = filtros @ espectro.swapaxes(-1, -2).astype(cupy.float32, copy=False)
            mels[inicio:inicio + len(bloque)] = cupy.asnumpy(mel)
        return mels

    for indice, onda in enumerate(clips):
        tramas = np.lib.stride_tricks.sliding_window_view(onda, _VENTANA_AUDIO)[::_SALTO_AUDIO]
        magnitud = np.abs(np.fft.rfft(tramas * _hann_audio, n=_FFT_AUDIO, axis=-1))
        mels[indice] = _filtros_mel @ magnitud.T.astype(np.float32)
    return mels


LIMITE_NORMALIZACION_PCEN = 100.0


def _comprimir_pcen(entrada, fondo):
    # Limita los picos al dividir por fondos casi nulos, con el mismo límite
    # para PCEN estándar y PCEN con mediana móvil.
    cociente = entrada / (1e-6 + fondo) ** 0.98
    cociente = np.minimum(cociente, LIMITE_NORMALIZACION_PCEN)
    return np.sqrt(cociente + 2) - np.sqrt(2)


@njit
def mediana_causal(entrada, ventana):
    """Mediana de la trama actual y las anteriores, con repetición del borde inicial."""
    fondo = np.empty_like(entrada)
    ordenados = np.empty(ventana, dtype=np.float32)
    for fragmento in range(entrada.shape[0]):
        for banda in range(entrada.shape[1]):
            serie = entrada[fragmento, banda]
            ordenados[:] = serie[0]
            fondo[fragmento, banda, 0] = serie[0]
            for t in range(1, len(serie)):
                anterior = serie[max(0, t - ventana)]
                nuevo = serie[t]
                pos = np.searchsorted(ordenados, anterior)
                # Solo se mueven los valores situados entre la muestra saliente y la nueva.
                while pos < ventana - 1 and ordenados[pos + 1] < nuevo:
                    ordenados[pos] = ordenados[pos + 1]
                    pos += 1
                while pos > 0 and ordenados[pos - 1] > nuevo:
                    ordenados[pos] = ordenados[pos - 1]
                    pos -= 1
                ordenados[pos] = nuevo
                fondo[fragmento, banda, t] = ordenados[ventana // 2]
    return fondo


def representaciones(mels, metodo, tiempo=0.50, ventana=51):
    """Aplica un método y añade la dimensión de canal para la red convolucional."""
    mels = np.asarray(mels, dtype=np.float32)
    if mels.ndim != 3 or mels.shape[1:] != (_BANDAS_MEL, _TRAMAS_MEL):
        raise ValueError("Cada espectrograma debe tener 64 bandas y 498 tramas.")
    if metodo == "Log-Mel":
        return (20 * np.log10(np.maximum(mels, 1e-8)))[..., None]

    # Ambas variantes de PCEN reciben el mismo espectrograma en la misma escala.
    entrada = mels * np.float32(2 ** 31)
    if metodo == "PCEN estándar":
        if not np.isfinite(tiempo) or tiempo <= 0:
            raise ValueError("La constante de tiempo debe ser positiva.")
        t = tiempo * _FS_AUDIO / _SALTO_AUDIO
        b = (np.sqrt(1 + 4 * t * t) - 1) / (2 * t * t)
        fondo, _ = lfilter([b], [1, b - 1], entrada, axis=-1, zi=(1 - b) * entrada[..., :1])
        salida = _comprimir_pcen(entrada, fondo).astype(np.float32)
    elif metodo == "PCEN con mediana móvil":
        if ventana < 1 or ventana % 2 == 0:
            raise ValueError("La ventana de la mediana debe ser un número impar positivo.")
        fondo = mediana_causal(entrada, ventana)
        salida = _comprimir_pcen(entrada, fondo).astype(np.float32)
    else:
        raise ValueError(f"Método de audio desconocido: {metodo}")
    return salida[..., None]


def crear_ruido_rosa(clips, semilla, snr_db):
    """Devuelve las copias ruidosas y la relación señal-ruido medida en cada una."""
    clips = np.asarray(clips, dtype=np.float32)
    if clips.ndim != 2 or clips.shape[1] != _MUESTRAS_AUDIO:
        raise ValueError("El ruido se aplica a fragmentos mono de cinco segundos a 32 kHz.")
    if not np.isfinite(snr_db):
        raise ValueError("La relación señal-ruido debe ser finita.")
    generador = np.random.default_rng(semilla)
    frecuencias = np.fft.rfftfreq(_MUESTRAS_AUDIO, d=1 / _FS_AUDIO)
    pesos = np.zeros_like(frecuencias)
    pesos[1:] = 1 / np.sqrt(frecuencias[1:])
    relacion_potencias = 10 ** (snr_db / 10)
    mezclas = np.empty_like(clips)
    snr_medido = np.empty(len(clips), dtype=np.float64)
    for indice, onda in enumerate(clips):
        onda = onda.astype(np.float64)
        potencia_senal = np.mean(onda ** 2)
        if not np.isfinite(potencia_senal) or potencia_senal <= 0:
            raise ValueError(f"El fragmento {indice + 1} es silencioso o tiene valores inválidos.")
        blanco = generador.standard_normal(onda.size)
        rosa = np.fft.irfft(np.fft.rfft(blanco) * pesos, n=onda.size)
        ruido = rosa * np.sqrt(potencia_senal / (np.mean(rosa ** 2) * relacion_potencias))
        # Guardamos la mezcla en punto flotante para conservar el ruido y el SNR sin recortar picos.
        mezclas[indice] = onda + ruido
        potencia_ruido_real = np.mean((mezclas[indice].astype(np.float64) - onda) ** 2)
        snr_medido[indice] = 10 * np.log10(potencia_senal / potencia_ruido_real)
    return mezclas, snr_medido


def configurar_equipo(usar_cupy=True):
    """Informa qué dispositivo usa la red y prueba el cálculo de un espectrograma."""
    nombres = []
    for dispositivo in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(dispositivo, True)
        except RuntimeError:
            pass  # Al repetir la celda, TensorFlow puede tener ya la GPU inicializada.
        detalle = tf.config.experimental.get_device_details(dispositivo)
        nombres.append(detalle.get("device_name", dispositivo.name))
    print("Entrenamiento de las redes:", ", ".join(nombres) if nombres else "CPU")

    cupy = None
    if usar_cupy:
        try:
            import cupy as cp

            if cp.cuda.runtime.getDeviceCount():
                mel_batch(np.zeros((1, 160_000), dtype=np.float32), cupy=cp)
                cupy = cp
        except ImportError:
            pass
        except Exception as error:
            print(f"CuPy no pudo calcular el espectrograma de prueba ({type(error).__name__}).")
    print("Espectrogramas:", "CuPy en GPU" if cupy is not None else "NumPy en CPU")
    equipo = {"red": nombres or ["CPU"], "mel": "NumPy" if cupy is None else "CuPy"}
    if cupy is not None:
        equipo["cupy"] = cupy.__version__
    return cupy, equipo


def crear_red(forma, tasa, dropout):
    modelo = tf.keras.Sequential([
        tf.keras.Input(shape=forma),
        tf.keras.layers.Conv2D(16, 3, strides=2, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling2D(2),
        tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling2D(2),
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dropout(dropout),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    modelo.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=tasa),
                   loss="binary_crossentropy", jit_compile=False)
    return modelo


class Entrenamiento:
    """Comparte Mel, las escalas y los lotes entre ensayos con el mismo procesamiento."""

    def __init__(self, focales, epocas, semilla, cupy):
        self.mel_train = mel_batch(focales.clips_train, cupy)
        self.mel_val = mel_batch(focales.clips_val, cupy)
        self.y_val = focales.y_val
        self.orden = np.random.default_rng(semilla).permutation(len(focales.y_train))
        self.y_train = focales.y_train[self.orden]
        self.epocas = epocas
        self.semilla = semilla
        self.cache = {}

    def datos(self, metodo, params):
        tiempo = params["tiempo"] if metodo == METODOS[1] else PILOTO["tiempo"]
        ventana = params["ventana"] if metodo == METODOS[2] else PILOTO["ventana"]
        clave = (metodo, tiempo, ventana)
        if clave not in self.cache:
            x = representaciones(self.mel_train, metodo, tiempo, ventana)
            media = np.float32(x.mean(dtype=np.float64))
            desviacion = np.float32(x.std(dtype=np.float64))
            if not np.isfinite(media) or not np.isfinite(desviacion) or desviacion <= 0:
                raise ValueError(f"Escala de entrenamiento inválida para {metodo}.")
            x = (x[self.orden] - media) / desviacion
            x_val = representaciones(self.mel_val, metodo, tiempo, ventana)
            x_val = (x_val - media) / desviacion
            # Los lotes se conservan en la RAM para dejar memoria de GPU a las redes.
            with tf.device("/CPU:0"):
                ds = tf.data.Dataset.from_tensor_slices((x, self.y_train)).batch(LOTE)
                opciones = tf.data.Options()
                opciones.threading.private_threadpool_size = 2
                ds = ds.with_options(opciones).prefetch(1)
            self.cache[clave] = (ds, x_val, (media, desviacion))
        return self.cache[clave]

    def entrenar(self, metodo, params):
        lotes, x_val, escala = self.datos(metodo, params)
        tf.keras.utils.set_random_seed(self.semilla)
        modelo = crear_red(x_val.shape[1:], params["tasa_aprendizaje"], params["dropout"])
        historia = modelo.fit(lotes, epochs=self.epocas, shuffle=False, verbose=0)
        perdidas = historia.history["loss"]
        if not np.isfinite(perdidas).all():
            raise ValueError(f"La pérdida de {metodo} dejó de ser finita.")
        return modelo, escala, perdidas, x_val

    def objetivo(self, ensayo):
        params = {k: ensayo.suggest_categorical(k, valores) for k, valores in BUSQUEDA.items()}
        errores = []
        for metodo, atributo in zip(METODOS[1:], ("brier_pcen_estandar", "brier_pcen_mediana")):
            tf.keras.backend.clear_session()
            modelo, _, _, x_val = self.entrenar(metodo, params)
            prob = np.asarray(modelo(x_val, training=False), dtype=np.float64).ravel()
            error = float(np.mean((prob - self.y_val) ** 2))
            if not np.isfinite(error):
                raise ValueError(f"Brier de validación inválido para {metodo}.")
            errores.append(error)
            ensayo.set_user_attr(atributo, error)
        return float(np.mean(errores))


def ajustar_optuna(ajuste, resultados, n_ensayos, huella, equipo):
    """Recupera los ensayos completos compatibles y ejecuta los que faltan."""
    ajustes = {
        "datos_sha256": huella, "semilla": ajuste.semilla, "epocas_por_modelo": ajuste.epocas,
        "lote": LOTE, "n_ensayos": n_ensayos, "busqueda": BUSQUEDA, "equipo": equipo,
        "tensorflow": tf.__version__, "keras": version("keras"), "numpy": np.__version__,
        "optuna": optuna.__version__, "numba": version("numba"), "scipy": version("scipy"),
        "dask": version("dask"), "version_prototipo": 2, "limite_normalizacion_pcen": LIMITE_NORMALIZACION_PCEN,
    }
    firma = hashlib.sha256(json.dumps(ajustes, sort_keys=True).encode()).hexdigest()[:16]
    bd = (resultados / f"optuna_{firma}.sqlite3").resolve().as_posix()
    # Algunas rutas de Windows contienen llaves, que Optuna usa también en sus URL.
    bd = bd.replace("{", "{{").replace("}", "}}")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    estudio = optuna.create_study(
        study_name=f"birdclef_final_{firma}", storage=f"sqlite:///{bd}", direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=ajuste.semilla), load_if_exists=True,
    )
    if not estudio.trials:
        estudio.enqueue_trial(PILOTO)

    def guardar_historial(actual, ultimo=None):
        filas = [{
            "ensayo": t.number + 1, "estado": t.state.name, **t.params, **t.user_attrs,
            "brier_promedio": t.value,
        } for t in actual.get_trials(deepcopy=False) if t.state.is_finished()]
        destino = resultados / "optuna_ensayos.csv"
        temporal = destino.with_suffix(".tmp")
        guardar_csv(pd.DataFrame(filas), temporal)
        temporal.replace(destino)
        if ultimo is not None and ultimo.state == TrialState.COMPLETE:
            completados = sum(fila["estado"] == "COMPLETE" for fila in filas)
            print(f"Optuna {completados}/{n_ensayos} · Brier medio {ultimo.value:.6f}", flush=True)

    previos = len(estudio.get_trials(deepcopy=False, states=(TrialState.COMPLETE,)))
    print(f"Ensayos completados: {previos}. Pendientes: {max(0, n_ensayos - previos)}.")
    if previos < n_ensayos:
        estudio.optimize(ajuste.objetivo, n_trials=n_ensayos - previos,
                         callbacks=[guardar_historial], gc_after_trial=True)
    guardar_historial(estudio)
    mejor = {"ensayo": estudio.best_trial.number + 1, "brier_promedio": estudio.best_value,
             **estudio.best_params, "estudio": ajustes}
    (resultados / "configuracion_elegida.json").write_text(
        json.dumps(mejor, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return dict(estudio.best_params), mejor


def entrenar_finales(ajuste, params, resultados):
    """Reentrena las tres redes y guarda los modelos y sus escalas para el paso 4."""
    destino = resultados / "modelos"
    destino.mkdir(exist_ok=True)
    fichas, historial, diagnostico = {}, [], []
    for metodo, archivo in ARCHIVOS_MODELO.items():
        tf.keras.backend.clear_session()
        modelo, escala, perdidas, x_val = ajuste.entrenar(metodo, params)
        probabilidades_val = np.asarray(modelo(x_val, training=False), dtype=np.float64).ravel()
        diagnostico.append({
            "metodo": metodo,
            "brier_validacion": float(np.mean((probabilidades_val - ajuste.y_val) ** 2)),
            "prob_min": float(np.min(probabilidades_val)),
            "prob_max": float(np.max(probabilidades_val)),
            "prob_std": float(np.std(probabilidades_val)),
        })
        modelo.save(destino / archivo)
        fichas[metodo] = {
            "archivo": archivo, "media": float(escala[0]), "desviacion": float(escala[1]),
        }
        if metodo == METODOS[1]:
            fichas[metodo]["tiempo"] = params["tiempo"]
        elif metodo == METODOS[2]:
            fichas[metodo]["ventana"] = params["ventana"]
        historial.extend({"metodo": metodo, "epoca": i, "loss": valor}
                         for i, valor in enumerate(perdidas, 1))
        print(f"{metodo} · {len(perdidas)} épocas · pérdida final {perdidas[-1]:.5f}")
    (destino / "escalas.json").write_text(
        json.dumps(fichas, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    guardar_csv(pd.DataFrame(historial), resultados / "entrenamiento_final.csv")
    guardar_csv(pd.DataFrame(diagnostico), resultados / "diagnostico_validacion.csv")
    ajuste.cache.clear()
    tf.keras.backend.clear_session()
    gc.collect()


def evaluar_campo(ruta, resultados, snr_db, semilla, cupy=None):
    """Lee las redes guardadas y predice las dos versiones de cada fragmento."""
    carpeta = resultados / "modelos"
    fichas = json.loads((carpeta / "escalas.json").read_text(encoding="utf-8"))
    modelos = {m: tf.keras.models.load_model(carpeta / ARCHIVOS_MODELO[m], compile=False)
               for m in METODOS}
    generador = np.random.default_rng(semilla)
    tablas, mediciones = [], []
    for meta, clips in bloques_campo(ruta):
        for inicio in range(0, len(meta), 16):
            filas = meta.iloc[inicio:inicio + 16]
            original = clips[inicio:inicio + 16]
            mezcla, snr = crear_ruido_rosa(original, generador, snr_db)
            mediciones.append(filas.assign(snr_db_medido=snr))
            # Se calculan una vez por lote y se reutilizan en los tres modelos.
            mels = (mel_batch(original, cupy), mel_batch(mezcla, cupy))
            for metodo, modelo in modelos.items():
                ficha = fichas[metodo]
                probs = []
                for mel in mels:
                    x = representaciones(mel, metodo, tiempo=ficha.get("tiempo", PILOTO["tiempo"]),
                                         ventana=ficha.get("ventana", PILOTO["ventana"]))
                    x = (x - np.float32(ficha["media"])) / np.float32(ficha["desviacion"])
                    # El CSV conserva precisión suficiente para recalcular el contraste por sitio.
                    prob = np.asarray(modelo(x, training=False), dtype=np.float64).ravel()
                    if len(prob) != len(filas) or not np.all(np.isfinite(prob) & (prob >= 0) & (prob <= 1)):
                        raise ValueError(f"Probabilidades inválidas en {metodo}.")
                    probs.append(prob)
                tablas.append(filas.assign(metodo=metodo, prob_original=probs[0], prob_ruido=probs[1]))
    predicciones = pd.concat(tablas, ignore_index=True)
    snr = pd.concat(mediciones, ignore_index=True)
    if not np.allclose(snr["snr_db_medido"], snr_db, atol=0.01, rtol=0):
        raise ValueError("La relación señal-ruido medida difiere del valor solicitado.")
    guardar_csv(predicciones, resultados / "predicciones_por_fragmento.csv")
    guardar_csv(snr, resultados / "snr_por_fragmento.csv")
    return predicciones, snr
