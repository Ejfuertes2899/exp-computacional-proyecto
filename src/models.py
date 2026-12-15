"""Representaciones de audio, ajuste, entrenamiento y evaluación del prototipo final."""

import hashlib
import json
from functools import lru_cache

import numpy as np
from scipy.signal import lfilter

from . import guardar_csv
from .stats_tests import brier, diagnostico_probabilidades

METODOS = ("Log-Mel", "PCEN estándar", "PCEN con mediana móvil")
TASAS = [0.0001, 0.0003, 0.001]
DROPOUTS = [0.1, 0.3, 0.5]
TIEMPOS = [0.10, 0.25, 0.50, 0.75, 1.00]
VENTANAS = [11, 25, 51, 75, 101]


_FS_AUDIO = 32_000
_MUESTRAS_AUDIO = 5 * _FS_AUDIO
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


def mel_batch(clips):
    """Devuelve espectrogramas de magnitud con forma (fragmentos, 64, 498)."""
    clips = np.asarray(clips)
    if clips.ndim != 2 or clips.shape[1] != _MUESTRAS_AUDIO:
        raise ValueError("Se requieren fragmentos mono de cinco segundos a 32 kHz.")
    mels = np.empty((len(clips), _BANDAS_MEL, _TRAMAS_MEL), dtype=np.float32)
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
        salida = np.empty_like(entrada)
        # La mediana mira desde la trama actual hacia atrás y repite la primera al inicio.
        # Se agrupan cuatro fragmentos para limitar la memoria temporal de la mediana.
        for inicio in range(0, len(entrada), 4):
            bloque = entrada[inicio:inicio + 4]
            con_borde = np.pad(bloque, ((0, 0), (0, 0), (ventana - 1, 0)), mode="edge")
            ventanas = np.lib.stride_tricks.sliding_window_view(con_borde, ventana, axis=-1)
            fondo = np.median(ventanas, axis=-1)
            salida[inicio:inicio + 4] = _comprimir_pcen(bloque, fondo)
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


def crear_modelo(forma, tasa, dropout):
    """Crea la misma red del piloto y configura Adam para este ensayo."""
    import tensorflow as tf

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
    """Datos, preprocesamiento y configuración compartidos durante una ejecución."""

    def __init__(self, clips_train, y_train, clips_val, y_val, *, semilla, epocas, lote=32):
        self.y_train = y_train
        self.y_val = y_val
        self.semilla = semilla
        self.epocas = epocas
        self.lote = lote

        self.mel_train = mel_batch(clips_train)
        self.mel_val = mel_batch(clips_val)
        self.orden_entrenamiento = np.random.default_rng(semilla).permutation(len(y_train))
        self.datos_modelo = lru_cache(maxsize=12)(self._datos_modelo)

    def _datos_modelo(self, metodo, tiempo, ventana):
        """Prepara espectrogramas y obtiene la escala exclusivamente del entrenamiento."""
        x_train = representaciones(self.mel_train, metodo, tiempo=tiempo, ventana=ventana)
        x_val = representaciones(self.mel_val, metodo, tiempo=tiempo, ventana=ventana)
        media = np.float32(x_train.mean(dtype=np.float64))
        desviacion = np.float32(x_train.std(dtype=np.float64))
        if not np.isfinite(media) or not np.isfinite(desviacion) or desviacion <= 0:
            raise ValueError(f"La escala de entrenamiento para {metodo} es inválida.")
        return (x_train - media) / desviacion, (x_val - media) / desviacion, (media, desviacion)

    def entrenar(self, metodo, tasa, dropout, tiempo=0.50, ventana=51, verbose=0):
        import tensorflow as tf

        x_train, _, escala = self.datos_modelo(metodo, tiempo, ventana)
        tf.keras.utils.set_random_seed(self.semilla)
        modelo = crear_modelo(x_train.shape[1:], tasa, dropout)
        historia = modelo.fit(
            x_train[self.orden_entrenamiento], self.y_train[self.orden_entrenamiento],
            epochs=self.epocas, batch_size=self.lote, shuffle=False, verbose=verbose,
        )
        return modelo, escala, historia.history["loss"]


def ajustar_optuna(entrenamiento, resultados, huella_datos, equipo, *, reajustar, prueba_rapida):
    """Selecciona los parámetros y conserva los registros de los ensayos en CSV."""
    if reajustar:
        import optuna
        import pandas as pd
        import tensorflow as tf
        from optuna.trial import TrialState

        n_ensayos = 2 if prueba_rapida else 25

        def objetivo(ensayo):
            tasa = ensayo.suggest_categorical("tasa_aprendizaje", TASAS)
            dropout = ensayo.suggest_categorical("dropout", DROPOUTS)
            tiempo = ensayo.suggest_categorical("tiempo", TIEMPOS)
            ventana = ensayo.suggest_categorical("ventana", VENTANAS)
            errores = []

            for metodo, constante, tramas in [("PCEN estándar", tiempo, 51),
                                              ("PCEN con mediana móvil", 0.50, ventana)]:
                tf.keras.backend.clear_session()
                modelo, _, _ = entrenamiento.entrenar(metodo, tasa, dropout, constante, tramas)
                _, x_val, _ = entrenamiento.datos_modelo(metodo, constante, tramas)
                probabilidades = modelo.predict(x_val, batch_size=entrenamiento.lote, verbose=0).reshape(-1)
                error = brier(probabilidades, entrenamiento.y_val)
                if not np.isfinite(error):
                    raise RuntimeError(f"El Brier de validación de {metodo} no es finito.")
                errores.append(error)
                del modelo

            ensayo.set_user_attr("brier_pcen_estandar", errores[0])
            ensayo.set_user_attr("brier_pcen_mediana", errores[1])
            return float(np.mean(errores))

        def guardar_ensayos(estudio, ensayo=None):
            filas = [{
                "ensayo": t.number + 1,
                "estado": t.state.name,
                **t.params,
                "brier_pcen_estandar": t.user_attrs.get("brier_pcen_estandar"),
                "brier_pcen_mediana": t.user_attrs.get("brier_pcen_mediana"),
                "brier_promedio": t.value,
            } for t in estudio.get_trials(deepcopy=False) if t.state.is_finished()]
            destino = resultados / "optuna_ensayos.csv"
            temporal = destino.with_suffix(".tmp")
            guardar_csv(pd.DataFrame(filas), temporal)
            temporal.replace(destino)
            if ensayo is not None and ensayo.state == TrialState.COMPLETE:
                completados = sum(fila["estado"] == "COMPLETE" for fila in filas)
                print(f"Optuna {completados}/{n_ensayos} · Brier medio del ensayo {ensayo.value:.6f}")

        # La firma evita reutilizar ensayos de una muestra, configuración o modo distintos.
        config_estudio = {
            "datos": huella_datos,
            "semilla": entrenamiento.semilla,
            "epocas": entrenamiento.epocas,
            "lote": entrenamiento.lote,
            "ensayos": n_ensayos,
            "tasas": TASAS,
            "dropouts": DROPOUTS,
            "tiempos": TIEMPOS,
            "ventanas": VENTANAS,
            "version_experimento": 3,
            "limite_normalizacion_pcen": LIMITE_NORMALIZACION_PCEN,
            "tensorflow": tf.__version__, "numpy": np.__version__, "equipo": equipo,
        }
        firma = hashlib.sha256(json.dumps(config_estudio, sort_keys=True).encode()).hexdigest()[:16]
        bd_optuna = (resultados / f"optuna_{firma}.sqlite3").resolve()
        # Optuna interpreta llaves en la URL como sustituciones. Aquí son parte de la ruta.
        ruta_optuna = bd_optuna.as_posix().replace("{", "{{").replace("}", "}}")
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        estudio = optuna.create_study(
            study_name=f"birdclef_entrega_4_{firma}",
            storage=f"sqlite:///{ruta_optuna}",
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=entrenamiento.semilla),
            load_if_exists=True,
        )
        if not estudio.trials:
            # Se incluye la combinación usada en el piloto como primer ensayo.
            estudio.enqueue_trial({"tasa_aprendizaje": 0.0003, "dropout": 0.3,
                                   "tiempo": 0.50, "ventana": 51})

        previos = sum(t.state == TrialState.COMPLETE for t in estudio.get_trials(deepcopy=False))
        restantes = max(0, n_ensayos - previos)
        print(f"Ensayos ya completados: {previos}. Ensayos pendientes: {restantes}.")
        if restantes:
            estudio.optimize(objetivo, n_trials=restantes, callbacks=[guardar_ensayos], gc_after_trial=True)
        guardar_ensayos(estudio)

        params = dict(estudio.best_trial.params)
        ganador = {
            "modo": "prueba rápida" if prueba_rapida else "entrega",
            "ensayo": estudio.best_trial.number + 1,
            "brier_promedio_validacion": estudio.best_value,
            **params,
            "configuracion_del_estudio": config_estudio,
        }
        (resultados / "configuracion_elegida.json").write_text(
            json.dumps(ganador, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"Ensayo elegido: {ganador['ensayo']} · Brier medio {estudio.best_value:.6f}")

    else:
        params = {"tasa_aprendizaje": 0.001, "dropout": 0.1, "tiempo": 0.10, "ventana": 11}
        print("Comprobación con los hiperparámetros de la ejecución original en Colab.")
        (resultados / "configuracion_elegida.json").write_text(
            json.dumps({"modo": "hiperparametros_fijos", **params}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return params


def entrenar_finales(entrenamiento, params, resultados):
    """Entrena los tres modelos y guarda sus diagnósticos de validación."""
    import pandas as pd
    import tensorflow as tf

    modelos = {}
    ajustes = {}
    historial_final = []
    diagnostico = []
    prob_referencia = float(np.mean(entrenamiento.y_train))
    tf.keras.backend.clear_session()

    for metodo in METODOS:
        tiempo = params["tiempo"] if metodo == "PCEN estándar" else 0.50
        ventana = params["ventana"] if metodo == "PCEN con mediana móvil" else 51
        print(f"Entrenamiento final de {metodo}")
        modelo, escala, perdidas = entrenamiento.entrenar(
            metodo, params["tasa_aprendizaje"], params["dropout"], tiempo, ventana,
            verbose=2,
        )
        _, x_val, _ = entrenamiento.datos_modelo(metodo, tiempo, ventana)
        probabilidades_val = np.asarray(modelo(x_val, training=False), dtype=np.float64).ravel()
        datos_val = diagnostico_probabilidades(probabilidades_val, entrenamiento.y_val, prob_referencia)
        datos_val["brier_validacion"] = datos_val.pop("brier")
        diagnostico.append({"metodo": metodo, **datos_val})
        modelos[metodo] = modelo
        ajustes[metodo] = escala
        historial_final.extend({"metodo": metodo, "epoca": epoca, "loss": perdida}
                              for epoca, perdida in enumerate(perdidas, 1))

    guardar_csv(pd.DataFrame(historial_final), resultados / "entrenamiento_final.csv")
    diagnostico_validacion = pd.DataFrame(diagnostico)
    guardar_csv(diagnostico_validacion, resultados / "diagnostico_validacion.csv")
    diagnostico_mediana = next(fila for fila in diagnostico if fila["metodo"] == METODOS[2])
    entrenamiento.datos_modelo.cache_clear()
    return modelos, ajustes, diagnostico_validacion, diagnostico_mediana, prob_referencia


def evaluar_campo(modelos, ajustes, clips_field, field_meta, params, snr_db, semilla):
    """Predice sobre originales y copias con ruido, con una fila por método y fragmento."""
    import pandas as pd

    columnas = ["filename", "start", "end", "sitio", "etiqueta"]
    if len(clips_field) != len(field_meta) or len(field_meta) == 0:
        raise ValueError("Cada fragmento de campo debe tener una fila de metadatos.")
    metadatos = field_meta[columnas].reset_index(drop=True)
    if metadatos.duplicated(["filename", "start", "end"]).any():
        raise ValueError("Cada intervalo de campo debe aparecer una sola vez.")

    generador = np.random.default_rng(semilla)
    tablas = []
    snr_por_fragmento = []
    tamano_lote = 16
    for inicio in range(0, len(metadatos), tamano_lote):
        fin = inicio + tamano_lote
        originales = clips_field[inicio:fin]
        ruidosos, snr_medido = crear_ruido_rosa(originales, generador, snr_db)
        snr_por_fragmento.extend(snr_medido)
        mel_original = mel_batch(originales)
        mel_ruido = mel_batch(ruidosos)
        for nombre, modelo in modelos.items():
            centro, escala = ajustes[nombre]
            predicciones = []
            for mels in (mel_original, mel_ruido):
                x = representaciones(mels, nombre, tiempo=params["tiempo"], ventana=params["ventana"])
                x = ((x - centro) / escala).astype(np.float32, copy=False)
                probabilidades = np.asarray(modelo(x, training=False)).ravel()
                if len(probabilidades) != len(originales) or not np.all(
                    np.isfinite(probabilidades) & (probabilidades >= 0) & (probabilidades <= 1)
                ):
                    raise ValueError(f"Predicciones inválidas para {nombre}.")
                predicciones.append(probabilidades)

            tablas.append(metadatos.iloc[inicio:fin].assign(
                metodo=nombre, prob_original=predicciones[0], prob_ruido=predicciones[1]
            ))

    snr_medido = np.asarray(snr_por_fragmento)
    if not np.allclose(snr_medido, snr_db, atol=0.01, rtol=0):
        raise RuntimeError("La relación señal-ruido medida difiere de la configurada.")
    return pd.concat(tablas, ignore_index=True), snr_medido
