# Detección de vocalizaciones de aves con BirdCLEF+ 2026

Este proyecto compara **Log-Mel**, **PCEN estándar** y **PCEN con mediana móvil** para detectar vocalizaciones de aves en fragmentos de cinco segundos del Pantanal brasileño. El objetivo es determinar si la mediana móvil reduce el deterioro del error de Brier frente a PCEN estándar al añadir ruido rosa.

## Detalles por entrega

### Entrega 1 · Definición del problema

Se presentó el conjunto de datos BirdCLEF+ 2026 y se definió una tarea de clasificación binaria. Para cada fragmento de cinco segundos, el modelo debía estimar la probabilidad de que contuviera al menos una vocalización de ave.

Se planteó comparar los tres métodos con la misma arquitectura de red. La hipótesis fue que PCEN con mediana móvil tendría un menor aumento del error de Brier que PCEN estándar al añadir ruido rosa en más de la mitad de los sitios sin empate.

### Entrega 2 · Prueba de concepto

En `01_PoC_preliminar.ipynb` se probó el flujo con **80 grabaciones**. Se obtuvieron **64 fragmentos para entrenamiento** y **16 para validación**. Se prepararon las tres representaciones del audio y se entrenó una red por método durante **tres épocas**.

Cada modelo evaluó los mismos fragmentos de validación con audio original y con ruido rosa añadido a **+10 dB**. El Brier de ambas condiciones y su diferencia se guardaron en `metrics_summary.csv`.

### Entrega 3 · Experimentos e hipótesis

En `02_experimentos_hipotesis.ipynb` se incorporó **Optuna** para ajustar las dos variantes de PCEN. La configuración se eligió según el menor Brier promedio de ambas variantes en validación. También se añadió la evaluación de **739 fragmentos de campo** y la **prueba de signos unilateral** para comparar el deterioro por sitio.

Las salidas guardadas corresponden a una **prueba rápida de dos ensayos**, con **16 fragmentos de entrenamiento** y **4 de validación**. En esa prueba, la mediana móvil se deterioró menos en **6 de 9 sitios** y se obtuvo **p = 0,25391**, por encima del nivel de significancia de **0,05**.

### Entrega 4 · Prototipo final

En `03_prototipo_final.ipynb` se completó el experimento con **192 fragmentos de entrenamiento**, **48 de validación** y **25 ensayos de Optuna**. En la ejecución de referencia se seleccionó el **ensayo 22** y se entrenaron desde cero los tres modelos.

Se evaluaron **739 fragmentos de 66 grabaciones en 9 sitios**. Cada modelo recibió los mismos fragmentos con audio original y con ruido rosa añadido a **+10 dB**. PCEN con mediana móvil presentó menor deterioro que PCEN estándar en **8 de los 9 sitios**, con **p = 0,01953**. Este resultado aporta evidencia a favor de la hipótesis en las condiciones evaluadas.

El cuaderno final utiliza los módulos de `src/` y genera un ZIP con las tablas y el gráfico de resultados.

## Estructura del repositorio

| Ruta | Contenido |
|---|---|
| `notebooks/01_PoC_preliminar.ipynb` | Prueba de concepto de la Entrega 2. |
| `notebooks/02_experimentos_hipotesis.ipynb` | Experimentos y prueba preliminar de la hipótesis de la Entrega 3. |
| `notebooks/03_prototipo_final.ipynb` | Cuaderno de la Entrega 4 con clonado automático y ejecución del experimento completo. |
| `src/__init__.py` | Funciones comunes para leer y guardar CSV. |
| `src/data_loader.py` | Carga las grabaciones y anotaciones y prepara los fragmentos. |
| `src/models.py` | Prepara el audio, ajusta los hiperparámetros, entrena los modelos y genera las predicciones. |
| `src/stats_tests.py` | Calcula las métricas y aplica la prueba de signos. |
| `results/` | Resultados del experimento. El resumen de métricas final es `diagnostico_campo.csv`. |
| `requirements.txt` | Dependencias de Python del proyecto. |
| `README.md` | Descripción de las entregas e instrucciones de ejecución. |

## Cómo ejecutar el prototipo en Google Colab

1. Abre el [cuaderno final en Google Colab](https://colab.research.google.com/github/Ejfuertes2899/exp-computacional-proyecto/blob/main/notebooks/03_prototipo_final.ipynb). Inicia sesión con tu cuenta de Google y selecciona una **GPU T4** si está disponible.
2. Comprueba que el enlace configurado en `URL_DATOS` esté accesible. Si vas a cargar los datos manualmente, sube `BirdCLEF_2026_datos_Entrega_4.zip` al panel **Archivos** de Colab.
3. Para la ejecución completa, usa `PRUEBA_RAPIDA = False` y `REAJUSTAR_OPTUNA = True`. Pulsa **Ejecutar todo**. La primera celda clona el repositorio en `/content/exp-computacional-proyecto` cuando necesita una copia para importar los módulos de `src/`.
4. Al finalizar, descarga `entrega_4_pcen_confirmacion_resultados.zip` desde la carpeta `results` del panel **Archivos**.

## Archivos generados por el prototipo final

**`diagnostico_campo.csv` es el resumen de métricas (`metrics summary`) de la Entrega 4.** Reúne el Brier y el ROC-AUC de los tres métodos con audio original y con ruido rosa.

| Archivo | Contenido |
|---|---|
| `diagnostico_campo.csv` | Métricas globales de campo por método y condición de audio. |
| `diagnostico_validacion.csv` | Métricas de los tres modelos en el conjunto de validación. |
| `optuna_ensayos.csv` | Hiperparámetros y error de Brier de cada ensayo del ajuste con Optuna. |
| `entrenamiento_final.csv` | Pérdida de entrenamiento de cada modelo por época. |
| `predicciones_por_fragmento.csv` | Probabilidades predichas para cada fragmento con audio original y con ruido rosa. |
| `snr_por_fragmento.csv` | Relación señal-ruido medida en cada fragmento de campo. |
| `brier_por_sitio.csv` | Error de Brier en ambas condiciones y cambio del error por sitio y método. |
| `prueba_signos_por_sitio.csv` | Resultado de la comparación de las dos variantes de PCEN en cada sitio. |
| `configuracion_elegida.json` | Hiperparámetros seleccionados para el entrenamiento final. Si se ejecuta Optuna, incluye el número del ensayo elegido y su Brier promedio de validación. |
| `resumen_hipotesis.json` | Resumen de la prueba de signos con el número de sitios, las victorias de cada variante, los empates y el valor p unilateral. |
| `deterioro_por_sitio.png` | Gráfico de la diferencia de deterioro del Brier entre PCEN estándar y PCEN con mediana móvil en cada sitio. |



## Referencias

- Datos de audio y anotaciones. [BirdCLEF+ 2026 en Kaggle](https://www.kaggle.com/competitions/birdclef-2026)
- Fundamento del método PCEN. [Lostanlen et al. (2019)](https://doi.org/10.1109/LSP.2018.2878620)
- Clasificación de audio con redes convolucionales en Keras. [Documentación de TensorFlow](https://www.tensorflow.org/tutorials/audio/simple_audio)
