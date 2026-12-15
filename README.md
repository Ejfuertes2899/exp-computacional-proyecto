# Detección de vocalizaciones de aves con BirdCLEF+ 2026

Este proyecto compara tres formas de preparar el audio para detectar si un fragmento de cinco segundos contiene al menos una vocalización de ave. Se usaron grabaciones del Pantanal brasileño en dos condiciones: audio original y audio con ruido rosa añadido.

## Objetivo

Determinar si **PCEN con mediana móvil** presenta un menor deterioro del error de Brier que **PCEN estándar** al añadir ruido rosa. Se incluyó **Log-Mel** como referencia para comparar el desempeño de los tres métodos.

## Metodología

1. **Preparación de los datos.** Se seleccionaron 240 grabaciones focales y se recortaron los cinco segundos centrales de cada una. Se usaron **192 fragmentos para entrenamiento** y **48 para validación**.
2. **Ajuste con Optuna.** Se realizaron **25 ensayos**. En cada ensayo se entrenó una red para cada variante de PCEN. Se eligió la configuración con el menor Brier promedio de ambas redes en validación. En la ejecución de referencia se seleccionó el **ensayo 22**.
3. **Entrenamiento final.** Se entrenaron desde cero tres redes convolucionales con la misma arquitectura, una para Log-Mel, otra para PCEN estándar y otra para PCEN con mediana móvil.
4. **Evaluación de campo.** Se evaluaron **739 fragmentos de 66 grabaciones en 9 sitios**. De ellos, **212** tenían al menos un ave anotada. Cada modelo recibió los mismos fragmentos originales y las mismas copias con ruido rosa añadido a una relación señal-ruido de **+10 dB**.
5. **Comparación por sitio.** Se calculó cuánto cambió el Brier de cada método al añadir ruido. Se aplicó una **prueba de signos unilateral** para evaluar si la mediana móvil presentaba menor deterioro que PCEN estándar en más de la mitad de los sitios sin empate.

## Resultados principales

En la ejecución de referencia, PCEN con mediana móvil presentó menor deterioro que PCEN estándar en **8 de los 9 sitios**, sin empates. La prueba de signos obtuvo un **valor p de 0,01953**, inferior al nivel de significancia de **0,05**. El resultado aporta evidencia a favor de la mediana móvil bajo las condiciones evaluadas.

| Método | Brier original | Brier con ruido rosa | ROC-AUC original | ROC-AUC con ruido rosa |
|---|---:|---:|---:|---:|
| Log-Mel | 0,243962 | 0,261789 | 0,422040 | 0,423866 |
| PCEN estándar | 0,249966 | 0,287335 | 0,641214 | 0,653620 |
| PCEN con mediana móvil | **0,227566** | **0,259693** | **0,728993** | **0,770748** |

Un **Brier menor** indica menos error en las probabilidades. Un **ROC-AUC mayor** indica que el modelo distingue mejor los fragmentos con aves anotadas de aquellos sin aves anotadas.

Con ruido rosa, la mediana móvil obtuvo el menor Brier y el mayor ROC-AUC entre los tres modelos. Su Brier quedó por encima de **0,25**, el error de la referencia que asigna una probabilidad fija de **0,50** a todos los fragmentos.

## Estructura del repositorio

El cuaderno final organiza la ejecución del experimento. Las funciones que utiliza están en `src/`.

| Ruta | Contenido |
|---|---|
| `notebooks/01_PoC_preliminar.ipynb` | Prueba de concepto preliminar. |
| `notebooks/02_experimentos_hipotesis.ipynb` | Experimentos y avance de la evaluación de la hipótesis. |
| `notebooks/03_prototipo_final.ipynb` | Cuaderno que configura el experimento, importa los módulos de `src/` y ejecuta el prototipo. |
| `src/__init__.py` | Funciones comunes para leer y guardar archivos CSV. |
| `src/data_loader.py` | Carga las grabaciones y anotaciones, prepara los fragmentos y organiza los conjuntos de datos. |
| `src/models.py` | Prepara las representaciones del audio, ajusta los hiperparámetros, entrena los modelos y genera predicciones. |
| `src/stats_tests.py` | Calcula el Brier y el ROC-AUC, y aplica la prueba de signos. |
| `results/` | Resultados del experimento. El resumen de métricas es `diagnostico_campo.csv`. |
| `requirements.txt` | Dependencias de Python del proyecto. |
| `README.md` | Descripción del proyecto e instrucciones de ejecución. |

## Cómo ejecutar el prototipo en Google Colab

1. Abre `notebooks/03_prototipo_final.ipynb` en Google Colab y selecciona una **GPU T4** si está disponible.
2. Si el repositorio aún no está clonado en la sesión, añade una celda al inicio y ejecuta este comando. Cambia `TU_USUARIO` por tu nombre de usuario en GitHub.

   ```python
   !git clone https://github.com/TU_USUARIO/exp-computacional-proyecto.git /content/exp-computacional-proyecto
   ```

   Esto copia el repositorio a `/content/exp-computacional-proyecto` para que el cuaderno encuentre la carpeta `src/`.

3. Carga `BirdCLEF_2026_datos_Entrega_4.zip` en Colab o comprueba que el enlace configurado en `URL_DATOS` esté accesible. El cuaderno busca primero el archivo indicado en `RUTA_DATOS`.
4. Ejecuta las celdas en orden. Para realizar el experimento completo con Optuna, usa `PRUEBA_RAPIDA = False` y `REAJUSTAR_OPTUNA = True`.
5. Al finalizar, abre la carpeta `results` en el panel **Archivos** de Colab y descarga `entrega_4_pcen_confirmacion_resultados.zip`.

## Archivos CSV generados

**`diagnostico_campo.csv` es el resumen de métricas del proyecto (`metrics summary`)**. El cuaderno genera ese archivo con el Brier y el ROC-AUC de cada método, tanto para el audio original como para el audio con ruido rosa.

| Archivo | Qué contiene |
|---|---|
| `diagnostico_campo.csv` | Resumen global de los tres métodos en las dos condiciones de audio. |
| `diagnostico_validacion.csv` | Métricas de los tres modelos en los 48 fragmentos de validación. |
| `optuna_ensayos.csv` | Hiperparámetros y valores de Brier de los 25 ensayos del ajuste completo. |
| `entrenamiento_final.csv` | Valor de la función de pérdida de cada modelo en cada época de entrenamiento. |
| `predicciones_por_fragmento.csv` | Probabilidades predichas para cada fragmento de campo, con audio original y con ruido rosa. |
| `snr_por_fragmento.csv` | Relación señal-ruido medida en cada fragmento de campo. |
| `brier_por_sitio.csv` | Brier original, Brier con ruido y cambio del error para cada método y sitio. |
| `prueba_signos_por_sitio.csv` | Comparación de las dos variantes de PCEN y resultado en cada sitio. |

Los CSV se guardan en **UTF-8 con BOM** para conservar las tildes al abrirlos en Excel. El ZIP también incluye `configuracion_elegida.json`, `resumen_hipotesis.json` y el gráfico `deterioro_por_sitio.png`.

## Referencias

- Datos de audio y anotaciones. [BirdCLEF+ 2026 en Kaggle](https://www.kaggle.com/competitions/birdclef-2026)
- Fundamento del método PCEN. [Lostanlen et al. (2019)](https://doi.org/10.1109/LSP.2018.2878620)
- Clasificación de audio con redes convolucionales en Keras. [Documentación de TensorFlow](https://www.tensorflow.org/tutorials/audio/simple_audio)
