# Detección de vocalizaciones de aves con BirdCLEF+ 2026

Este proyecto compara tres formas de preparar el audio para detectar si un fragmento de cinco segundos contiene al menos una vocalización de ave. La evaluación utiliza grabaciones del Pantanal brasileño en dos condiciones: audio original y audio con ruido rosa añadido.

## Objetivo

Determinar si **PCEN con mediana móvil** presenta un menor deterioro del error de Brier que **PCEN estándar** al añadir ruido rosa. Se incluyó **Log-Mel** como referencia para comparar el desempeño de los tres métodos.

## Metodología

1. **Preparación de los datos.** Se seleccionaron 240 grabaciones focales y se extrajeron los cinco segundos centrales de cada una. Se usaron **192 fragmentos para entrenamiento** y **48 para validación**.
2. **Ajuste con Optuna.** Se realizaron **25 ensayos**. En cada ensayo se entrenó una red para cada variante de PCEN. La configuración se eligió según el menor error de Brier promedio de ambas redes en validación. En esta ejecución se seleccionó el **ensayo 22**.
3. **Entrenamiento final.** Se entrenaron desde cero tres redes convolucionales con la misma arquitectura, una para Log-Mel, otra para PCEN estándar y otra para PCEN con mediana móvil.
4. **Evaluación de campo.** Se evaluaron **739 fragmentos de 66 grabaciones en 9 sitios**. De ellos, **212** tenían al menos un ave anotada. Cada modelo recibió los mismos fragmentos en su versión original y con ruido rosa añadido a una relación señal-ruido de **+10 dB**.
5. **Comparación por sitio.** Para cada método se calculó cuánto cambió el Brier al añadir ruido. Se aplicó una **prueba de signos unilateral** para evaluar si la mediana móvil presentaba menor deterioro que PCEN estándar en más de la mitad de los sitios sin empate.

## Resultados principales

La mediana móvil presentó menor deterioro que PCEN estándar en **8 de los 9 sitios**, sin empates. La prueba de signos obtuvo un **valor p de 0,01953**, inferior al nivel de significancia de **0,05**. Este resultado aporta evidencia a favor de la mediana móvil bajo las condiciones evaluadas.

| Método | Brier original | Brier con ruido rosa | ROC-AUC original | ROC-AUC con ruido rosa |
|---|---:|---:|---:|---:|
| Log-Mel | 0,243962 | 0,261789 | 0,422040 | 0,423866 |
| PCEN estándar | 0,249966 | 0,287335 | 0,641214 | 0,653620 |
| PCEN con mediana móvil | **0,227566** | **0,259693** | **0,728993** | **0,770748** |

Un **Brier menor** indica menor error en las probabilidades. Un **ROC-AUC mayor** indica que el modelo distingue mejor los fragmentos con aves anotadas de los fragmentos sin aves anotadas. Con ruido rosa, la mediana móvil obtuvo los mejores valores en ambas métricas entre los tres modelos. Su Brier con ruido quedó por encima del de la referencia constante, que fue **0,25**.

## Estructura del repositorio

| Ruta | Contenido |
|---|---|
| `notebooks/01_PoC_preliminar.ipynb` | Prueba de concepto preliminar. |
| `notebooks/02_experimentos_hipotesis.ipynb` | Experimentos y avance de la evaluación de la hipótesis. |
| `notebooks/03_prototipo_final.ipynb` | Cuaderno final para ejecutar el experimento completo en Google Colab. |
| `src/` | Módulos del proyecto para cargar datos, definir modelos y realizar pruebas estadísticas. |
| `results/` | Resultados del experimento. El resumen de métricas es `diagnostico_campo.csv`. |
| `requirements.txt` | Dependencias de Python del proyecto. |
| `README.md` | Descripción del proyecto e instrucciones de ejecución. |

## Cómo ejecutar el prototipo en Google Colab

1. Abre `notebooks/03_prototipo_final.ipynb` en Google Colab.
2. Selecciona un entorno con **GPU T4** si está disponible.
3. Carga `BirdCLEF_2026_datos_Entrega_4.zip` o asegúrate de que el enlace configurado en `URL_DATOS` esté accesible. El cuaderno busca primero el archivo indicado en `RUTA_DATOS`.
4. Ejecuta las celdas en orden. Para la ejecución completa, usa `PRUEBA_RAPIDA = False` y `REAJUSTAR_OPTUNA = True`.
5. Al finalizar, descarga `entrega_4_pcen_confirmacion_resultados.zip` desde la carpeta `results` del panel de archivos de Colab.

## Archivos CSV generados

**`diagnostico_campo.csv` es el resumen de métricas del proyecto (`metrics summary`)**. Ese es el nombre con el que lo genera el cuaderno. Contiene el Brier y el ROC-AUC de cada método, con audio original y con ruido rosa.

| Archivo | Qué contiene |
|---|---|
| `diagnostico_campo.csv` | Resumen global de los tres métodos en las dos condiciones de audio. |
| `diagnostico_validacion.csv` | Métricas de los tres modelos en los 48 fragmentos de validación. |
| `optuna_ensayos.csv` | Hiperparámetros y valores de Brier de los 25 ensayos de Optuna. |
| `entrenamiento_final.csv` | Valor de la función de pérdida en cada época de entrenamiento de los tres modelos. |
| `predicciones_por_fragmento.csv` | Probabilidades predichas para cada fragmento de campo, con audio original y con ruido rosa. |
| `snr_por_fragmento.csv` | Relación señal-ruido medida en cada fragmento de campo. |
| `brier_por_sitio.csv` | Brier original, Brier con ruido y cambio del error para cada método y sitio. |
| `prueba_signos_por_sitio.csv` | Comparación de las dos variantes de PCEN y resultado de cada sitio. |

El ZIP también incluye `configuracion_elegida.json`, `resumen_hipotesis.json` y el gráfico `deterioro_por_sitio.png`.

## Referencias

- Datos de audio y anotaciones. [BirdCLEF+ 2026 en Kaggle](https://www.kaggle.com/competitions/birdclef-2026)
- Fundamento del método PCEN. [Lostanlen et al. (2019)](https://doi.org/10.1109/LSP.2018.2878620)
- Clasificación de audio con redes convolucionales en Keras. [Documentación de TensorFlow](https://www.tensorflow.org/tutorials/audio/simple_audio)
