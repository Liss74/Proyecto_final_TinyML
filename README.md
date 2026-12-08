# Proyecto final de TinyML

El objetivo es reconocer caminata en plano, subida de escaleras y bajada de escaleras con una sola IMU colocada en la parte inferior de la tibia. El modelo recibirá características de marcha por ventana y se ejecutará en un Arduino Nano 33 BLE Sense Rev1.

## Bases de datos

### Luo et al. (2020)

La base de Luo aporta las señales para entrenar y validar el modelo. Contiene registros a 100 Hz de 30 adultos jóvenes, organizados por participante y ensayo. La copia local está en [Data/Raw_Data/Luo_DB](Data/Raw_Data/Luo_DB/). [Artículo y protocolo](https://pmc.ncbi.nlm.nih.gov/articles/PMC7343872/) · [Descargar datos crudos (1.9 GiB)](https://ndownloader.figshare.com/files/21998373)

| Etiqueta | Actividad        | Ensayos                |
| -------- | ---------------- | ---------------------- |
| `FE`     | Caminar en plano | 4 a 9                  |
| `StrU`   | Subir escaleras  | 16, 18, 20, 22, 24, 26 |
| `StrD`   | Bajar escaleras  | 17, 19, 21, 23, 25, 27 |

De cada ensayo se usa el canal `Gyr_Y`, correspondiente al giro alrededor del eje mediolateral de la tibia. Los archivos con sufijo `9B` corresponden a la tibia derecha (`right`) y los de sufijo `B6` a la izquierda (`left`). Cada tibia se procesa por separado. La etiqueta de actividad corresponde al ensayo completo y se conserva en los CSV procesados.

### Grabaciones del Arduino

[Data/Raw_Data/Datos_Arduino](Data/Raw_Data/Datos_Arduino/) contiene grabaciones del Arduino Nano 33 BLE Sense Rev1 organizadas por persona y actividad. Los CSV usan una frecuencia nominal de 100 Hz y guardan el tiempo, la aceleración en `g` y la velocidad angular en grados por segundo para los tres ejes.

Estas grabaciones se reservan exclusivamente para la **evaluación final**. Se usarán para comprobar el procesamiento y las predicciones del modelo cuantizado en la placa una vez fijados el detector, las entradas y el modelo.

## Scripts

### Salarian_IIR.py

[Salarian_IIR.py](Scripts/Salarian_IIR.py) lee los ensayos de Luo, reconstruye los tiempos a partir de `PacketCounter` y convierte `Gyr_Y` de rad/s a grados/s. Fija la polaridad por participante y tibia con los ensayos de caminata en plano y cubre los huecos internos con la última lectura válida. El detector aplica un paso alto IIR de primer orden y un paso bajo IIR Butterworth de segundo orden con corte de 30 Hz. Ambos filtros son causales.

| Sigla | Evento | Qué representa |
| --- | --- | --- |
| `TC` | Contacto terminal | El pie se despega y empieza el balanceo. |
| `MS` | Balanceo medio | Pico de velocidad angular de la tibia durante el balanceo. |
| `IC` | Contacto inicial | El pie vuelve a tocar el suelo o el escalón. |

El script guarda **un CSV por participante** en [Resultados_Salarian_IIR](Data/Processed_Data/Resultados_Salarian_IIR/). Cada trío de eventos lleva la actividad, el ensayo, la tibia, los tiempos de TC, MS e IC, la velocidad angular en MS, el instante de confirmación y la duración de la señal. Esta salida permite revisar la detección y sirve de entrada para calcular las características.

### Caracteristicas_RN.py

[Caracteristicas_RN.py](Scripts/Caracteristicas_RN.py) toma los eventos de un mismo ensayo y tibia, forma zancadas de IC a IC y asigna cada zancada a la ventana de **2.5 s** en la que se confirma su IC de cierre. Guarda la mediana por ventana de cada característica.

| Característica       | Cálculo por zancada                                            |
| -------------------- | -------------------------------------------------------------- |
| `duracion_zancada_s` | Tiempo entre dos IC consecutivos de la misma tibia.            |
| `apoyo_pct`          | Porcentaje de la zancada desde el IC inicial hasta TC.         |
| `posicion_ms_pct`    | Posición de MS, en porcentaje, dentro del balanceo de TC a IC. |
| `vel_ms_dps`         | Velocidad angular filtrada en MS, en grados por segundo.       |

**Especificaciones**

| Entrada                           | Cómo se calcula por zancada                            | Qué aporta                                                          |
| --------------------------------- | ------------------------------------------------------ | ------------------------------------------------------------------- |
| **Duración de zancada**           | `IC − IC anterior`, en segundos                        | El ritmo de marcha.                                                 |
| **Porcentaje de apoyo**           | `100 × (FC − IC anterior) / (IC − IC anterior)`        | Qué fracción del ciclo pasa el pie apoyado.                         |
| **Posición de MS en el balanceo** | `100 × (MS − FC) / (IC − FC)`                          | Si el pico ocurre temprano o tarde mientras el pie está en el aire. |
| **Velocidad angular en MS**       | Valor de `Gyr_Y` filtrado en el instante de MS, en °/s | Qué tan rápido gira la tibia en el pico de balanceo.                |

**Comprobación piloto con 24 señales**

|Actividad|Zancada|Apoyo|Posición de MS|Velocidad en MS|
|---|--:|--:|--:|--:|
|Caminar en plano|1.00 s|57%|69%|435 °/s|
|Subir escaleras|0.97 s|61%|68%|299 °/s|
|Bajar escaleras|0.93 s|53%|51%|398 °/s|

La salida es **un CSV por participante** en [Caracteristicas_RN](Data/Processed_Data/Caracteristicas_RN/). Cada fila identifica la actividad, el ensayo, la tibia y los límites de la ventana. Solo se guardan ventanas con al menos una zancada. La columna `n_zancadas` permite evaluar el conteo como posible quinta entrada de la red. Los CSV se prepararon para entrenar y validar por participante, manteniendo sus dos tibias en la misma partición.

## Red neuronal

El modelo es un perceptrón multicapa (MLP) `4 → 8 → 3` con 67 parámetros entrenables. Por cada ventana de 2.5 s, recibirá las medianas de duración de zancada, porcentaje de apoyo, posición de MS en el balanceo y velocidad angular en MS.

| Componente         | Configuración                                                                                                                                  |
| ------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| Capa oculta        | 8 neuronas densas con ReLU.                                                                                                                    |
| Capa de salida     | 3 neuronas con `softmax` para `FE`, `StrU` y `StrD`.                                                                                           |
| Aprendizaje        | Retropropagación y optimizador Adam con tasa de aprendizaje fija de `0.001`.                                                                   |
| Función de pérdida | `SparseCategoricalCrossentropy` con etiquetas enteras.                                                                                         |
| Entrenamiento      | Lotes de 32 y hasta 100 épocas.                                                                                                                |
| Parada temprana    | Detener si la pérdida de validación (`val_loss`) pasa 10 épocas sin mejorar y restaurar los pesos de la época con menor pérdida de validación. |

El entrenamiento y la validación usarán los CSV de Luo en [Data/Processed_Data/Caracteristicas_RN](Data/Processed_Data/Caracteristicas_RN/). La división será por participante, con **80 % para entrenamiento (24 participantes)** y **20 % para validación (6 participantes)**. Todos los ensayos, ventanas y tibias de una misma persona quedarán en la misma partición.

Las medias y las desviaciones estándar para estandarizar las entradas se calcularán con el conjunto de entrenamiento. El desempeño se evaluará con F1 macro y una matriz de confusión.


## Ejecución

Desde la raíz del proyecto, con NumPy, pandas y SciPy instalados, ejecuta los scripts en este orden.

```bash
python Scripts/Salarian_IIR.py
python Scripts/Caracteristicas_RN.py
```

## Demostración en tiempo real

El Arduino muestrea el IMU en una cuadrícula de 100 Hz y procesa un eje del giroscopio de una sola tibia. Ejecuta Salarian con filtros IIR causales, calcula las cuatro medianas por ventana de 2.5 s y aplica la MLP `int8` en la placa. Python muestra por BLE el resultado de cada ventana. Una ventana sin zancadas completas se informa como tal.

1. En Arduino IDE, abre [HAR_Nano_BLE_v3.ino](Data_adquisition/Adquisicion_datos/HAR_Nano_BLE_v3/HAR_Nano_BLE_v3.ino). Instala el núcleo **Arduino Mbed OS Nano Boards** y las bibliotecas **ArduinoBLE**, **Arduino_LSM9DS1** y **Chirale_TensorFlowLite**. Selecciona **Arduino Nano 33 BLE**, el puerto USB de la placa y pulsa **Subir**. El sketch ya incluye la cabecera del modelo cuantizado.
2. Fija la placa en la parte inferior de la tibia izquierda o derecha. Alinea el eje seleccionado del giroscopio con el eje mediolateral de la tibia. Desde la raíz del proyecto, con `bleak` y `numpy` instalados, ejecuta el ejemplo siguiente. Cambia `--eje y` a `x` o `z` si corresponde al montaje.

   ```bash
   python Data_adquisition/Bleak.py --en-vivo --eje y
   ```

3. Después de la cuenta atrás de 3 s, camina en plano durante los primeros 5 s para calibrar la polaridad. Cuando Python confirme la calibración, prueba caminar en plano, subir y bajar escaleras. Cada toma dura 30 s. Si ya conoces la polaridad de ese montaje, puedes usar `--signo 1` o `--signo -1` para clasificar desde la primera ventana con zancadas.

### Reconexión e historial de la toma

Durante un corte de BLE, el Arduino sigue procesando y guarda en RAM el resultado de cada ventana. Si el enlace vuelve durante la toma, Python lee el resultado más reciente y lo muestra si corresponde a una ventana nueva. Por ejemplo, si el corte ocurre después de mostrar la ventana 3 y la conexión vuelve cuando ya terminó la 7, la vista en vivo muestra la 7 y continúa con las siguientes.

Al terminar los 30 s y recuperar el enlace, Python descarga las **12 ventanas en orden**, verifica el historial con CRC32 y lo muestra completo. El historial incluye tanto las ventanas que se mostraron en vivo como las que transcurrieron durante el corte.

Cada predicción muestra el tiempo de inferencia en milisegundos, medido con el reloj del Arduino durante la ejecución de la MLP. La medición cubre la llamada a `Invoke()`. El muestreo, Salarian, la preparación de la entrada y la comunicación BLE quedan fuera de ese intervalo. Al final, Python calcula el promedio y el tiempo acumulado a partir del historial verificado y de las ventanas que sí se clasificaron.

Si cerraste Python o se agotó el tiempo de reconexión, ejecuta `python Data_adquisition/Bleak.py --recuperar-vivo` para recuperar la toma mientras la placa siga encendida y no hayas iniciado otra.

El modo de adquisición original se sigue ejecutando con `--persona` y `--actividad`. Si indicas ambos en `--en-vivo`, Python descarga el crudo después del historial con su propia verificación CRC32. Úsalos cuando toda la toma corresponda a la actividad indicada.

Si vuelves a cuantizar el modelo, copia la nueva [cabecera generada](Quantization/cuantizacion_mlp_int8/modelo_mlp_data.h) a la carpeta del sketch antes de compilar.

### Reproducir una grabación por BLE

`--reproducir-csv` acepta el formato de `Data/Raw_Data/Datos_Arduino` con 3,000 muestras en la cuadrícula de 100 Hz. Python envía el eje del giroscopio que elijas. El Arduino confirma cada bloque y verifica el CRC32 de la señal completa antes de iniciar la reproducción. Si se corta BLE antes de iniciar la reproducción, Python espera a que vuelva el enlace y reanuda la carga desde la última muestra confirmada. Solo solicita el inicio cuando el Arduino confirma las 3,000 muestras y el CRC32 del CSV. Usa Ctrl+C para cancelar la espera.

```bash
python Data_adquisition/Bleak.py \
  --reproducir-csv Data/Raw_Data/Datos_Arduino/Persona1/Bajar_escaleras/P1_bajar_escaleras_001.csv \
  --referencia Data/Raw_Data/Datos_Arduino/Persona1/Caminar/P1_caminar_001.csv \
  --eje y
```

Usa `--referencia` con una toma de caminata en plano de la misma tibia y el mismo montaje. También puedes indicar `--signo 1` o `--signo -1` si ya conoces la polaridad. Con `--signo auto` y sin referencia, los primeros 5 s del archivo se reservan para calibrarla, así que deben corresponder a caminata en plano.

Después de cargar el archivo y de la cuenta atrás, el Arduino reproduce la señal durante 30 s. Ejecuta Salarian y el modelo en la placa, y Python muestra las predicciones conforme se cierran las ventanas de 2.5 s. Durante esta reproducción se aplica el mismo comportamiento de [reconexión e historial](#reconexión-e-historial-de-la-toma) que en `--en-vivo`. `--recuperar-vivo` también permite recuperar una reproducción que siga en RAM.

Con el sketch actualizado y el entorno de entrenamiento activo, añade `--diagnostico` al comando de reproducción para comparar el Nano con Python. Al final se recuperan las cuatro características y los tensores `int8` de la placa mediante BLE con verificación CRC32. La consola muestra qué coincide por ventana. Python también ejecuta el modelo cuantizado con la entrada del Nano para comprobar si ambos obtienen la misma clase con los mismos valores.
