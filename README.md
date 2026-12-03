# Proyecto final de TinyML

El objetivo es distinguir caminar, subir escaleras y bajar escaleras con una sola IMU en la parte inferior de la tibia, izquierda o derecha. La red neuronal recibirá características de marcha calculadas por ventana a partir de la señal del giroscopio.

## Datos del proyecto

### Luo et al. (2020)

*A database of human gait performance on irregular and uneven surfaces collected by wearable sensors* es la base principal para entrenar y validar el reconocimiento de las tres actividades. El estudio incluye a 30 adultos jóvenes y registra ambas tibias a 100 Hz. Los datos crudos extraídos se guardan en [Data/Raw_Data/Luo_DB](Data/Raw_Data/Luo_DB/). [Artículo y diccionario de datos](https://pmc.ncbi.nlm.nih.gov/articles/PMC7343872/) · [Descarga directa de input data_SD.zip (1.9 GiB)](https://ndownloader.figshare.com/files/21998373)

| Etiqueta | Actividad | Ensayos |
| --- | --- | --- |
| `FE` (*Flat even*) | Caminar en superficie plana | 4 a 9 |
| `StrU` (*Upstairs*) | Subir escaleras | 16, 18, 20, 22, 24, 26 |
| `StrD` (*Downstairs*) | Bajar escaleras | 17, 19, 21, 23, 25, 27 |

Cada carpeta numerada identifica a un participante. En la copia local, los datos crudos tienen extensión `.txt.csv`. El número al inicio del nombre identifica el ensayo y el sufijo identifica el sensor. `9B` corresponde a la tibia derecha y `B6` a la izquierda. Por ejemplo, `1/16-000_00B432B6.txt.csv` contiene el primer ensayo de subida de la tibia izquierda del participante 1.

Para Salarian 2004 se utiliza `Gyr_Y`, la velocidad angular alrededor del eje mediolateral. Se convierte de rad/s a grados/s y se procesa cada tibia por separado.

Los autores también publicaron datos compilados en MATLAB. Para prepararlos, importaron los archivos de texto, aplicaron un filtro paso bajo Butterworth de segundo orden con corte a 6 Hz, contabilizaron las muestras faltantes y exportaron a `.mat`. El análisis del proyecto comienza con las señales crudas. [Procesamiento descrito por los autores](https://pmc.ncbi.nlm.nih.gov/articles/PMC7343872/)

### Grabaciones del Arduino

[Data/Raw_Data/Datos_Arduino](Data/Raw_Data/Datos_Arduino/) contiene las grabaciones del Arduino Nano 33 BLE Sense Rev1. Se reservan exclusivamente para la evaluación final, una vez fijados el preprocesamiento, las características y el modelo cuantizado. Las señales grabadas se podrán reproducir en la placa para comprobar el procesamiento y la clasificación.

## Procedimiento

1. Revisar la implementación de Salarian 2004 de la tesis con el [notebook piloto](Notebooks/01_Piloto_Salarian_Luo.ipynb), que prueba las tres actividades en ambas tibias y muestra los eventos TC, MS e IC sobre las señales.
2. Tras revisar el piloto, procesar todos los ensayos seleccionados de Luo y guardar los resultados por participante, terreno, ensayo y tibia en [Data/Processed_Data](Data/Processed_Data/).
3. Definir las características por ventana, como la cadencia y la variabilidad temporal, y adaptar el procesamiento para que pueda ejecutarse en tiempo real. Usar el mismo preprocesamiento y cálculo de características para preparar los datos del modelo y para ejecutarlo en la placa.
4. Entrenar y validar la red neuronal, cuantizarla e integrar el procesamiento y la inferencia en el Arduino Nano 33 BLE Sense Rev1. Evaluar el programa con las grabaciones reservadas y probar la detección en tiempo real con la IMU de la placa.

## Referencia de la comparativa de la tesis

### IMU_dataset_of_lower_limb_prosthetic_users de Wassall

En esta base, el eje anatómico equivalente se describe como `Gyroscope Y` y aparece como `Gyr_Y` en los CSV de las espinillas `PS` (protésica) y `OS` (contralateral). La señal está en rad/s y se convierte a grados por segundo para la comparativa.

El participante se identifica por el ZIP. El patrón de los CSV es `<terreno><ayuda><número><sensor>.csv`, con los campos unidos. [Datos y diccionario de Wassall en DataverseNO](https://dataverse.no/dataset.xhtml?persistentId=doi%3A10.18710%2FU8RGDL)

| Campo | Ejemplo | Valores y significado |
|
