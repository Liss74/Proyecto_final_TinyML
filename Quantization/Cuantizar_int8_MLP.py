"""
Cuantización INT8.

Genera en la carpeta de salida:
  modelo_mlp_int8.tflite
  modelo_mlp_data.h             (modelo como arreglo C + normalización + cuantización E/S + clases)
  cuantizacion_resultados.json  (métricas, tamaños, operadores)

Uso (desde la raíz del proyecto):
  python Cuantizar_int8_MLP.py --modelo mlp_terreno.keras --datos Data/Processed_Data/Caracteristicas_RN --salida cuantizacion_mlp_int8
"""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


SEMILLA = 42
FRACCION_VALIDACION = 0.20
CARACTERISTICAS = ["duracion_zancada_s", "apoyo_pct", "posicion_ms_pct", "vel_ms_dps"]
CLASES = ["FE", "StrU", "StrD"]
CODIGO_CLASE = {c: i for i, c in enumerate(CLASES)}


def cargar_datos(ruta_datos: Path):
    archivos = sorted(ruta_datos.glob("participante_*.csv"))
    if not archivos:
        raise FileNotFoundError(f"No hay CSV de participantes en {ruta_datos}.")
    datos = pd.concat((pd.read_csv(a) for a in archivos), ignore_index=True)

    faltantes = set(["participante", "actividad", *CARACTERISTICAS]) - set(datos.columns)
    if faltantes:
        raise ValueError(f"Faltan columnas en los CSV: {sorted(faltantes)}.")

    participantes = sorted(datos["participante"].unique().tolist())
    ids_train, ids_val = train_test_split(participantes, test_size=FRACCION_VALIDACION, random_state=SEMILLA)
    train = datos.loc[datos["participante"].isin(ids_train)]
    val = datos.loc[datos["participante"].isin(ids_val)]

    escalador = StandardScaler().fit(train[CARACTERISTICAS])
    X_train = escalador.transform(train[CARACTERISTICAS]).astype(np.float32)
    X_val = escalador.transform(val[CARACTERISTICAS]).astype(np.float32)
    y_val = val["actividad"].map(CODIGO_CLASE).to_numpy(dtype=np.int32)
    print(f"{len(archivos)} CSV | entrenamiento: {len(ids_train)} participantes, {len(train):,} ventanas | "
          f"validación: {len(ids_val)} participantes, {len(val):,} ventanas")
    return X_train, X_val, y_val, escalador.mean_, escalador.scale_


def convertir_int8(model: tf.keras.Model, X_rep: np.ndarray) -> bytes:
    def dataset_representativo():
        for i in range(len(X_rep)):
            yield [X_rep[i : i + 1].astype(np.float32)]

    def configurar(conv):
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.representative_dataset = dataset_representativo
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.int8
        conv.inference_output_type = tf.int8
        return conv

    try:
        return configurar(tf.lite.TFLiteConverter.from_keras_model(model)).convert()
    except Exception as e:  # algunas versiones de Keras 3 / TF necesitan pasar por SavedModel
        print(f"from_keras_model falló ({e!r}); intentando vía SavedModel...")
        with tempfile.TemporaryDirectory() as tmp:
            model.export(tmp)
            return configurar(tf.lite.TFLiteConverter.from_saved_model(tmp)).convert()


class ModeloTFLite:
    """Envoltorio para evaluar el modelo INT8 ventana por ventana."""

    def __init__(self, contenido: bytes):
        self.interp = tf.lite.Interpreter(model_content=contenido)
        self.interp.allocate_tensors()
        self.entrada = self.interp.get_input_details()[0]
        self.salida = self.interp.get_output_details()[0]
        self.in_scale, self.in_zp = self.entrada["quantization"]
        self.out_scale, self.out_zp = self.salida["quantization"]

    def operadores(self):
        try:
            return sorted({d["op_name"] for d in self.interp._get_ops_details()})
        except Exception:
            return []

    def predecir(self, X: np.ndarray) -> np.ndarray:
        pred = []
        for i in range(len(X)):
            q = np.round(X[i : i + 1] / self.in_scale + self.in_zp)
            q = np.clip(q, -128, 127).astype(np.int8)
            self.interp.set_tensor(self.entrada["index"], q)
            self.interp.invoke()
            out = self.interp.get_tensor(self.salida["index"])[0].astype(np.float32)
            pred.append(int(np.argmax((out - self.out_zp) * self.out_scale)))
        return np.array(pred)


def escribir_header(ruta: Path, tflite: bytes, media, desv, tfm: ModeloTFLite):
    def lista(v):
        return ", ".join(f"{float(x):.9g}f" for x in v)

    filas = []
    for i in range(0, len(tflite), 12):
        filas.append("  " + ", ".join(f"0x{b:02x}" for b in tflite[i : i + 12]))
    cuerpo = ",\n".join(filas)
    nombres = ", ".join(f'"{c}"' for c in CLASES)
    caracs = ", ".join(f'"{c}"' for c in CARACTERISTICAS)

    with open(ruta, "w", encoding="utf-8") as f:
        f.write("// Generado por Cuantizar_int8_MLP.py. No editar a mano.\n#pragma once\n\n")
        f.write(f"#define MLP_N_CARACT   {len(CARACTERISTICAS)}\n")
        f.write(f"#define MLP_N_CLASES   {len(CLASES)}\n\n")
        f.write("// Orden de las características de entrada (debe respetarse en la placa)\n")
        f.write(f"const char* const MLP_CARACTERISTICAS[MLP_N_CARACT] = {{{caracs}}};\n\n")
        f.write("// Normalización z-score por característica: x_norm = (x - MEDIA) / DESV (calculada solo con entrenamiento)\n")
        f.write(f"const float MLP_MEDIA[MLP_N_CARACT] = {{{lista(media)}}};\n")
        f.write(f"const float MLP_DESV[MLP_N_CARACT]  = {{{lista(desv)}}};\n\n")
        f.write("// Cuantización de la entrada y la salida del modelo INT8\n")
        f.write(f"const float MLP_INPUT_SCALE  = {float(tfm.in_scale):.9g}f;\n")
        f.write(f"const int   MLP_INPUT_ZERO_POINT  = {int(tfm.in_zp)};\n")
        f.write(f"const float MLP_OUTPUT_SCALE = {float(tfm.out_scale):.9g}f;\n")
        f.write(f"const int   MLP_OUTPUT_ZERO_POINT = {int(tfm.out_zp)};\n\n")
        f.write(f"const char* const MLP_CLASES[MLP_N_CLASES] = {{{nombres}}};\n\n")
        f.write("alignas(8) const unsigned char modelo_mlp_tflite[] = {\n")
        f.write(cuerpo + "\n};\n")
        f.write(f"const unsigned int modelo_mlp_tflite_len = {len(tflite)};\n")


def main(args):
    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)

    X_train, X_val, y_val, media, desv = cargar_datos(Path(args.datos))

    model = tf.keras.models.load_model(args.modelo)
    print(f"Modelo cargado: {args.modelo}  (parámetros: {model.count_params()})")
    assert model.input_shape[-1] == len(CARACTERISTICAS), "el modelo no espera 4 características"

    tflite = convertir_int8(model, X_train)
    ruta_tflite = salida / "modelo_mlp_int8.tflite"
    ruta_tflite.write_bytes(tflite)

    tfm = ModeloTFLite(tflite)
    ops = tfm.operadores()
    print(f"Tamaño .tflite: {len(tflite) / 1024:.2f} KB")
    print(f"Entrada: scale={tfm.in_scale:.6g}, zero_point={tfm.in_zp}, dtype={tfm.entrada['dtype'].__name__}")
    print(f"Salida:  scale={tfm.out_scale:.6g}, zero_point={tfm.out_zp}, dtype={tfm.salida['dtype'].__name__}")
    print(f"Operadores del modelo (regístralos en el Arduino): {ops}")

    p_float = np.argmax(model.predict(X_val, verbose=0), axis=1)
    p_int8 = tfm.predecir(X_val)
    r = {
        "accuracy_float": float(accuracy_score(y_val, p_float)),
        "accuracy_int8": float(accuracy_score(y_val, p_int8)),
        "f1_macro_float": float(f1_score(y_val, p_float, average="macro")),
        "f1_macro_int8": float(f1_score(y_val, p_int8, average="macro")),
        "concordancia_float_int8": float(np.mean(p_float == p_int8)),
        "matriz_confusion_int8": confusion_matrix(y_val, p_int8, labels=range(len(CLASES))).tolist(),
    }
    print(
        f"val | acc float {r['accuracy_float']:.3f} -> int8 {r['accuracy_int8']:.3f} | "
        f"F1 float {r['f1_macro_float']:.3f} -> int8 {r['f1_macro_int8']:.3f} | "
        f"concordancia {r['concordancia_float_int8']:.3f}"
    )

    ruta_header = salida / "modelo_mlp_data.h"
    escribir_header(ruta_header, tflite, media, desv, tfm)

    with open(salida / "cuantizacion_resultados.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "modelo": str(args.modelo),
                "tamano_tflite_bytes": len(tflite),
                "entrada": {"escala": float(tfm.in_scale), "zero_point": int(tfm.in_zp)},
                "salida": {"escala": float(tfm.out_scale), "zero_point": int(tfm.out_zp)},
                "operadores": ops,
                "caracteristicas": CARACTERISTICAS,
                "clases": CLASES,
                "normalizacion": {"media": media.tolist(), "desviacion": desv.tolist()},
                "evaluacion_val": r,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"\nGenerado: {ruta_tflite}\n          {ruta_header}\n          {salida / 'cuantizacion_resultados.json'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Cuantización INT8 de la MLP para el Arduino Nano 33 BLE Sense")
    p.add_argument("--modelo", default="mlp_terreno.keras")
    p.add_argument("--datos", default="Data/Processed_Data/Caracteristicas_RN")
    p.add_argument("--salida", default="cuantizacion_mlp_int8")
    main(p.parse_args())
