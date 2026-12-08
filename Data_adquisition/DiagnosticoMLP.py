"""Compara la reproducción de un CSV en el Nano con el pipeline de Python."""

import json
import struct
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "Scripts"))

from Caracteristicas_RN import COLUMNAS, MUESTRAS_VENTANA, caracteristicas_por_senal
from Salarian_IIR import FS_HZ, detectar_eventos, filtrar, polaridad

MODELOS = RAIZ / "Quantization" / "cuantizacion_mlp_int8"
TRAZA_PRIMERA = struct.Struct("<7x3fx")
TRAZA_SEGUNDA = struct.Struct("<7xf4b3b2x")
COLUMNAS_EVENTOS = ("tc_s", "ms_s", "ic_s", "vel_ms_dps", "confirmacion_s", "duracion_ensayo_s")


def ventanas_pc(giro, signo, inicio):
    paso_alto, paso_bajo = filtrar(giro[inicio:], signo)
    duracion = len(giro) / FS_HZ
    filas = [
        ((tc + inicio) / FS_HZ, (ms + inicio) / FS_HZ, (ic + inicio) / FS_HZ,
         paso_alto[ms], (confirmacion + inicio) / FS_HZ, duracion)
        for tc, ms, ic, confirmacion in detectar_eventos(paso_alto, paso_bajo)
    ]
    if not filas:
        filas.append((np.nan, np.nan, np.nan, np.nan, np.nan, duracion))
    registros = pd.DataFrame(filas, columns=COLUMNAS_EVENTOS)
    return list(caracteristicas_por_senal(registros))


class DiagnosticoMLP:
    def __init__(self):
        ruta_json = MODELOS / "cuantizacion_resultados.json"
        ruta_modelo = MODELOS / "modelo_mlp_int8.tflite"
        if not ruta_json.is_file() or not ruta_modelo.is_file():
            raise RuntimeError(f"Faltan el modelo int8 o los parámetros de normalización en {MODELOS}.")
        parametros = json.loads(ruta_json.read_text(encoding="utf-8"))
        if tuple(parametros["caracteristicas"]) != COLUMNAS[-4:]:
            raise RuntimeError("El modelo usa un orden de características distinto del pipeline.")
        self.clases = parametros["clases"]
        self.media = np.asarray(parametros["normalizacion"]["media"], dtype=np.float32)
        self.desviacion = np.asarray(parametros["normalizacion"]["desviacion"], dtype=np.float32)
        self.interprete = tf.lite.Interpreter(
            model_path=str(ruta_modelo),
            experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF,
        )
        self.interprete.allocate_tensors()
        self.entrada, = self.interprete.get_input_details()
        self.salida, = self.interprete.get_output_details()
        if (tuple(self.entrada["shape"]) != (1, 4) or tuple(self.salida["shape"]) != (1, 3)
                or self.entrada["dtype"] != np.int8 or self.salida["dtype"] != np.int8):
            raise RuntimeError("El modelo local debe recibir 4 valores int8 y devolver 3.")

    def cuantizar(self, caracteristicas):
        escala, cero = self.entrada["quantization"]
        normalizadas = (np.asarray(caracteristicas, dtype=np.float32) - self.media) / self.desviacion
        cuantizadas = np.rint(normalizadas / np.float32(escala) + np.float32(cero))
        return np.clip(cuantizadas, -128, 127).astype(np.int8)

    def inferir(self, entrada):
        self.interprete.set_tensor(self.entrada["index"], np.asarray([entrada], dtype=np.int8))
        self.interprete.invoke()
        return self.interprete.get_tensor(self.salida["index"])[0]

    def comparar(self, giro, codigo_signo, resultados, paquetes):
        inicio = 5 * FS_HZ if codigo_signo == 0 else 0
        signo_pc = polaridad(giro[:inicio]) if inicio else (1 if codigo_signo == 1 else -1)
        esperadas = ventanas_pc(giro, signo_pc, inicio)
        print(f"\n  Comparación Nano / PC · signo PC {signo_pc:+d}")
        print(f"  Características en orden  {', '.join(COLUMNAS[-4:])}")
        print(f"  Salida int8 en orden  {', '.join(self.clases)}")
        coincidencias = Counter()
        comparables = 0
        for resultado, ventana in zip(resultados, esperadas, strict=True):
            inicio_s, fin_s, zancadas, *caracteristicas = ventana
            print(f"\n  [{inicio_s}–{fin_s} s] {resultado.zancadas}/{zancadas} zancadas Nano/PC")
            if resultado.ventana * MUESTRAS_VENTANA <= inicio:
                print(f"    Calibración · signo Nano {resultado.signo:+d}")
                continue
            if resultado.signo != signo_pc:
                print(f"    Signo distinto · Nano {resultado.signo:+d}, PC {signo_pc:+d}")
            if resultado.zancadas == zancadas:
                coincidencias["zancadas"] += 1
            if not zancadas or resultado.clase >= len(self.clases):
                if 0 <= resultado.clase < len(self.clases):
                    print(f"    Nano clasificó como {self.clases[resultado.clase]}")
                if zancadas:
                    print(f"    PC clasificó como {self.clases[self.inferir(self.cuantizar(caracteristicas)).argmax()]}")
                continue

            indice = 2 * (resultado.ventana - 1)
            primeras = TRAZA_PRIMERA.unpack(paquetes[indice])
            cuarta, *tensores = TRAZA_SEGUNDA.unpack(paquetes[indice + 1])
            caracteristicas_nano = (*primeras, cuarta)
            entrada_nano, salida_nano = tensores[:4], tensores[4:]
            caracteristicas_pc = np.asarray(caracteristicas, dtype=np.float32)
            entrada_pc = self.cuantizar(caracteristicas_pc)
            salida_pc = self.inferir(entrada_pc)
            salida_pc_con_nano = self.inferir(entrada_nano)
            clase_pc = self.clases[salida_pc.argmax()]
            clase_nano = self.clases[resultado.clase]
            comparables += 1
            coincidencias["características"] += np.allclose(
                caracteristicas_nano, caracteristicas_pc, atol=0.002, rtol=0
            )
            coincidencias["entrada int8"] += np.array_equal(entrada_nano, entrada_pc)
            coincidencias["cuantización con características del Nano"] += np.array_equal(
                entrada_nano, self.cuantizar(caracteristicas_nano)
            )
            coincidencias["salida int8 con la entrada del Nano"] += np.array_equal(
                salida_nano, salida_pc_con_nano
            )
            coincidencias["clase con la entrada del Nano"] += resultado.clase == salida_pc_con_nano.argmax()
            print(f"    Nano  {np.round(caracteristicas_nano, 4).tolist()}  {entrada_nano} → {salida_nano} {clase_nano}")
            print(f"    PC    {[round(float(v), 4) for v in caracteristicas_pc]}"
                  f"  {entrada_pc.tolist()} → {salida_pc.tolist()} {clase_pc}")
            if not np.array_equal(entrada_nano, entrada_pc):
                print(f"    PC con la entrada del Nano → {salida_pc_con_nano.tolist()}"
                      f" {self.clases[salida_pc_con_nano.argmax()]}")

        procesadas = len(esperadas) - inicio // MUESTRAS_VENTANA
        print(f"\n  Coincidencias en número de zancadas  {coincidencias['zancadas']}/{procesadas}")
        if comparables:
            for campo in ("características", "entrada int8", "cuantización con características del Nano",
                          "salida int8 con la entrada del Nano", "clase con la entrada del Nano"):
                print(f"  Coincidencias en {campo}  {coincidencias[campo]}/{comparables}")
        else:
            print("  Sin ventanas clasificadas en ambos pipelines para comparar los tensores.")
