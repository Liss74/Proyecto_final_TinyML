"""Resume zancadas por ventana de 2.5 s en un CSV por participante."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from Salarian_IIR import FS_HZ, RAIZ, SALIDA as RESULTADOS, guardar_csv


SALIDA = RAIZ / "Data" / "Processed_Data" / "Caracteristicas_RN"
MUESTRAS_VENTANA = 250
CLAVES = ["participante", "actividad", "ensayo", "tibia"]
COLUMNAS = (
    *CLAVES, "inicio_s", "fin_s", "n_zancadas",
    "duracion_zancada_s", "apoyo_pct", "posicion_ms_pct", "vel_ms_dps",
)


def caracteristicas_por_senal(registros):
    duraciones = registros["duracion_ensayo_s"].unique()
    if len(duraciones) != 1 or not np.isfinite(duraciones[0]) or duraciones[0] <= 0:
        raise ValueError("Cada señal requiere una duración de ensayo única y positiva.")

    eventos = registros.dropna(subset=["ic_s"]).sort_values("ic_s")
    muestras = round(duraciones[0] * FS_HZ)
    ventanas = defaultdict(list)
    previo = None
    for actual in eventos.itertuples(index=False):
        valores = (actual.tc_s, actual.ms_s, actual.ic_s, actual.vel_ms_dps, actual.confirmacion_s)
        if not all(np.isfinite(valores)) or not actual.tc_s < actual.ms_s < actual.ic_s <= actual.confirmacion_s:
            raise ValueError("Se encontró un trío de eventos no válido.")
        instante_disponible = actual.confirmacion_s
        if previo is not None and previo.ic_s < actual.tc_s:
            zancada = actual.ic_s - previo.ic_s
            apoyo = 100 * (actual.tc_s - previo.ic_s) / zancada
            ms_relativo = 100 * (actual.ms_s - actual.tc_s) / (actual.ic_s - actual.tc_s)
            instante_disponible = max(instante_disponible, previo.confirmacion_s)
            cierre = round(instante_disponible * FS_HZ)
            ventanas[cierre // MUESTRAS_VENTANA].append(
                (zancada, apoyo, ms_relativo, actual.vel_ms_dps)
            )
        previo = actual

    for indice in range(muestras // MUESTRAS_VENTANA):
        zancadas = ventanas[indice]
        mediana = (
            tuple(f"{valor:.6f}" for valor in np.median(zancadas, axis=0))
            if zancadas else ("", "", "", "")
        )
        yield (
            f"{indice * MUESTRAS_VENTANA / FS_HZ:.2f}",
            f"{(indice + 1) * MUESTRAS_VENTANA / FS_HZ:.2f}",
            len(zancadas),
            *mediana,
        )


def procesar_participante(ruta, salida):
    datos = pd.read_csv(ruta)
    if datos.empty or datos["participante"].nunique() != 1:
        raise ValueError(f"Se esperaba un único participante en {ruta}")

    filas = []
    sin_zancadas = 0
    for clave, registros in datos.groupby(CLAVES, sort=False):
        for ventana in caracteristicas_por_senal(registros):
            if ventana[2] == 0:
                sin_zancadas += 1
                continue
            filas.append((*clave, *ventana))

    guardar_csv(salida / ruta.name, COLUMNAS, filas)
    return len(filas), sin_zancadas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resultados", type=Path, default=RESULTADOS)
    parser.add_argument("--salida", type=Path, default=SALIDA)
    args = parser.parse_args()
    if args.resultados.resolve() == args.salida.resolve():
        parser.error("Los resultados de eventos y de características requieren rutas distintas.")
    archivos = sorted(args.resultados.glob("participante_*.csv"))
    if not archivos:
        parser.error(f"No hay CSV de participantes en {args.resultados}")

    total = total_sin_zancadas = 0
    for archivo in archivos:
        ventanas, sin_zancadas = procesar_participante(archivo, args.salida)
        total += ventanas
        total_sin_zancadas += sin_zancadas
        print(f"{archivo.stem}: {ventanas} ventanas guardadas, {sin_zancadas} vacías omitidas", flush=True)

    print(f"{len(archivos)} CSV, {total} ventanas guardadas, {total_sin_zancadas} vacías omitidas.")


if __name__ == "__main__":
    main()
