"""Exporta eventos de Salarian 2004 con dos filtros IIR causales a 100 Hz."""

import argparse
import csv
import re
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, lfilter, lfilter_zi, sosfilt, sosfilt_zi


RAIZ = Path(__file__).resolve().parents[1]
DATOS = RAIZ / "Data" / "Raw_Data" / "Luo_DB"
SALIDA = RAIZ / "Data" / "Processed_Data" / "Resultados_Salarian_IIR"

FS_HZ = 100
ENSAYOS = {"FE": range(4, 10), "StrU": range(16, 27, 2), "StrD": range(17, 28, 2)}
ACTIVIDAD = {ensayo: terreno for terreno, ensayos in ENSAYOS.items() for ensayo in ensayos}
TIBIAS = {"9B": "right", "B6": "left"}
NOMBRE_CRUDO = re.compile(r"(\d+)-.+(9B|B6)\.txt\.csv", re.IGNORECASE)

COLUMNAS = (
    "participante", "actividad", "ensayo", "tibia", "tc_s", "ms_s", "ic_s",
    "vel_ms_dps", "confirmacion_s", "duracion_ensayo_s",
)

B_PASO_ALTO = [1.0, -1.0]
A_PASO_ALTO = [1.0, -(0.995 ** (200 / FS_HZ))]
SOS_PASO_BAJO = butter(2, 30.0, btype="lowpass", fs=FS_HZ, output="sos")
ZI_PASO_ALTO = lfilter_zi(B_PASO_ALTO, A_PASO_ALTO)
ZI_PASO_BAJO = sosfilt_zi(SOS_PASO_BAJO)

SEPARACION_MS = 50
BUSQUEDA_CONTACTO = 150
MARGEN_MS = 4


@dataclass(frozen=True)
class Senal:
    """Índices en la cuadrícula de paquetes del ensayo, desde cero."""

    omega_deg_s: np.ndarray
    inicio_muestra: int
    muestras_retenidas: int

    @property
    def duracion_s(self):
        return (self.inicio_muestra + len(self.omega_deg_s)) / FS_HZ


def cargar_senal(ruta):
    """Reconstruye la cuadrícula y mantiene el último giro en huecos internos."""

    datos = pd.read_csv(
        ruta, encoding="utf-8-sig", skipinitialspace=True,
        usecols=lambda nombre: nombre.strip() in {"PacketCounter", "Gyr_Y"},
    )
    datos.columns = datos.columns.str.strip()
    contador = datos["PacketCounter"].to_numpy(dtype=np.int64)
    omega = datos["Gyr_Y"].to_numpy(dtype=float)
    incrementos = np.diff(contador) % 65536
    if np.any(incrementos == 0):
        raise ValueError(f"Contador de paquete repetido en {ruta}")

    paquetes = np.r_[0, np.cumsum(incrementos)]
    validos = np.isfinite(omega)
    observados = paquetes[validos]
    if len(observados) < 3:
        raise ValueError(f"Giroscopio sin suficientes muestras válidas en {ruta}")

    cuadricula = np.arange(observados[0], observados[-1] + 1)
    anterior = np.searchsorted(observados, cuadricula, side="right") - 1
    return Senal(
        np.rad2deg(omega[validos][anterior]),
        int(cuadricula[0]),
        len(cuadricula) - len(observados),
    )


def polaridad(referencia):
    """Fija la orientación con caminata en plano para un participante y tibia."""

    p01, p99 = np.quantile(referencia, [0.01, 0.99])
    return 1 if p99 >= -p01 else -1


def filtrar(omega_deg_s, signo):
    """Dos filtros de una pasada con estado inicial en equilibrio."""

    omega = omega_deg_s * signo
    paso_alto, _ = lfilter(
        B_PASO_ALTO, A_PASO_ALTO, omega, zi=ZI_PASO_ALTO * omega[0]
    )
    paso_bajo, _ = sosfilt(SOS_PASO_BAJO, paso_alto, zi=ZI_PASO_BAJO * paso_alto[0])
    return paso_alto, paso_bajo


def detectar_eventos(paso_alto, paso_bajo):
    """Entrega (TC, MS, IC, confirmación) en muestras del ensayo.

    MS se confirma con una caída de 25 °/s tras un pico de al menos 50 °/s.
    TC es el último mínimo válido anterior a MS en la señal suavizada.
    IC se confirma con el primer mínimo válido posterior en el paso alto.
    Cada búsqueda solo consulta el prefijo que ya habría recibido el Arduino.
    """

    valle = pico = base_pico = float(paso_alto[0])
    indice_pico = 0
    ms_anterior = -SEPARACION_MS
    ic_anterior = -1
    pendiente = None

    for ahora, valor in enumerate(paso_alto):
        if pendiente is not None:
            tc, ms = pendiente
            inicio = ms + MARGEN_MS
            fin = min(ahora + 1, ms + BUSQUEDA_CONTACTO)
            if fin - inicio >= 3:
                minimos, _ = find_peaks(
                    -paso_alto[inicio:fin], height=20.0, prominence=10.0, distance=4
                )
                indices = minimos + inicio
                validos = indices[paso_alto[indices] < -20.0]
                if len(validos):
                    ic = int(validos[0])
                    yield tc, ms, ic, ahora
                    ic_anterior = ic
                    pendiente = None
            if ahora >= ms + BUSQUEDA_CONTACTO:
                pendiente = None

        valle = min(valle, valor)
        if valor > pico:
            pico, indice_pico, base_pico = valor, ahora, valle
        if pico - valor < 25.0:
            continue

        if pico >= 50.0 and pico - base_pico >= 25.0 and indice_pico - ms_anterior >= SEPARACION_MS:
            ms = indice_pico
            inicio = max(0, ms - BUSQUEDA_CONTACTO, ms_anterior + 10, ic_anterior + 1)
            fin = ms - MARGEN_MS
            ms_anterior = ms
            pendiente = None

            if fin - inicio >= 3:
                minimos, _ = find_peaks(
                    -paso_bajo[inicio:fin], height=20.0, prominence=3.0, distance=5
                )
                indices = minimos + inicio
                validos = indices[paso_bajo[indices] < -20.0]
                if len(validos):
                    pendiente = (int(validos[-1]), ms)

        valle = pico = base_pico = valor
        indice_pico = ahora


def guardar_csv(ruta, columnas, filas):
    """Reemplaza el CSV después de escribirlo completo."""

    ruta.parent.mkdir(parents=True, exist_ok=True)
    temporal = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=ruta.parent, delete=False
        ) as archivo:
            temporal = Path(archivo.name)
            writer = csv.writer(archivo)
            writer.writerow(columnas)
            writer.writerows(filas)
        temporal.chmod(0o644)
        temporal.replace(ruta)
    finally:
        if temporal is not None:
            temporal.unlink(missing_ok=True)


def archivos_participante(carpeta):
    archivos = {}
    for ruta in carpeta.iterdir():
        match = NOMBRE_CRUDO.fullmatch(ruta.name)
        if match is None or int(match[1]) not in ACTIVIDAD:
            continue
        clave = (int(match[1]), TIBIAS[match[2].upper()])
        if clave in archivos:
            raise ValueError(f"Hay dos archivos para {carpeta.name}, ensayo {clave[0]}, {clave[1]}")
        archivos[clave] = ruta

    esperados = {(ensayo, tibia) for ensayo in ACTIVIDAD for tibia in TIBIAS.values()}
    if faltantes := esperados.difference(archivos):
        raise ValueError(f"Faltan señales en {carpeta}: {sorted(faltantes)}")
    return archivos


def eventos_participante(participante, carpeta):
    archivos = archivos_participante(carpeta)
    senales = {clave: cargar_senal(ruta) for clave, ruta in sorted(archivos.items())}
    signos = {
        tibia: polaridad(np.concatenate([
            senales[ensayo, tibia].omega_deg_s for ensayo in ENSAYOS["FE"]
        ]))
        for tibia in TIBIAS.values()
    }

    filas = []
    n_eventos = 0
    sin_eventos = 0
    muestras_retenidas = 0
    for (ensayo, tibia), senal in senales.items():
        paso_alto, paso_bajo = filtrar(senal.omega_deg_s, signos[tibia])
        llaves = participante, ACTIVIDAD[ensayo], ensayo, tibia
        duracion = f"{senal.duracion_s:.2f}"
        eventos = list(detectar_eventos(paso_alto, paso_bajo))
        for tc, ms, ic, confirmacion in eventos:
            tiempos = tuple(
                f"{(senal.inicio_muestra + indice) / FS_HZ:.2f}"
                for indice in (tc, ms, ic)
            )
            confirmacion_s = (senal.inicio_muestra + confirmacion) / FS_HZ
            filas.append((
                *llaves, *tiempos, f"{paso_alto[ms]:.6f}", f"{confirmacion_s:.2f}", duracion
            ))
        if not eventos:
            # Conserva la duración para generar ventanas de una señal sin detecciones.
            filas.append((*llaves, "", "", "", "", "", duracion))
            sin_eventos += 1
        n_eventos += len(eventos)
        muestras_retenidas += senal.muestras_retenidas

    return filas, n_eventos, sin_eventos, muestras_retenidas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datos", type=Path, default=DATOS)
    parser.add_argument("--salida", type=Path, default=SALIDA)
    parser.add_argument("--participantes", type=int, nargs="+")
    args = parser.parse_args()

    carpetas = {
        int(carpeta.name): carpeta for carpeta in args.datos.iterdir()
        if carpeta.is_dir() and carpeta.name.isdecimal()
    }
    participantes = sorted(set(args.participantes or carpetas))
    if not participantes:
        parser.error(f"No se encontraron participantes en {args.datos}")
    if faltantes := set(participantes).difference(carpetas):
        parser.error(f"Participantes ausentes: {sorted(faltantes)}")

    total_eventos = total_sin_eventos = total_retenidas = 0
    for participante in participantes:
        filas, eventos, sin_eventos, retenidas = eventos_participante(
            participante, carpetas[participante]
        )
        guardar_csv(args.salida / f"participante_{participante:02d}.csv", COLUMNAS, filas)
        total_eventos += eventos
        total_sin_eventos += sin_eventos
        total_retenidas += retenidas
        print(f"Participante {participante:02d}: {eventos} tríos", flush=True)

    print(f"{len(participantes)} CSV, {total_eventos} tríos, {total_sin_eventos} señales sin detecciones.")
    print(f"Muestras retenidas para cubrir huecos internos: {total_retenidas}.")


if __name__ == "__main__":
    main()
