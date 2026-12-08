"""Adquisicion HAR robusta por BLE | Arduino Nano 33 BLE Sense | protocolo v3.
Incluye contadores de 3 s y 30 s en consola (sin cambiar el firmware).

Instalar: pip install bleak numpy
Ejemplo:  python Bleak.py --persona P2 --actividad caminar --tomas 1
En vivo:  python Bleak.py --en-vivo --eje y
Recuperar predicciones: python Bleak.py --recuperar-vivo
Reproducir: python Bleak.py --reproducir-csv toma.csv --eje y --signo 1

Flujo: conectar -> START -> desconectar intencionalmente -> grabar 30 s
sin depender de BLE -> reconectar -> transferir -> verificar CRC32 -> CSV.
La grabacion permanece en RAM del Nano tras perder Bluetooth, NO tras reiniciarlo.
Requiere HAR_Nano_BLE_v3.ino; incompatible con firmware v2.
"""

import argparse
import asyncio
import csv
import json
import struct
import time
import zlib
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
from bleak import BleakClient, BleakScanner
from bleak.exc import BleakError

NOMBRE = "HAR-Nano"
UUID_CONTROL = "7a1c0002-5b6e-4c1d-9a3f-3f2b8c9d0001"
UUID_ESTADO  = "7a1c0003-5b6e-4c1d-9a3f-3f2b8c9d0001"
UUID_DATOS   = "7a1c0004-5b6e-4c1d-9a3f-3f2b8c9d0001"
UUID_CRC     = "7a1c0005-5b6e-4c1d-9a3f-3f2b8c9d0001"
UUID_META    = "7a1c0006-5b6e-4c1d-9a3f-3f2b8c9d0001"
UUID_RESULTADO = "7a1c0007-5b6e-4c1d-9a3f-3f2b8c9d0001"
UUID_HISTORIAL = "7a1c0008-5b6e-4c1d-9a3f-3f2b8c9d0001"
UUID_CARGA = "7a1c0009-5b6e-4c1d-9a3f-3f2b8c9d0001"
UUID_ESTADO_CARGA = "7a1c000a-5b6e-4c1d-9a3f-3f2b8c9d0001"
UUID_TRAZA = "7a1c000b-5b6e-4c1d-9a3f-3f2b8c9d0001"
CMD_START, CMD_SEND, CMD_RESEND, CMD_ABORT, CMD_VIVO, CMD_HISTORIAL, CMD_REPRODUCIR = range(1, 8)
CMD_TRAZA = 8
CARGA_VACIA, CARGA_EN_CURSO, CARGA_VALIDA, CARGA_CRC_ERRONEO = range(4)
INICIAR_CARGA, CARGAR_MUESTRAS = 1, 2
FORMATO_ESTADO_CARGA = struct.Struct("<BIHBI")
MUESTRAS_POR_BLOQUE = 8
PREPARANDO, CALIBRANDO, CALIBRADO, PREDICCION, SIN_ZANCADAS, ERROR_MODELO, SIN_TOMA_VIVA = range(7)
VERSION_RESULTADO = 2
FORMATO_RESULTADO = struct.Struct("<BIHBBB3Hb3s")
FORMATOS_RESULTADO = {1: struct.Struct("<BIHBBB3Hb"), VERSION_RESULTADO: FORMATO_RESULTADO}
PREFIJO_HISTORIAL = struct.Struct("<BIH")
FORMATO_RESUMEN = struct.Struct("<BIHBI")  # Campos comunes a ambos tamaños de historial.
CLASES_VIVO = ("FE (caminar en plano)", "StrU (subir escaleras)", "StrD (bajar escaleras)")
VENTANA_S = 2.5
REPOSO, CUENTA_ATRAS, GRABANDO, LISTO, ENVIANDO = range(5)
NOMBRES_ESTADO = ("REPOSO", "CUENTA_ATRAS", "GRABANDO", "LISTO", "ENVIANDO")

FS_HZ = 100
DURACION_S = 30
CUENTA_ATRAS_S = 3
N_MUESTRAS = FS_HZ * DURACION_S
N_VENTANAS = int(DURACION_S / VENTANA_S)
N_CANALES = 6
PAYLOAD = 18
N_BYTES = N_MUESTRAS * N_CANALES * 2
N_PAQUETES = N_BYTES // PAYLOAD
assert N_BYTES % PAYLOAD == 0
ESC_ACEL = 1000.0
ESC_GIRO = 10.0
ACTIVIDADES = ("reposo", "caminar", "correr", "subir_escaleras", "bajar_escaleras")
META_FORMATO = "<BIHHHHIH"
META_LONGITUD = struct.calcsize(META_FORMATO)


class ConexionPerdida(ConnectionError):
    """La sesion GATT actual no sirve; debe abrirse otra."""


class FirmwareIncompatible(RuntimeError):
    pass


def formato_resultado(datos):
    version = datos[0] if datos else None
    formato = FORMATOS_RESULTADO.get(version)
    if formato is None or len(datos) != formato.size:
        raise FirmwareIncompatible(
            f"Formato de resultado incompatible (versión {version}, {len(datos)} bytes)."
        )
    return formato


@dataclass(frozen=True)
class Meta:
    version: int
    id_toma: int
    muestras: int
    huecos: int
    acel_reutilizada: int
    giro_reutilizado: int
    duracion_ms: int
    retraso_max_us: int

    @classmethod
    def desde_bytes(cls, datos):
        if len(datos) != META_LONGITUD:
            raise FirmwareIncompatible(
                f"Metadata de {len(datos)} bytes: se esperaba protocolo v3 ({META_LONGITUD})"
            )
        meta = cls(*struct.unpack(META_FORMATO, bytes(datos)))
        if meta.version != 3:
            raise FirmwareIncompatible(f"Protocolo {meta.version}: se necesita firmware v3")
        return meta


@dataclass(frozen=True)
class ResultadoVivo:
    id_toma: int
    ventana: int
    estado: int
    zancadas: int
    clase: int
    probabilidades: tuple
    signo: int
    inferencia_us: Optional[int] = None

    @classmethod
    def desde_bytes(cls, datos):
        _, toma, ventana, estado, zancadas, clase, p0, p1, p2, signo, *tiempo = (
            formato_resultado(datos).unpack(datos)
        )
        if estado not in range(7) or signo not in (-1, 0, 1) or ventana > N_VENTANAS:
            raise RuntimeError("El Arduino publicó un estado de inferencia desconocido.")
        if estado == PREDICCION and (
            not 0 <= clase < len(CLASES_VIVO) or not zancadas or max(p0, p1, p2) > 10000
        ):
            raise RuntimeError("El Arduino publicó una predicción inválida.")
        inferencia_us = int.from_bytes(tiempo[0], "little") if tiempo and estado == PREDICCION else None
        return cls(toma, ventana, estado, zancadas, clase, (p0, p1, p2), signo, inferencia_us)


@dataclass(frozen=True)
class EstadoCarga:
    crc: int
    muestras: int
    estado: int
    toma_reproducida: int

    @classmethod
    def desde_bytes(cls, datos):
        if len(datos) != FORMATO_ESTADO_CARGA.size:
            raise FirmwareIncompatible("Formato de carga CSV incompatible.")
        version, crc, muestras, estado, toma = FORMATO_ESTADO_CARGA.unpack(datos)
        if version != 1:
            raise FirmwareIncompatible("Versión de carga CSV incompatible.")
        if (
            estado not in range(4) or muestras > N_MUESTRAS
            or (estado == CARGA_VACIA and muestras != 0)
            or (estado == CARGA_EN_CURSO and muestras == N_MUESTRAS)
            or (estado in (CARGA_VALIDA, CARGA_CRC_ERRONEO) and muestras != N_MUESTRAS)
        ):
            raise RuntimeError("El Arduino publicó un estado de carga inválido.")
        return cls(crc, muestras, estado, toma)

    def completa(self, crc):
        return self.estado == CARGA_VALIDA and self.muestras == N_MUESTRAS and self.crc == crc


def leer_giro_csv(ruta, eje):
    columna = f"g{eje}_dps"
    try:
        with ruta.open(encoding="utf-8-sig", newline="") as archivo:
            lector = csv.DictReader(archivo)
            if not {"t_s", columna}.issubset(lector.fieldnames or ()):
                raise ValueError(f"se requieren las columnas t_s y {columna}")
            datos = np.array(
                [(float(fila["t_s"]), float(fila[columna])) for fila in lector],
                dtype=np.float64,
            )
        if len(datos) != N_MUESTRAS:
            raise ValueError(f"se esperaban {N_MUESTRAS} muestras, llegaron {len(datos)}")
        if not np.isfinite(datos).all():
            raise ValueError("la señal contiene valores no finitos")
        if not np.allclose(datos[:, 0], np.arange(N_MUESTRAS) / FS_HZ, rtol=0, atol=0.0005):
            raise ValueError("t_s debe comenzar en 0 y avanzar en pasos de 0.01 s")
        giro = np.rint(datos[:, 1] * ESC_GIRO)
        if np.any((giro < -32768) | (giro > 32767)):
            raise ValueError(f"{columna} está fuera del rango de la adquisición v3")
        return giro.astype("<i2")
    except (OSError, ValueError, TypeError, csv.Error) as exc:
        raise RuntimeError(f"No se pudo leer {ruta}: {exc}") from exc


def nombre_estado(valor):
    return NOMBRES_ESTADO[valor] if valor is not None and 0 <= valor < 5 else str(valor)


class Receptor:
    def __init__(self):
        self.paquetes = {}
        self.estado = None
        self.evento = asyncio.Event()
        self.duplicados = 0
        self.malformados = 0
        self.ultimo = time.monotonic()

    def nueva_toma(self):
        self.paquetes.clear()
        self.estado = None
        self.duplicados = self.malformados = 0
        self.evento.clear()
        self.ultimo = time.monotonic()

    def on_estado(self, _caracteristica, datos):
        if datos:
            self.estado = int(datos[0])

    def on_datos(self, _caracteristica, datos):
        if len(datos) != PAYLOAD + 2:
            self.malformados += 1
            return
        seq = int.from_bytes(datos[:2], "little")
        if not 0 <= seq < N_PAQUETES:
            self.malformados += 1
            return
        if seq in self.paquetes:
            self.duplicados += 1
        else:
            self.paquetes[seq] = bytes(datos[2:])
        self.ultimo = time.monotonic()
        self.evento.set()


class Sesion:
    def __init__(self, reconexion_timeout):
        self.rx = Receptor()
        self.client = None
        self.reconexion_timeout = reconexion_timeout
        self.cierre_voluntario = False

    def _desconectado(self, _cliente):
        if not self.cierre_voluntario:
            print("  [BLE] Enlace perdido. La placa debe conservar la captura en RAM.")

    async def cerrar(self):
        actual = self.client
        self.client = None
        if actual is not None:
            self.cierre_voluntario = True
            try:
                await actual.disconnect()
            except (BleakError, OSError, asyncio.TimeoutError):
                pass
            finally:
                self.cierre_voluntario = False

    async def conectar(self, timeout=None):
        if self.client is not None and self.client.is_connected:
            # BlueZ puede conservar "conectado" mientras ya perdió el cache
            # de servicios GATT. Probar una lectura ANTES de reutilizar la sesión.
            try:
                Meta.desde_bytes(await self.client.read_gatt_char(UUID_META))
                return
            except FirmwareIncompatible:
                raise
            except (BleakError, OSError, asyncio.TimeoutError):
                print("  [BLE] Sesión GATT antigua inválida; abriendo otra conexión...")
        await self.cerrar()
        timeout = self.reconexion_timeout if timeout is None else timeout
        limite = time.monotonic() + timeout
        intento = 0
        while time.monotonic() < limite:
            intento += 1
            restante = limite - time.monotonic()
            print(f"  [BLE] Buscando '{NOMBRE}' (intento {intento})...")
            try:
                dispositivo = await BleakScanner.find_device_by_name(
                    NOMBRE, timeout=min(9.0, max(1.0, restante))
                )
                if dispositivo is None:
                    await asyncio.sleep(1)
                    continue
                nuevo = BleakClient(
                    dispositivo, timeout=20, disconnected_callback=self._desconectado
                )
                try:
                    await nuevo.connect()
                    if not nuevo.is_connected:
                        raise ConexionPerdida("Conexión no establecida")
                    await nuevo.start_notify(UUID_ESTADO, self.rx.on_estado)
                    await nuevo.start_notify(UUID_DATOS, self.rx.on_datos)
                    # Obliga a descubrir servicios en una sesion GATT NUEVA.
                    datos = await nuevo.read_gatt_char(UUID_META)
                    Meta.desde_bytes(datos)
                    self.rx.estado = None
                    self.client = nuevo
                    print("  [BLE] Conectado y servicios GATT descubiertos.")
                    return
                except Exception:
                    try:
                        await nuevo.disconnect()
                    except Exception:
                        pass
                    raise
            except FirmwareIncompatible:
                raise
            except (BleakError, OSError, ConnectionError, asyncio.TimeoutError) as exc:
                print(f"  [BLE] Reintento de conexión: {exc}")
            await asyncio.sleep(1.5)
        raise ConexionPerdida(
            f"No fue posible recuperar BLE en {timeout:.0f} s. "
            "Si la placa sigue encendida, vuelve a ejecutar Python y recupera la toma pendiente."
        )

    async def _operacion(self, accion):
        if self.client is None or not self.client.is_connected:
            raise ConexionPerdida("Bluetooth desconectado")
        try:
            return await accion(self.client)
        except (BleakError, OSError, asyncio.TimeoutError, ConnectionError) as exc:
            raise ConexionPerdida(f"La sesión GATT dejó de ser válida: {exc}") from exc

    async def estado(self):
        datos = await self._operacion(lambda c: c.read_gatt_char(UUID_ESTADO))
        if len(datos) != 1:
            raise RuntimeError(f"Estado GATT inválido: {bytes(datos)!r}")
        self.rx.estado = int(datos[0])
        return self.rx.estado

    async def meta(self):
        datos = await self._operacion(lambda c: c.read_gatt_char(UUID_META))
        return Meta.desde_bytes(datos)

    async def resultado(self):
        async def leer(cliente):
            if not cliente.services.get_characteristic(UUID_RESULTADO):
                raise FirmwareIncompatible("Carga el sketch actualizado para habilitar --en-vivo.")
            return await cliente.read_gatt_char(UUID_RESULTADO)

        return ResultadoVivo.desde_bytes(await self._operacion(leer))

    async def historial(self, *, traza=False):
        uuid = UUID_TRAZA if traza else UUID_HISTORIAL

        async def leer(cliente):
            if not cliente.services.get_characteristic(uuid):
                if traza:
                    raise FirmwareIncompatible("Carga el sketch actualizado para usar --diagnostico.")
                raise FirmwareIncompatible("Carga el sketch actualizado con historial de predicciones.")
            return await cliente.read_gatt_char(uuid)

        paquete = bytes(await self._operacion(leer))
        formato_resultado(paquete)
        return paquete

    async def estado_carga(self, requerida=True):
        async def leer(cliente):
            if not cliente.services.get_characteristic(UUID_ESTADO_CARGA):
                if requerida:
                    raise FirmwareIncompatible("Carga el sketch actualizado para reproducir un CSV.")
                return None
            return await cliente.read_gatt_char(UUID_ESTADO_CARGA)

        datos = await self._operacion(leer)
        return None if datos is None else EstadoCarga.desde_bytes(datos)

    async def enviar_carga(self, bloque):
        await self._operacion(lambda cliente: cliente.write_gatt_char(UUID_CARGA, bloque, response=True))

    async def crc(self):
        datos = await self._operacion(lambda c: c.read_gatt_char(UUID_CRC))
        if len(datos) != 4:
            raise RuntimeError("CRC32 inválido; verifica que instalaste el firmware v3")
        return int.from_bytes(datos, "little")

    async def comando(self, codigo, numero=None):
        contenido = bytes([codigo]) if numero is None else struct.pack("<BH", codigo, numero)
        await self._operacion(
            lambda c: c.write_gatt_char(UUID_CONTROL, contenido, response=True)
        )

    async def estado_reconectando(self):
        for _ in range(3):
            await self.conectar()
            try:
                return await self.estado()
            except ConexionPerdida:
                await self.cerrar()
        raise ConexionPerdida("No se logró recuperar una sesión GATT válida")


async def iniciar_toma(sesion, codigo=CMD_START, numero=None):
    await sesion.conectar()
    estado = await sesion.estado()
    meta_anterior = await sesion.meta()
    if estado not in (REPOSO, LISTO):
        raise RuntimeError(f"No se puede iniciar una toma en {nombre_estado(estado)}")
    sesion.rx.nueva_toma()
    # Referencia temporal aproximada del instante en que se envío START.
    # El Arduino controla la cuenta atrás real de forma independiente.
    instante_orden = None

    for intento in range(3):
        try:
            # Puede existir una ventana de tiempo entre la respuesta BLE y
            # el procesamiento de START en el loop del microcontrolador.
            if intento > 0:
                await sesion.conectar()
            actual = await sesion.meta()
            if actual.id_toma != meta_anterior.id_toma:
                return actual.id_toma, (instante_orden or time.monotonic())
            instante_orden = time.monotonic()
            await sesion.comando(codigo, numero)
            for _ in range(20):
                await asyncio.sleep(0.15)
                actual = await sesion.meta()
                if actual.id_toma != meta_anterior.id_toma:
                    return actual.id_toma, instante_orden
        except ConexionPerdida:
            print("  [BLE] Se interrumpió START; verificando si la placa ya comenzó...")
            await sesion.cerrar()
            await sesion.conectar()
            actual = await sesion.meta()
            if actual.id_toma != meta_anterior.id_toma:
                return actual.id_toma, (instante_orden or time.monotonic())
    raise RuntimeError("El Arduino no confirmó START. La toma no se considerará iniciada.")


async def mostrar_contadores(inicio_cuenta: float):
    """Muestra 3..2..1 y 01/30..30/30, sincronizado aproximadamente con START.

    Usa el reloj monotónico para evitar deriva por el tiempo de imprimir, dormir,
    o desconectar BLE. No confirma la adquisición: la placa lo hace con META/ESTADO.
    """
    print("  Preparación (cuenta atrás del Arduino, aprox.):", flush=True)
    for restante in range(CUENTA_ATRAS_S, 0, -1):
        instante = inicio_cuenta + (CUENTA_ATRAS_S - restante)
        demora = instante - time.monotonic()
        if demora > 0:
            await asyncio.sleep(demora)
        # No mostrar segundos obsoletos si el inicio/desconexión BLE tardó.
        if time.monotonic() - instante < 0.9:
            print(f"    {restante}...", flush=True)

    inicio_grabacion = inicio_cuenta + CUENTA_ATRAS_S
    demora = inicio_grabacion - time.monotonic()
    if demora > 0:
        await asyncio.sleep(demora)
    print(f"  ¡GRABANDO! ({DURACION_S} s). La placa almacena en RAM.", flush=True)

    for segundo in range(1, DURACION_S + 1):
        instante = inicio_grabacion + segundo
        demora = instante - time.monotonic()
        if demora > 0:
            await asyncio.sleep(demora)
        # Se imprimen los segundos de consola; los datos reales se validan luego.
        print(f"  Grabación: {segundo:02d}/{DURACION_S:02d} s", flush=True)

    # Margen para que el Arduino termine CRC32 y publique LISTO, incluso con
    # un pequeño desfase del reloj local respecto a la confirmación de START.
    fin_estimado = inicio_grabacion + DURACION_S
    demora = fin_estimado + 1.5 - time.monotonic()
    if demora > 0:
        await asyncio.sleep(demora)


async def esperar_toma_lista(sesion, id_esperado, timeout=75):
    limite = time.monotonic() + timeout
    ultimo_estado = None
    while time.monotonic() < limite:
        try:
            estado = await sesion.estado_reconectando()
            meta = await sesion.meta()
        except ConexionPerdida:
            await sesion.cerrar()
            await sesion.conectar()
            continue
        if meta.id_toma != id_esperado:
            raise RuntimeError(
                f"La placa reinició o cambió de toma (esperada #{id_esperado}, actual #{meta.id_toma})."
            )
        if estado != ultimo_estado:
            print(f"  Estado Arduino: {nombre_estado(estado)}")
            ultimo_estado = estado
        if estado == ENVIANDO and meta.muestras == N_MUESTRAS:
            # Puede quedar un envío de una sesión interrumpida.
            await detener_envio_si_necesario(sesion)
            estado = LISTO
        if estado == LISTO and meta.muestras == N_MUESTRAS:
            print(
                f"  Grabación lista: {meta.muestras} muestras, "
                f"huecos={meta.huecos}, duración={meta.duracion_ms} ms"
            )
            return meta
        if estado == REPOSO:
            raise RuntimeError("El Arduino regresó a REPOSO: posible reinicio o toma inexistente")
        await asyncio.sleep(1)
    raise TimeoutError(
        "La toma sigue sin estar LISTO. "
        "El buffer podrá recuperarse si la placa completa la captura y permanece encendida."
    )


async def esperar_envio(sesion, limite_s=100):
    inicio = time.monotonic()
    ultimo_reporte = inicio
    ultimo_estado = inicio
    while time.monotonic() - inicio < limite_s:
        if len(sesion.rx.paquetes) == N_PAQUETES:
            return
        if sesion.client is None or not sesion.client.is_connected:
            raise ConexionPerdida("Desconexión durante la transferencia")
        ahora = time.monotonic()
        if sesion.rx.estado == LISTO:
            return
        if ahora - ultimo_estado > 2:
            actual = await sesion.estado()
            ultimo_estado = time.monotonic()
            if actual == LISTO:
                return
        if ahora - ultimo_reporte > 5:
            recibidos = len(sesion.rx.paquetes)
            print(f"  Paquetes: {recibidos}/{N_PAQUETES} ({100*recibidos/N_PAQUETES:.1f}%)")
            ultimo_reporte = ahora
        if ahora - sesion.rx.ultimo > 18:
            print("  [BLE] No llegan paquetes; se intentará reanudar el envío.")
            return
        await asyncio.sleep(0.1)
    print("  [BLE] Descarga demoró demasiado; se intentará reanudar.")


async def detener_envio_si_necesario(sesion):
    estado = await sesion.estado()
    if estado == ENVIANDO:
        await sesion.comando(CMD_ABORT)
        for _ in range(30):
            await asyncio.sleep(0.1)
            estado = await sesion.estado()
            if estado == LISTO:
                break
    if estado != LISTO:
        raise RuntimeError(f"El Nano no está listo para descargar: {nombre_estado(estado)}")


async def recuperar_individuales(sesion, faltantes):
    for indice, seq in enumerate(faltantes, 1):
        if seq in sesion.rx.paquetes:
            continue
        for _ in range(4):
            sesion.rx.evento.clear()
            await sesion.comando(CMD_RESEND, seq)
            if seq in sesion.rx.paquetes:
                break
            try:
                await asyncio.wait_for(sesion.rx.evento.wait(), 1.5)
            except asyncio.TimeoutError:
                pass
            if seq in sesion.rx.paquetes:
                break
        if seq not in sesion.rx.paquetes:
            raise RuntimeError(f"No se recibió el paquete {seq} tras cuatro intentos")
        if indice % 25 == 0 or indice == len(faltantes):
            print(f"  Paquetes recuperados: {indice}/{len(faltantes)}")


async def descargar(sesion, id_esperado):
    """Descarga con reanudación por desconexion y recuperacion de faltantes."""
    crc_esperado = None
    inicio = time.monotonic()
    for intento in range(1, 6):
        try:
            await sesion.conectar()
            meta = await sesion.meta()
            if meta.id_toma != id_esperado or meta.muestras != N_MUESTRAS:
                raise RuntimeError("El Arduino ya no tiene la toma esperada en RAM")
            crc_esperado = await sesion.crc()
            await detener_envio_si_necesario(sesion)
            faltantes = [seq for seq in range(N_PAQUETES) if seq not in sesion.rx.paquetes]
            if not faltantes:
                break
            desde = faltantes[0]
            print(f"  Descarga intento {intento}: desde paquete {desde}")
            sesion.rx.estado = None
            sesion.rx.ultimo = time.monotonic()
            await sesion.comando(CMD_SEND, desde)
            await esperar_envio(sesion)
            await detener_envio_si_necesario(sesion)
            await asyncio.sleep(0.5)
            faltantes = [seq for seq in range(N_PAQUETES) if seq not in sesion.rx.paquetes]
            print(f"  Recibidos: {N_PAQUETES-len(faltantes)}/{N_PAQUETES}")
            if not faltantes:
                break
            if len(faltantes) <= 250:
                print(f"  Recuperando {len(faltantes)} paquetes faltantes...")
                await recuperar_individuales(sesion, faltantes)
                break
        except ConexionPerdida as exc:
            print(f"  [BLE] {exc}. Reconectando sin borrar los datos recibidos...")
            await sesion.cerrar()
            # En el Nano, la perdida de enlace termina el envio, NO la toma.
            continue
        except RuntimeError as exc:
            # Una retransmision puntual puede fallar; permitir un flujo nuevo.
            if "paquete" in str(exc).lower():
                print(f"  {exc}; reintentando descarga completa desde primer faltante...")
                continue
            raise

    if len(sesion.rx.paquetes) != N_PAQUETES:
        raise RuntimeError(
            f"Descarga incompleta ({len(sesion.rx.paquetes)}/{N_PAQUETES}). "
            "La toma sigue en RAM: vuelve a ejecutar y elige recuperar la pendiente."
        )
    datos = b"".join(sesion.rx.paquetes[s] for s in range(N_PAQUETES))
    if len(datos) != N_BYTES:
        raise RuntimeError(f"Tamaño incorrecto: {len(datos)} frente a {N_BYTES} bytes")
    real = zlib.crc32(datos) & 0xFFFFFFFF
    if real != crc_esperado:
        raise RuntimeError(
            f"CRC32 incorrecto: Arduino={crc_esperado:08X}, Python={real:08X}. "
            "No se guardaron datos corruptos."
        )
    print(
        f"  OK: {N_PAQUETES} paquetes, CRC32={real:08X}, "
        f"duplicados={sesion.rx.duplicados}, malformados={sesion.rx.malformados}, "
        f"tiempo={time.monotonic()-inicio:.1f} s"
    )
    return datos, meta, real


def siguiente_indice(carpeta, persona, actividad):
    indices = []
    for directorio in (carpeta, carpeta / "revisar"):
        for archivo in directorio.glob(f"{persona}_{actividad}_*.csv"):
            try:
                indices.append(int(archivo.stem.rsplit("_", 1)[1]))
            except ValueError:
                pass
    return max(indices, default=0) + 1


def guardar(datos, meta, crc, carpeta, persona, actividad, max_huecos):
    if len(datos) != N_BYTES:
        raise RuntimeError("No se guarda: longitud de datos incorrecta")
    revisar = meta.huecos > max_huecos
    destino = carpeta / "revisar" if revisar else carpeta
    destino.mkdir(parents=True, exist_ok=True)
    indice = siguiente_indice(carpeta, persona, actividad)
    ruta = destino / f"{persona}_{actividad}_{indice:03d}.csv"

    valores = np.frombuffer(datos, dtype="<i2").reshape(N_MUESTRAS, N_CANALES).astype(np.float64)
    valores[:, :3] /= ESC_ACEL
    valores[:, 3:] /= ESC_GIRO
    eje_t = np.arange(N_MUESTRAS) / FS_HZ
    tabla = np.column_stack((eje_t, valores))
    np.savetxt(
        ruta, tabla, delimiter=",", comments="",
        header="t_s,ax_g,ay_g,az_g,gx_dps,gy_dps,gz_dps",
        fmt=["%.2f"] + ["%.3f"] * 3 + ["%.1f"] * 3,
    )
    informe = {
        "captura_utc": datetime.now(timezone.utc).isoformat(),
        "persona": persona, "actividad": actividad,
        "fs_hz": FS_HZ, "numero_muestras": N_MUESTRAS,
        "crc32": f"{crc:08X}", "calidad_revisar": revisar,
        "max_huecos_permitidos": max_huecos,
        "adquisicion": asdict(meta),
    }
    ruta.with_suffix(".json").write_text(json.dumps(informe, indent=2, ensure_ascii=False), encoding="utf-8")
    norma = float(np.linalg.norm(valores[:, :3], axis=1).mean())
    print(f"  CSV guardado: {ruta} | aceleración media={norma:.2f} g")
    if revisar:
        print(
            f"  ATENCIÓN: {meta.huecos} muestras repetidas por retrasos. "
            "Archivo separado en 'revisar/' para NO mezclarlo con tomas limpias."
        )
    print(
        "  Calidad IMU: "
        f"huecos={meta.huecos}/{N_MUESTRAS} ({100*meta.huecos/N_MUESTRAS:.2f}%), "
        f"aceleración reutilizada={meta.acel_reutilizada}/{N_MUESTRAS} "
        f"({100*meta.acel_reutilizada/N_MUESTRAS:.2f}%), "
        f"giroscopio reutilizado={meta.giro_reutilizado}/{N_MUESTRAS} "
        f"({100*meta.giro_reutilizado/N_MUESTRAS:.2f}%)"
    )
    print(
        f"  Temporización IMU: duración={meta.duracion_ms} ms, "
        f"desplazamiento máximo en ranura={meta.retraso_max_us} µs."
    )
    return ruta


async def recuperar_pendiente(sesion, args, carpeta):
    await sesion.conectar(timeout=60)
    meta = await sesion.meta()
    estado = await sesion.estado()
    if meta.id_toma == 0 or estado == REPOSO:
        return False
    carga = await sesion.estado_carga(requerida=False)
    if carga is not None and carga.toma_reproducida == meta.id_toma:
        return False
    if estado in (CUENTA_ATRAS, GRABANDO):
        print(f"  Se detectó una grabación #{meta.id_toma} todavía en curso.")
        await esperar_toma_lista(sesion, meta.id_toma, timeout=60)
        estado = LISTO
    if estado == ENVIANDO:
        await detener_envio_si_necesario(sesion)
        estado = LISTO
    if estado != LISTO:
        return False

    decision = await asyncio.to_thread(
        input,
        f"  Hay una toma #{meta.id_toma} pendiente en RAM. "
        f"¿Descargarla como {args.persona}/{args.actividad}? [s/N]: ",
    )
    if decision.strip().lower() not in ("s", "si", "sí"):
        print("  Se dejará pendiente hasta que inicies otra toma o reinicies la placa.")
        return False
    sesion.rx.nueva_toma()
    datos, metadata, crc = await descargar(sesion, meta.id_toma)
    guardar(datos, metadata, crc, carpeta, args.persona, args.actividad, args.max_huecos)
    return True


def mostrar_resultado(resultado, resumen=False):
    inicio = (resultado.ventana - 1) * VENTANA_S
    intervalo = f"[{inicio:04.1f}–{inicio + VENTANA_S:04.1f} s]"
    if resultado.estado == CALIBRANDO:
        if resultado.ventana == 0:
            print("  Al terminar la cuenta atrás, camina en plano durante 5 s para calibrar el signo.", flush=True)
        else:
            print(f"  {intervalo} Calibrando la polaridad.", flush=True)
    elif resultado.estado == CALIBRADO:
        mensaje = f"Polaridad calibrada ({resultado.signo:+d})."
        if resumen:
            print(f"  {intervalo} {mensaje}", flush=True)
        else:
            print(f"  {mensaje} Ya puedes cambiar de actividad.", flush=True)
    elif resultado.estado == PREPARANDO:
        print(f"  Preparando toma en vivo, signo {resultado.signo:+d}.", flush=True)
    elif resultado.estado == SIN_ZANCADAS:
        print(f"  {intervalo} Sin zancadas completas.", flush=True)
    elif resultado.estado == PREDICCION:
        nombre = CLASES_VIVO[resultado.clase]
        probabilidad = resultado.probabilidades[resultado.clase] / 100
        linea = f"  {intervalo} {nombre} | {probabilidad:.1f} % | {resultado.zancadas} zancadas"
        if resultado.inferencia_us is not None:
            linea += f" | inferencia {resultado.inferencia_us / 1000:.3f} ms"
        print(linea, flush=True)
    elif resultado.estado == ERROR_MODELO:
        if resultado.ventana == 0:
            raise RuntimeError("El Arduino no pudo inicializar el modelo. Revisa su monitor serie.")
        print(f"  {intervalo} Falló la inferencia.", flush=True)


async def seguir_toma_vivo(sesion, id_toma):
    ultima_ventana = -1
    limite = time.monotonic() + CUENTA_ATRAS_S + DURACION_S + sesion.reconexion_timeout + 10
    while time.monotonic() < limite:
        try:
            estado = await sesion.estado()
            resultado = await sesion.resultado()
        except ConexionPerdida:
            print("  [BLE] Reconectando para leer el último resultado de la misma toma...", flush=True)
            await sesion.cerrar()
            await sesion.conectar()
            continue

        if resultado.id_toma != id_toma or estado == REPOSO or resultado.estado == SIN_TOMA_VIVA:
            raise RuntimeError("La placa se reinició o cambió de toma durante la demostración.")
        if resultado.ventana > ultima_ventana:
            if ultima_ventana >= 0 and resultado.ventana > ultima_ventana + 1:
                print("  [BLE] La vista en vivo se reanuda. Las ventanas omitidas se leerán al final.", flush=True)
            mostrar_resultado(resultado)
            ultima_ventana = resultado.ventana
        if estado == LISTO:
            return
        await asyncio.sleep(0.3)
    raise TimeoutError("El Arduino no confirmó el final de la toma en vivo.")


async def pedir_ventana_historial(sesion, id_toma, ventana, *, traza=False):
    for _ in range(4):
        try:
            await sesion.conectar()
            if (await sesion.meta()).id_toma != id_toma:
                raise RuntimeError("El Arduino dejó de tener la toma esperada en RAM.")
            await sesion.comando(CMD_TRAZA if traza else CMD_HISTORIAL, ventana)
            for _ in range(6):
                paquete = await sesion.historial(traza=traza)
                _, toma, indice = PREFIJO_HISTORIAL.unpack_from(paquete)
                if toma != id_toma:
                    raise RuntimeError("El historial pertenece a otra toma.")
                if indice == ventana:
                    return paquete
                # El Arduino puede tardar un ciclo en publicar la respuesta.
                await asyncio.sleep(0.08)
        except ConexionPerdida:
            print(f"  [BLE] Reconectando para recuperar el índice {ventana} del historial...", flush=True)
            await sesion.cerrar()
    recuperar = "--reproducir-csv … --diagnostico" if traza else "--recuperar-vivo"
    raise RuntimeError(f"No se recibió el índice {ventana}. Vuelve a ejecutar con {recuperar}.")


async def descargar_paquetes_historial(sesion, id_toma, *, traza=False):
    esperados = N_VENTANAS * 2 if traza else N_VENTANAS
    nombre = "diagnóstico" if traza else "historial"
    for intento in range(2):
        resumen = await pedir_ventana_historial(sesion, id_toma, 0, traza=traza)
        version, _, _, cantidad, crc_esperado = FORMATO_RESUMEN.unpack_from(resumen)
        if cantidad != esperados:
            raise RuntimeError(f"El Arduino conserva {cantidad}/{esperados} paquetes del {nombre}.")
        paquetes = [
            await pedir_ventana_historial(sesion, id_toma, ventana, traza=traza)
            for ventana in range(1, cantidad + 1)
        ]
        crc = zlib.crc32(b"".join(paquetes)) & 0xFFFFFFFF
        if crc == crc_esperado:
            return paquetes, version, crc
        if intento == 0:
            print(f"  [BLE] El CRC32 del {nombre} no coincide. Repitiendo la descarga.")
    if traza:
        raise RuntimeError("CRC32 incorrecto en el diagnóstico. Repite la reproducción del CSV.")
    raise RuntimeError("CRC32 incorrecto en el historial. Vuelve a ejecutar con --recuperar-vivo.")


async def descargar_historial(sesion, id_toma):
    print(f"  Recuperando las predicciones de la toma #{id_toma}...")
    paquetes, version, crc = await descargar_paquetes_historial(sesion, id_toma)
    resultados = [ResultadoVivo.desde_bytes(paquete) for paquete in paquetes]
    print(f"\n  Historial completo: {len(resultados)} ventanas en orden, CRC32={crc:08X}")
    for resultado in resultados:
        mostrar_resultado(resultado, resumen=True)
    tiempos = [r.inferencia_us for r in resultados if r.inferencia_us is not None]
    if tiempos:
        total_us = sum(tiempos)
        promedio_ms = round(total_us / len(tiempos)) / 1000
        print(
            f"  Inferencia promedio {promedio_ms:.3f} ms | "
            f"total {total_us / 1000:.3f} ms | {len(tiempos)} ventanas",
            flush=True,
        )
    elif version == 1:
        print("  Carga el firmware actualizado para medir el tiempo de inferencia.", flush=True)
    else:
        print("  Inferencia promedio sin ventanas clasificadas.", flush=True)
    return resultados


async def descargar_traza(sesion, id_toma):
    paquetes, version, crc = await descargar_paquetes_historial(sesion, id_toma, traza=True)
    if version != VERSION_RESULTADO or any(len(p) != FORMATO_RESULTADO.size for p in paquetes):
        raise FirmwareIncompatible("Formato de diagnóstico desconocido.")
    print(f"\n  Diagnóstico completo: {len(paquetes)} paquetes, CRC32={crc:08X}.")
    return paquetes


async def esperar_enlace_csv(sesion):
    while True:
        try:
            await sesion.conectar()
            return
        except ConexionPerdida:
            print("  [BLE] Sigo esperando al Nano para continuar con el CSV (Ctrl+C para cancelar).", flush=True)
            await asyncio.sleep(1)


async def esperar_carga(sesion, crc, condicion):
    for _ in range(12):
        carga = await sesion.estado_carga()
        if carga.crc == crc and condicion(carga):
            return carga
        await asyncio.sleep(0.08)
    raise TimeoutError("La placa no confirmó el bloque del CSV.")


async def cargar_giro(sesion, giro):
    datos = giro.tobytes()
    crc = zlib.crc32(datos) & 0xFFFFFFFF
    fallos_crc = 0
    fallos_confirmacion = 0
    while True:
        try:
            await esperar_enlace_csv(sesion)
            if await sesion.estado() not in (REPOSO, LISTO):
                raise RuntimeError("Espera a que el Arduino termine la toma o descarga actual.")
            carga = await sesion.estado_carga()
            if carga.crc != crc or carga.estado in (CARGA_VACIA, CARGA_CRC_ERRONEO):
                await sesion.enviar_carga(struct.pack("<BI", INICIAR_CARGA, crc))
                carga = await esperar_carga(sesion, crc, lambda c: c.estado == CARGA_EN_CURSO)

            if carga.estado == CARGA_EN_CURSO:
                print(f"  Cargando CSV desde la muestra {carga.muestras}/{N_MUESTRAS}...", flush=True)
            while carga.estado == CARGA_EN_CURSO:
                inicio = carga.muestras
                fin = min(inicio + MUESTRAS_POR_BLOQUE, N_MUESTRAS)
                bloque = struct.pack("<BH", CARGAR_MUESTRAS, inicio) + datos[inicio * 2:fin * 2]
                await sesion.enviar_carga(bloque)
                carga = await esperar_carga(sesion, crc, lambda c: c.muestras == fin)
                fallos_confirmacion = 0
                if fin % 600 == 0:
                    print(f"  Arduino confirmó {fin}/{N_MUESTRAS} muestras.", flush=True)

            if carga.completa(crc):
                print(f"  CSV completo en la placa, CRC32={crc:08X}.", flush=True)
                return
            fallos_crc += 1
            if fallos_crc == 2:
                raise RuntimeError("La placa rechazó el CRC32 del CSV tras repetir la carga.")
            print("  [BLE] CRC32 incorrecto; repitiendo la carga.", flush=True)
        except ConexionPerdida as exc:
            fallos_confirmacion = 0
            print(f"  [BLE] {exc} Esperando la reconexión para continuar la carga.", flush=True)
            await sesion.cerrar()
        except TimeoutError:
            fallos_confirmacion += 1
            if fallos_confirmacion == 6:
                raise RuntimeError("La placa no confirmó el bloque del CSV. Repite el comando para continuar.")
            print("  [BLE] Reabriendo el enlace para comprobar qué muestras conserva la placa.", flush=True)
            await sesion.cerrar()


async def confirmar_reproduccion(sesion, toma, crc):
    for _ in range(20):
        carga = await sesion.estado_carga()
        if not carga.completa(crc):
            return False
        if carga.toma_reproducida == toma and (await sesion.meta()).id_toma == toma:
            return True
        await asyncio.sleep(0.15)
    return False


async def iniciar_reproduccion(sesion, giro, polaridad, *, diagnostico=False):
    crc = zlib.crc32(giro.tobytes()) & 0xFFFFFFFF
    toma_esperada = None
    sin_confirmacion = 0
    while True:
        try:
            await esperar_enlace_csv(sesion)
            if diagnostico:
                await sesion.historial(traza=True)
            if toma_esperada is not None:
                # El Nano puede haber recibido START justo antes de perder BLE.
                if await confirmar_reproduccion(sesion, toma_esperada, crc):
                    return toma_esperada
                toma_esperada = None
                sin_confirmacion += 1
                if sin_confirmacion == 3:
                    raise RuntimeError("El Arduino no confirmó el inicio de la reproducción.")

            await cargar_giro(sesion, giro)
            meta = await sesion.meta()
            # Revalidar en la sesión que va a enviar START. Un reinicio puede borrar la RAM.
            if not (await sesion.estado_carga()).completa(crc):
                continue
            sesion.rx.nueva_toma()
            toma_esperada = (meta.id_toma + 1) & 0xFFFFFFFF
            await sesion.comando(CMD_REPRODUCIR, polaridad)
        except ConexionPerdida:
            print("  [BLE] Esperando la reconexión para verificar la carga y el inicio.", flush=True)
            await sesion.cerrar()


async def completar_toma_vivo(sesion, args, toma):
    await seguir_toma_vivo(sesion, toma)
    resultados = await descargar_historial(sesion, toma)
    if args.persona:
        carga = await sesion.estado_carga(requerida=False)
        if carga is not None and carga.toma_reproducida == toma:
            print("  La señal cruda de esta toma es el CSV de origen.")
            return resultados
        datos, meta, crc = await descargar(sesion, toma)
        guardar(datos, meta, crc, Path(args.salida), args.persona, args.actividad, args.max_huecos)
    return resultados


async def reproducir_csv(args):
    giro = leer_giro_csv(args.reproducir_csv, args.eje)
    signos = {"auto": 0, "1": 1, "-1": 2}
    polaridad = signos[args.signo]
    if args.referencia:
        referencia = leer_giro_csv(args.referencia, args.eje)
        p01, p99 = np.quantile(referencia, [0.01, 0.99])
        polaridad = 1 if p99 >= -p01 else 2
        print(f"  Polaridad de la referencia de caminata: {'+1' if polaridad == 1 else '-1'}.")
    elif polaridad == 0:
        print("  Los primeros 5 s del CSV se usarán como referencia de caminata en plano.")

    diagnostico = None
    if args.diagnostico:
        try:
            from DiagnosticoMLP import DiagnosticoMLP
        except ImportError as exc:
            raise RuntimeError(f"Para usar --diagnostico, activa el entorno de entrenamiento: {exc}") from exc

        diagnostico = DiagnosticoMLP()
    sesion = Sesion(reconexion_timeout=args.reconexion_timeout)
    try:
        for _ in range(args.tomas):
            toma = await iniciar_reproduccion(sesion, giro, polaridad, diagnostico=args.diagnostico)
            print(f"  Reproducción de {args.reproducir_csv.name} en la toma #{toma} a {FS_HZ} Hz.", flush=True)
            resultados = await completar_toma_vivo(sesion, args, toma)
            if diagnostico:
                paquetes = await descargar_traza(sesion, toma)
                diagnostico.comparar(giro / ESC_GIRO, polaridad, resultados, paquetes)
    finally:
        await sesion.cerrar()


async def demostrar(args):
    sesion = Sesion(reconexion_timeout=args.reconexion_timeout)
    eje = "xyz".index(args.eje)
    polaridad = {"auto": 0, "1": 1, "-1": 2}[args.signo]
    try:
        await sesion.conectar(timeout=60)
        await sesion.historial()  # Verifica compatibilidad antes de iniciar una toma.
        if args.recuperar_vivo:
            estado = await sesion.estado()
            resultado = await sesion.resultado()
            if estado == REPOSO or resultado.estado == SIN_TOMA_VIVA:
                raise RuntimeError("La placa no tiene una toma en vivo para recuperar.")
            if estado == ENVIANDO:
                await detener_envio_si_necesario(sesion)
            await completar_toma_vivo(sesion, args, resultado.id_toma)
            return

        for _ in range(args.tomas):
            toma, _ = await iniciar_toma(sesion, CMD_VIVO, eje | (polaridad << 8))
            print(f"  Toma en vivo #{toma}. Cuenta atrás de {CUENTA_ATRAS_S} s.")
            await completar_toma_vivo(sesion, args, toma)
    finally:
        await sesion.cerrar()


async def main(args):
    if args.reproducir_csv:
        await reproducir_csv(args)
        return
    if args.en_vivo or args.recuperar_vivo:
        await demostrar(args)
        return
    carpeta = Path(args.salida)
    carpeta.mkdir(parents=True, exist_ok=True)
    sesion = Sesion(reconexion_timeout=args.reconexion_timeout)
    realizadas = 0
    try:
        print("Iniciando HAR-Nano BLE v3...")
        await sesion.conectar(timeout=60)
        if await recuperar_pendiente(sesion, args, carpeta):
            realizadas += 1
        while realizadas < args.tomas:
            respuesta = await asyncio.to_thread(
                input,
                f"\nToma {realizadas+1}/{args.tomas} de '{args.actividad}' "
                f"({args.persona}). Enter para empezar, q para salir: ",
            )
            if respuesta.strip().lower() == "q":
                break
            try:
                await sesion.conectar()
                estado = await sesion.estado()
                if estado not in (REPOSO, LISTO):
                    print(f"  La placa sigue en {nombre_estado(estado)}; esperando a que termine...")
                    await esperar_toma_lista(sesion, (await sesion.meta()).id_toma, timeout=60)
                    print("  Puedes recuperar esa toma reiniciando Python.")
                    continue
                id_toma, inicio_cuenta = await iniciar_toma(sesion)
                print(f"  START confirmado para toma #{id_toma}.")
                # Iniciar el contador en paralelo para no perder segundos
                # mientras se cierra la conexión BLE tras confirmar START.
                contador = asyncio.create_task(mostrar_contadores(inicio_cuenta))
                await sesion.cerrar()
                print("  [BLE] Desconectado intencionalmente durante la adquisición.")
                await contador
                print("  Cuenta terminada en consola. Reconectando para confirmar la toma...")
                await sesion.conectar()
                await esperar_toma_lista(sesion, id_toma, timeout=45)
                datos, meta, crc = await descargar(sesion, id_toma)
                guardar(datos, meta, crc, carpeta, args.persona, args.actividad, args.max_huecos)
                realizadas += 1
            except (RuntimeError, ConexionPerdida, TimeoutError) as exc:
                print(f"  ERROR: {exc}")
                print("  Si la placa está encendida, NO pulses RESET. Reejecuta para recuperar la toma pendiente.")
                await sesion.cerrar()
    finally:
        await sesion.cerrar()
    print(f"\nListo. Tomas guardadas durante esta ejecución: {realizadas}.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Adquisición HAR autónoma + reconexión BLE")
    p.add_argument("--persona")
    p.add_argument("--actividad", choices=ACTIVIDADES)
    modo = p.add_mutually_exclusive_group()
    modo.add_argument("--en-vivo", action="store_true", help="Mostrar predicciones y descargar su historial")
    modo.add_argument("--recuperar-vivo", action="store_true", help="Recuperar la toma en vivo que sigue en RAM")
    modo.add_argument("--reproducir-csv", type=Path, metavar="CSV", help="Cargar un CSV y reproducirlo en el Nano")
    p.add_argument("--diagnostico", action="store_true",
                   help="Con --reproducir-csv, comparar características y tensores int8 del Nano con la PC")
    p.add_argument("--referencia", type=Path, metavar="CSV", help="Caminata en plano del mismo montaje para fijar el signo del CSV")
    p.add_argument("--eje", choices=("x", "y", "z"), default="y",
                   help="Eje del giroscopio alineado con el eje mediolateral de la tibia")
    p.add_argument("--signo", choices=("auto", "1", "-1"), default="auto",
                   help="Calibrar con 5 s de marcha en plano o fijar una polaridad ya conocida")
    p.add_argument("--tomas", type=int, default=1)
    p.add_argument("--salida", default="datos")
    p.add_argument("--reconexion-timeout", type=float, default=240,
                   help="Segundos por búsqueda de la placa (240 por defecto); la carga CSV sigue esperando.")
    p.add_argument("--max-huecos", type=int, default=30,
                   help="Si se repiten más de N ranuras, guardar CSV en datos/revisar/ (30 por defecto)")
    argumentos = p.parse_args()
    vivo = argumentos.en_vivo or argumentos.recuperar_vivo
    if argumentos.diagnostico and not argumentos.reproducir_csv:
        p.error("--diagnostico requiere --reproducir-csv.")
    if argumentos.referencia and (not argumentos.reproducir_csv or argumentos.signo != "auto"):
        p.error("--referencia requiere --reproducir-csv y --signo auto.")
    if argumentos.reproducir_csv and (argumentos.persona or argumentos.actividad):
        p.error("--reproducir-csv usa un archivo existente; omite --persona y --actividad.")
    if not (vivo or argumentos.reproducir_csv) and not (argumentos.persona and argumentos.actividad):
        p.error("La adquisición requiere --persona y --actividad.")
    if vivo and bool(argumentos.persona) != bool(argumentos.actividad):
        p.error("Para descargar el crudo después de la demostración, indica --persona y --actividad.")
    if argumentos.tomas < 1 or argumentos.reconexion_timeout < 1 or argumentos.max_huecos < 0:
        p.error("--tomas>=1, --reconexion-timeout>=1 y --max-huecos>=0")
    try:
        asyncio.run(main(argumentos))
    except KeyboardInterrupt:
        print("\nInterrumpido. La RAM de la placa conserva la toma hasta que se reinicie.")
    except (RuntimeError, ConexionPerdida, TimeoutError) as exc:
        p.exit(1, f"ERROR: {exc}\n")
