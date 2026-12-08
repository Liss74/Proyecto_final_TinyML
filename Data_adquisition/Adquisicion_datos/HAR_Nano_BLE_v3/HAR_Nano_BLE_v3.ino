#include <ArduinoBLE.h>
#include <Arduino_LSM9DS1.h>
#include <math.h>
#include <string.h>
#include <algorithm>
#include "ModeloEnVivo.h"
#include "SalarianEnVivo.h"

// HAR-Nano BLE v3 | Nano 33 BLE Sense original (LSM9DS1)
// La adquisicion NO depende de que exista una conexion Bluetooth.
// ArduinoBLE controla el inicio y permite descargar mas tarde, incluso tras reconectar.
// IMPORTANTE: los datos viven en RAM; desconectar BLE no los borra,
// pero apagar o reiniciar la placa SI los borra.

constexpr uint16_t FS_HZ = 100;
constexpr uint32_t PERIODO_US = 1000000UL / FS_HZ;
constexpr uint16_t DURACION_S = 30;
constexpr uint16_t N_MUESTRAS = FS_HZ * DURACION_S;
constexpr uint8_t N_CANALES = 6;
constexpr uint32_t N_BYTES = (uint32_t)N_MUESTRAS * N_CANALES * sizeof(int16_t);
constexpr uint8_t PAYLOAD = 18;       // 2 bytes de secuencia + 18 datos = 20 por notificacion
constexpr uint16_t N_PAQUETES = N_BYTES / PAYLOAD;
constexpr uint32_t CUENTA_ATRAS_MS = 3000;
constexpr uint16_t PAUSA_PAQUETE_MS = 25;
constexpr uint8_t META_VERSION = 3;
constexpr uint8_t META_BYTES = 19;
constexpr uint32_t POLL_GRABACION_MS = 100;  // BLE es secundario durante la adquisicion

constexpr uint16_t MUESTRAS_CALIBRACION = 5 * FS_HZ;
constexpr uint8_t RESULTADO_VERSION = 2;
constexpr uint8_t RESULTADO_BYTES = 20; // cabe en el payload GATT de 20 bytes.
constexpr uint8_t CARGA_BYTES = 19; // operación, índice de muestra y hasta ocho int16.
constexpr uint8_t ESTADO_CARGA_BYTES = 12;
constexpr uint8_t INICIAR_CARGA = 1;
constexpr uint8_t CARGAR_MUESTRAS = 2;
constexpr uint8_t N_VENTANAS = N_MUESTRAS / SalarianEnVivo::MUESTRAS_VENTANA;
constexpr uint8_t N_PAQUETES_TRAZA = 2 * N_VENTANAS;
static_assert(N_MUESTRAS % SalarianEnVivo::MUESTRAS_VENTANA == 0,
              "La toma debe contener ventanas completas");
static_assert(FS_HZ == SalarianEnVivo::FS_HZ && N_MUESTRAS <= SalarianEnVivo::MAX_MUESTRAS,
              "El detector requiere 100 Hz y tomas de hasta 30 s");
static_assert(MUESTRAS_CALIBRACION % SalarianEnVivo::MUESTRAS_VENTANA == 0,
              "La calibración debe terminar al final de una ventana");

constexpr float ESC_ACEL = 1000.0f;   // g => mg
constexpr float ESC_GIRO = 10.0f;     // grados/s => decimas

static_assert(N_BYTES % PAYLOAD == 0, "El buffer debe dividirse en paquetes completos");
static_assert(N_PAQUETES < 65536UL, "Limite de secuencia excedido");

int16_t buffer[N_MUESTRAS][N_CANALES];

enum Estado : uint8_t {
  REPOSO = 0, CUENTA_ATRAS = 1, GRABANDO = 2, LISTO = 3, ENVIANDO = 4
};
Estado estado = REPOSO;

BLEService servicio("7a1c0001-5b6e-4c1d-9a3f-3f2b8c9d0001");
BLECharacteristic controlChar("7a1c0002-5b6e-4c1d-9a3f-3f2b8c9d0001", BLEWrite, 3);
BLEByteCharacteristic estadoChar("7a1c0003-5b6e-4c1d-9a3f-3f2b8c9d0001", BLERead | BLENotify);
BLECharacteristic datosChar("7a1c0004-5b6e-4c1d-9a3f-3f2b8c9d0001", BLENotify, 2 + PAYLOAD);
BLECharacteristic crcChar("7a1c0005-5b6e-4c1d-9a3f-3f2b8c9d0001", BLERead, 4);
BLECharacteristic metaChar("7a1c0006-5b6e-4c1d-9a3f-3f2b8c9d0001", BLERead, META_BYTES);

// Resultado actual, independiente de la descarga v3 y su CRC.
BLECharacteristic resultadoChar("7a1c0007-5b6e-4c1d-9a3f-3f2b8c9d0001", BLERead, RESULTADO_BYTES, true);
BLECharacteristic historialChar("7a1c0008-5b6e-4c1d-9a3f-3f2b8c9d0001", BLERead, RESULTADO_BYTES, true);
BLECharacteristic cargaChar("7a1c0009-5b6e-4c1d-9a3f-3f2b8c9d0001", BLEWrite, CARGA_BYTES);
BLECharacteristic estadoCargaChar("7a1c000a-5b6e-4c1d-9a3f-3f2b8c9d0001", BLERead, ESTADO_CARGA_BYTES, true);
BLECharacteristic trazaChar("7a1c000b-5b6e-4c1d-9a3f-3f2b8c9d0001", BLERead, RESULTADO_BYTES, true);

constexpr uint8_t CMD_START = 0x01;
constexpr uint8_t CMD_SEND = 0x02;    // [codigo, desde_lo, desde_hi]
constexpr uint8_t CMD_RESEND = 0x03;  // [codigo, seq_lo, seq_hi]
constexpr uint8_t CMD_ABORT = 0x04;   // detiene envio, sin borrar muestras
constexpr uint8_t CMD_VIVO = 0x05;    // [codigo, eje XYZ 0..2, polaridad 0:auto 1:+ 2:-]
constexpr uint8_t CMD_HISTORIAL = 0x06; // [codigo, ventana_lo, ventana_hi]; 0 pide el resumen
constexpr uint8_t CMD_REPRODUCIR = 0x07; // [codigo, polaridad 0:auto 1:+ 2:-, 0]
constexpr uint8_t CMD_TRAZA = 0x08; // [codigo, paquete_lo, paquete_hi]; 0 pide el resumen

uint32_t idToma = 0;
uint32_t inicioCuentaMs = 0;
uint32_t inicioGrabacionUs = 0;
uint32_t ultimoPollGrabacionMs = 0;
uint16_t muestrasTomadas = 0;
uint16_t huecosRellenados = 0;
uint16_t aceleracionReutilizada = 0;
uint16_t giroReutilizado = 0;
uint32_t retrasoMaxUs = 0;
uint32_t duracionRealMs = 0;
float ax = 0, ay = 0, az = 0, gx = 0, gy = 0, gz = 0;

uint16_t siguientePaquete = 0;
uint16_t fallosLocales = 0;
uint32_t proximoPaqueteMs = 0;
uint32_t inicioEnvioMs = 0;
bool conectadoAnterior = false;

enum EstadoResultado : uint8_t {
  PREPARANDO = 0, CALIBRANDO = 1, CALIBRADO = 2, PREDICCION = 3,
  SIN_ZANCADAS = 4, ERROR_MODELO = 5, SIN_TOMA_VIVA = 6
};
SalarianEnVivo detector;
bool modoVivo = false;
bool modeloListo = false;
uint8_t ejeGiro = 1;
int8_t signoGiro = 0;
float calibracion[MUESTRAS_CALIBRACION];
uint8_t historial[N_VENTANAS][RESULTADO_BYTES];
uint8_t ventanasGuardadas = 0;
uint32_t crcHistorial = 0;
uint8_t paquetesTraza[N_PAQUETES_TRAZA][RESULTADO_BYTES];
uint32_t crcTraza = 0;

enum EstadoCarga : uint8_t { CARGA_VACIA, CARGA_EN_CURSO, CARGA_VALIDA, CARGA_CRC_ERRONEO };
EstadoCarga estadoCarga = CARGA_VACIA;
int16_t giroCSV[N_MUESTRAS];
uint16_t muestrasCargadas = 0;
uint32_t crcEsperadoCSV = 0;
uint32_t idTomaReproduccion = 0;
bool reproduciendoCSV = false;

void publicarEstadoCarga() {
  // <BIHBI>: versión, CRC32 esperado, siguiente muestra, estado, ID de la última reproducción.
  uint8_t paquete[ESTADO_CARGA_BYTES] = {1};
  for (uint8_t j = 0; j < 4; ++j) {
    paquete[1 + j] = (uint8_t)(crcEsperadoCSV >> (8 * j));
    paquete[8 + j] = (uint8_t)(idTomaReproduccion >> (8 * j));
  }
  paquete[5] = (uint8_t)muestrasCargadas;
  paquete[6] = (uint8_t)(muestrasCargadas >> 8);
  paquete[7] = estadoCarga;
  estadoCargaChar.writeValue(paquete, sizeof(paquete));
}

void escribirIdentificador(uint8_t* paquete, uint16_t ventana) {
  paquete[0] = RESULTADO_VERSION;
  for (uint8_t j = 0; j < 4; ++j) paquete[1 + j] = (uint8_t)(idToma >> (8 * j));
  paquete[5] = (uint8_t)ventana;
  paquete[6] = (uint8_t)(ventana >> 8);
}

void publicarResumen(BLECharacteristic& destino, uint8_t cantidad, uint32_t crc) {
  // <BIHBI8x>: versión, toma, índice 0, cantidad de paquetes y CRC32.
  uint8_t resumen[RESULTADO_BYTES] = {};
  escribirIdentificador(resumen, 0);
  resumen[7] = cantidad;
  for (uint8_t j = 0; j < 4; ++j) resumen[8 + j] = (uint8_t)(crc >> (8 * j));
  destino.writeValue(resumen, sizeof(resumen));
}

void guardarTraza(uint16_t ventana, const float caracteristicas[4], const TrazaInferencia& traza) {
  static_assert(sizeof(float) == 4, "El protocolo de diagnóstico usa float32");
  // Después de los 7 bytes de identificación, el primer paquete lleva 3 float32.
  // El segundo lleva el cuarto float32 y los int8 de entrada y salida.
  uint8_t* primero = paquetesTraza[2 * (ventana - 1)];
  uint8_t* segundo = paquetesTraza[2 * (ventana - 1) + 1];
  memcpy(primero + 7, caracteristicas, 3 * sizeof(float));
  memcpy(segundo + 7, caracteristicas + 3, sizeof(float));
  memcpy(segundo + 11, traza.entrada, sizeof(traza.entrada));
  memcpy(segundo + 15, traza.salida, sizeof(traza.salida));
}

void publicarResultado(EstadoResultado estadoPred, uint16_t ventana, uint8_t zancadas,
                       uint8_t clase, const uint16_t* probabilidades, uint32_t inferenciaUs) {
  // <BIHBBB3Hb3s>: campos de la v1 más el tiempo de Invoke en µs (24 bits little-endian).
  uint8_t paquete[RESULTADO_BYTES] = {};
  escribirIdentificador(paquete, ventana);
  paquete[7] = estadoPred;
  paquete[8] = zancadas;
  paquete[9] = clase;
  if (probabilidades) {
    for (uint8_t j = 0; j < 3; ++j) {
      paquete[10 + 2 * j] = (uint8_t)probabilidades[j];
      paquete[11 + 2 * j] = (uint8_t)(probabilidades[j] >> 8);
    }
  }
  paquete[16] = (uint8_t)signoGiro;
  if (inferenciaUs > 0xFFFFFFUL) inferenciaUs = 0xFFFFFFUL;
  for (uint8_t j = 0; j < 3; ++j) paquete[17 + j] = (uint8_t)(inferenciaUs >> (8 * j));
  if (modoVivo && ventana == ventanasGuardadas + 1 && ventana <= N_VENTANAS) {
    memcpy(historial[ventanasGuardadas++], paquete, sizeof(paquete));
  }
  resultadoChar.writeValue(paquete, sizeof(paquete));
}

float percentilCalibracion(float porcentaje) {
  const float posicion = porcentaje * (MUESTRAS_CALIBRACION - 1);
  const uint16_t indice = (uint16_t)posicion;
  return calibracion[indice] +
      (posicion - indice) * (calibracion[indice + 1] - calibracion[indice]);
}

void procesarRanuraVivo(uint16_t ranura) {
  if (!modoVivo || !modeloListo) return;
  const int16_t giro = reproduciendoCSV ? giroCSV[ranura] : buffer[ranura][3 + ejeGiro];
  const float giroDps = giro / ESC_GIRO;
  const uint16_t ventana = 1 + ranura / SalarianEnVivo::MUESTRAS_VENTANA;
  if (signoGiro == 0) {
    calibracion[ranura] = giroDps;
    if (ranura + 1 == MUESTRAS_CALIBRACION) {
      std::sort(calibracion, calibracion + MUESTRAS_CALIBRACION);
      signoGiro = percentilCalibracion(0.99f) >= -percentilCalibracion(0.01f) ? 1 : -1;
      publicarResultado(CALIBRADO, ventana, 0, 255, nullptr, 0);
    } else if ((ranura + 1) % SalarianEnVivo::MUESTRAS_VENTANA == 0) {
      publicarResultado(CALIBRANDO, ventana, 0, 255, nullptr, 0);
    }
    return;
  }

  VentanaSalarian resumen;
  if (!detector.agregar(signoGiro * giroDps, resumen)) return;
  if (!resumen.zancadas) {
    publicarResultado(SIN_ZANCADAS, ventana, 0, 255, nullptr, 0);
    return;
  }
  uint8_t clase;
  uint16_t probabilidades[3];
  uint32_t inferenciaUs = 0;
  TrazaInferencia traza;
  if (predecirTerreno(resumen.caracteristicas, clase, probabilidades, inferenciaUs,
                      reproduciendoCSV ? &traza : nullptr)) {
    if (reproduciendoCSV) guardarTraza(ventana, resumen.caracteristicas, traza);
    publicarResultado(PREDICCION, ventana, resumen.zancadas, clase, probabilidades, inferenciaUs);
  } else {
    publicarResultado(ERROR_MODELO, ventana, resumen.zancadas, 255, nullptr, 0);
  }
}

void setEstado(Estado nuevo) {
  estado = nuevo;
  estadoChar.writeValue((uint8_t)nuevo);
}

void falloFatal() {
  while (true) {
    digitalWrite(LED_BUILTIN, !digitalRead(LED_BUILTIN));
    delay(100);
  }
}

uint16_t saturar16(uint32_t valor) {
  return valor > 65535UL ? 65535U : (uint16_t)valor;
}

void actualizarMeta() {
  // <B I H H H H I H> : version, id, muestras, huecos,
  // accel_stale, gyro_stale, duracion_ms, retraso_max_us (saturado)
  uint8_t dato[META_BYTES];
  uint8_t pos = 0;
  dato[pos++] = META_VERSION;
  uint32_t v32 = idToma;
  for (uint8_t j = 0; j < 4; ++j) dato[pos++] = (uint8_t)(v32 >> (8 * j));
  const uint16_t campos[4] = {
    muestrasTomadas, huecosRellenados, aceleracionReutilizada, giroReutilizado
  };
  for (uint8_t c = 0; c < 4; ++c) {
    dato[pos++] = (uint8_t)(campos[c] & 0xFF);
    dato[pos++] = (uint8_t)(campos[c] >> 8);
  }
  v32 = duracionRealMs;
  for (uint8_t j = 0; j < 4; ++j) dato[pos++] = (uint8_t)(v32 >> (8 * j));
  uint16_t maxUs = saturar16(retrasoMaxUs);
  dato[pos++] = (uint8_t)(maxUs & 0xFF);
  dato[pos++] = (uint8_t)(maxUs >> 8);
  metaChar.writeValue(dato, sizeof(dato));
}

uint32_t calcularCRC32(const uint8_t* bytes, uint32_t longitud) {
  uint32_t crc = 0xFFFFFFFFUL;
  for (uint32_t i = 0; i < longitud; ++i) {
    crc ^= bytes[i];
    for (uint8_t bit = 0; bit < 8; ++bit) {
      crc = (crc >> 1) ^ ((crc & 1U) ? 0xEDB88320UL : 0UL);
    }
  }
  return ~crc;
}

void procesarCargaCSV() {
  if (estado != REPOSO && estado != LISTO) return;
  uint8_t paquete[CARGA_BYTES];
  const int longitud = cargaChar.readValue(paquete, sizeof(paquete));
  if (longitud < 1) return;
  if (paquete[0] == INICIAR_CARGA && longitud == 5) {
    uint32_t crc = 0;
    for (uint8_t j = 0; j < 4; ++j) crc |= (uint32_t)paquete[1 + j] << (8 * j);
    if (estadoCarga == CARGA_VACIA || estadoCarga == CARGA_CRC_ERRONEO || crc != crcEsperadoCSV) {
      crcEsperadoCSV = crc;
      muestrasCargadas = 0;
      estadoCarga = CARGA_EN_CURSO;
      publicarEstadoCarga();
    }
    return;
  }

  if (paquete[0] != CARGAR_MUESTRAS || estadoCarga != CARGA_EN_CURSO ||
      longitud < 5 || (longitud - 3) % 2 != 0) return;
  const uint16_t inicio = (uint16_t)paquete[1] | ((uint16_t)paquete[2] << 8);
  const uint8_t cantidad = (longitud - 3) / 2;
  // Los duplicados y los bloques fuera de orden dejan intacta la última confirmación.
  if (inicio != muestrasCargadas || inicio + cantidad > N_MUESTRAS) return;
  memcpy(giroCSV + inicio, paquete + 3, longitud - 3);
  muestrasCargadas += cantidad;
  if (muestrasCargadas == N_MUESTRAS) {
    const uint32_t crc = calcularCRC32(reinterpret_cast<const uint8_t*>(giroCSV), sizeof(giroCSV));
    estadoCarga = crc == crcEsperadoCSV ? CARGA_VALIDA : CARGA_CRC_ERRONEO;
  }
  publicarEstadoCarga();
}

void actualizarCRC() {
  uint32_t crc = calcularCRC32(reinterpret_cast<const uint8_t*>(buffer), N_BYTES);
  uint8_t dato[4] = {
    (uint8_t)crc, (uint8_t)(crc >> 8), (uint8_t)(crc >> 16), (uint8_t)(crc >> 24)
  };
  crcChar.writeValue(dato, sizeof(dato));
  if (Serial) { Serial.print("CRC32: 0x"); Serial.println(crc, HEX); }
}

int16_t convertirInt16(float v) {
  if (!isfinite(v)) return 0;
  if (v > 32767.0f) return 32767;
  if (v < -32768.0f) return -32768;
  return (int16_t)lroundf(v);
}

void iniciarToma(bool vivo, uint8_t eje, int8_t signo, bool reproducir) {
  ++idToma;
  modoVivo = vivo;
  reproduciendoCSV = reproducir;
  if (reproducir) {
    idTomaReproduccion = idToma;
    publicarEstadoCarga();
  }
  ejeGiro = eje;
  signoGiro = signo;
  detector.reiniciar();
  ventanasGuardadas = 0;
  crcHistorial = 0;
  publicarResumen(historialChar, 0, 0);
  if (reproducir) {
    crcTraza = 0;
    memset(paquetesTraza, 0, sizeof(paquetesTraza));
    for (uint16_t i = 0; i < N_PAQUETES_TRAZA; ++i) {
      escribirIdentificador(paquetesTraza[i], i + 1);
    }
  }
  publicarResumen(trazaChar, 0, 0);
  EstadoResultado inicial = SIN_TOMA_VIVA;
  if (vivo) {
    inicial = !modeloListo ? ERROR_MODELO : (signo == 0 ? CALIBRANDO : PREPARANDO);
  }
  publicarResultado(inicial, 0, 0, 255, nullptr, 0);
  muestrasTomadas = huecosRellenados = 0;
  aceleracionReutilizada = giroReutilizado = 0;
  retrasoMaxUs = duracionRealMs = 0;
  ax = ay = az = gx = gy = gz = 0;
  actualizarMeta();
  inicioCuentaMs = millis();
  digitalWrite(LED_BUILTIN, LOW);
  setEstado(CUENTA_ATRAS);
  if (Serial) { Serial.print("Nueva toma #"); Serial.println(idToma); }
}

void actualizarCuentaAtras() {
  uint32_t t = millis() - inicioCuentaMs;
  if (t < CUENTA_ATRAS_MS) {
    digitalWrite(LED_BUILTIN, ((t / 250UL) % 2UL) != 0);
    return;
  }
  inicioGrabacionUs = micros();
  ultimoPollGrabacionMs = millis();
  digitalWrite(LED_BUILTIN, HIGH);
  setEstado(GRABANDO);
  if (Serial) Serial.println(reproduciendoCSV ? "Reproduccion CSV iniciada" : "Grabacion autonoma iniciada");
}

void copiarMuestraAnterior(uint16_t indice) {
  if (indice == 0) {
    memset(buffer[0], 0, sizeof(buffer[0]));
  } else {
    memcpy(buffer[indice], buffer[indice - 1], sizeof(buffer[indice]));
  }
}

void finalizarGrabacion() {
  duracionRealMs = (uint32_t)(micros() - inicioGrabacionUs) / 1000UL;
  digitalWrite(LED_BUILTIN, LOW);
  actualizarMeta();
  if (!reproduciendoCSV) actualizarCRC();
  if (ventanasGuardadas == N_VENTANAS) {
    crcHistorial = calcularCRC32(reinterpret_cast<const uint8_t*>(historial), sizeof(historial));
  }
  publicarResumen(historialChar, ventanasGuardadas, crcHistorial);
  if (reproduciendoCSV && ventanasGuardadas == N_VENTANAS) {
    crcTraza = calcularCRC32(reinterpret_cast<const uint8_t*>(paquetesTraza), sizeof(paquetesTraza));
    publicarResumen(trazaChar, N_PAQUETES_TRAZA, crcTraza);
  }
  setEstado(LISTO); // aun cuando se haya perdido la conexion BLE
  if (Serial) {
    Serial.print("Toma lista #"); Serial.print(idToma);
    Serial.print(" | muestras="); Serial.print(muestrasTomadas);
    Serial.print(" | huecos="); Serial.print(huecosRellenados);
    Serial.print(" | aceleracion reusada="); Serial.print(aceleracionReutilizada);
    Serial.print(" | giro reusado="); Serial.print(giroReutilizado);
    Serial.print(" | duracion_ms="); Serial.print(duracionRealMs);
    Serial.print(" | atraso_max_us="); Serial.println(retrasoMaxUs);
  }
}

void actualizarGrabacion() {
  // Captura una muestra por ranura temporal y SIEMPRE termina a los 30 s.
  // Si una operacion ocupó demasiada CPU, rellena las ranuras perdidas con
  // la ultima lectura y registra cuantas fueron (metrica de calidad).
  uint32_t ahora = micros();
  uint32_t transcurrido = (uint32_t)(ahora - inicioGrabacionUs);
  uint32_t ranura = transcurrido / PERIODO_US;
  if (ranura > N_MUESTRAS) ranura = N_MUESTRAS;

  while (muestrasTomadas < ranura && muestrasTomadas < N_MUESTRAS) {
    copiarMuestraAnterior(muestrasTomadas);
    procesarRanuraVivo(muestrasTomadas);
    ++muestrasTomadas;
    ++huecosRellenados;
  }

  if (ranura < N_MUESTRAS && muestrasTomadas == ranura) {
    uint32_t tardanza = transcurrido - ranura * PERIODO_US;
    if (tardanza > retrasoMaxUs) retrasoMaxUs = tardanza;
    if (!(IMU.accelerationAvailable() && IMU.readAcceleration(ax, ay, az))) {
      ++aceleracionReutilizada;
    }
    if (!(IMU.gyroscopeAvailable() && IMU.readGyroscope(gx, gy, gz))) {
      ++giroReutilizado;
    }
    buffer[muestrasTomadas][0] = convertirInt16(ax * ESC_ACEL);
    buffer[muestrasTomadas][1] = convertirInt16(ay * ESC_ACEL);
    buffer[muestrasTomadas][2] = convertirInt16(az * ESC_ACEL);
    buffer[muestrasTomadas][3] = convertirInt16(gx * ESC_GIRO);
    buffer[muestrasTomadas][4] = convertirInt16(gy * ESC_GIRO);
    buffer[muestrasTomadas][5] = convertirInt16(gz * ESC_GIRO);
    procesarRanuraVivo(muestrasTomadas);
    ++muestrasTomadas;
  }

  if (transcurrido >= (uint32_t)DURACION_S * 1000000UL) {
    while (muestrasTomadas < N_MUESTRAS) {
      copiarMuestraAnterior(muestrasTomadas);
      procesarRanuraVivo(muestrasTomadas);
      ++muestrasTomadas;
      ++huecosRellenados;
    }
    finalizarGrabacion();
    return;
  }

  atenderBleDuranteMuestreo();
}

void atenderBleDuranteMuestreo() {
  // BLE se atiende en el margen entre dos muestras.
  uint32_t ms = millis();
  uint32_t hastaProximaUs = PERIODO_US - ((uint32_t)(micros() - inicioGrabacionUs) % PERIODO_US);
  if (ms - ultimoPollGrabacionMs >= POLL_GRABACION_MS && hastaProximaUs > 3500UL) {
    BLE.poll();
    if (modoVivo) gestionarConexion();  // Reanuncia sin detener la toma en vivo.
    ultimoPollGrabacionMs = millis();
  }
}

void actualizarReproduccion() {
  const uint32_t transcurrido = (uint32_t)(micros() - inicioGrabacionUs);
  const uint32_t ranura = transcurrido / PERIODO_US;
  while (muestrasTomadas < N_MUESTRAS && muestrasTomadas <= ranura) {
    const uint32_t tardanza = transcurrido - muestrasTomadas * PERIODO_US;
    if (tardanza > retrasoMaxUs) retrasoMaxUs = tardanza;
    // El CSV ya está completo: si hay atraso, procesa cada muestra real en orden.
    procesarRanuraVivo(muestrasTomadas++);
  }
  if (ranura >= N_MUESTRAS) {
    finalizarGrabacion();
    return;
  }
  atenderBleDuranteMuestreo();
}

bool enviarPaquete(uint16_t secuencia) {
  if (reproduciendoCSV || secuencia >= N_PAQUETES || !BLE.connected() || !datosChar.subscribed()) return false;
  uint8_t paquete[2 + PAYLOAD];
  paquete[0] = (uint8_t)(secuencia & 0xFF);
  paquete[1] = (uint8_t)(secuencia >> 8);
  const uint8_t* bytes = reinterpret_cast<const uint8_t*>(buffer);
  memcpy(paquete + 2, bytes + (uint32_t)secuencia * PAYLOAD, PAYLOAD);
  return datosChar.writeValue(paquete, sizeof(paquete)) == (int)sizeof(paquete);
}

void iniciarEnvio(uint16_t desde) {
  if (reproduciendoCSV || !BLE.connected() || !datosChar.subscribed() || desde >= N_PAQUETES) return;
  siguientePaquete = desde;
  fallosLocales = 0;
  inicioEnvioMs = proximoPaqueteMs = millis();
  setEstado(ENVIANDO);
  if (Serial) { Serial.print("Descarga desde paquete "); Serial.println(desde); }
}

void finalizarEnvio() {
  setEstado(LISTO);
  if (Serial) {
    Serial.print("Envio terminado, siguiente="); Serial.print(siguientePaquete);
    Serial.print(" fallosLocales="); Serial.print(fallosLocales);
    Serial.print(" duracion_ms="); Serial.println(millis() - inicioEnvioMs);
  }
}

void actualizarEnvio() {
  if (!BLE.connected() || !datosChar.subscribed()) {
    finalizarEnvio();  // conservar buffer para una conexion posterior
    return;
  }
  if ((int32_t)(millis() - proximoPaqueteMs) < 0) return;
  if (siguientePaquete >= N_PAQUETES) {
    finalizarEnvio();
    return;
  }
  if (enviarPaquete(siguientePaquete)) {
    ++siguientePaquete;
  } else if (++fallosLocales >= 20) {
    if (Serial) Serial.println("Error local de transmision; buffer conservado");
    finalizarEnvio();
    return;
  }
  proximoPaqueteMs = millis() + PAUSA_PAQUETE_MS;
}

void procesarComando() {
  uint8_t cmd[3] = {0, 0, 0};
  int longitud = controlChar.readValue(cmd, sizeof(cmd));
  if (longitud < 1) return;
  uint16_t seq = (uint16_t)cmd[1] | ((uint16_t)cmd[2] << 8);
  switch (cmd[0]) {
    case CMD_START:
      if (longitud == 1 && (estado == REPOSO || estado == LISTO)) iniciarToma(false, 1, 0, false);
      break;
    case CMD_VIVO:
      if (longitud == 3 && cmd[1] < 3 && cmd[2] < 3 && (estado == REPOSO || estado == LISTO)) {
        iniciarToma(true, cmd[1], cmd[2] == 2 ? -1 : (int8_t)cmd[2], false);
      }
      break;
    case CMD_REPRODUCIR:
      if (longitud == 3 && seq <= 2 && (estado == REPOSO || estado == LISTO) &&
          estadoCarga == CARGA_VALIDA) {
        iniciarToma(true, 0, seq == 2 ? -1 : (int8_t)seq, true);
      }
      break;
    case CMD_HISTORIAL:
      if (longitud == 3 && estado == LISTO && modoVivo && seq <= ventanasGuardadas) {
        if (seq == 0) publicarResumen(historialChar, ventanasGuardadas, crcHistorial);
        else historialChar.writeValue(historial[seq - 1], RESULTADO_BYTES);
      }
      break;
    case CMD_TRAZA:
      if (longitud == 3 && estado == LISTO && reproduciendoCSV &&
          ventanasGuardadas == N_VENTANAS && seq <= N_PAQUETES_TRAZA) {
        if (seq == 0) publicarResumen(trazaChar, N_PAQUETES_TRAZA, crcTraza);
        else trazaChar.writeValue(paquetesTraza[seq - 1], RESULTADO_BYTES);
      }
      break;
    case CMD_SEND:
      if (longitud == 3 && estado == LISTO) iniciarEnvio(seq);
      break;
    case CMD_RESEND:
      if (longitud == 3 && estado == LISTO) enviarPaquete(seq);
      break;
    case CMD_ABORT:
      if (longitud == 1 && estado == ENVIANDO) finalizarEnvio();
      break;
  }
}

void gestionarConexion() {
  bool conectado = BLE.connected();
  if (conectado && !conectadoAnterior) {
    if (Serial) Serial.println("Cliente BLE conectado");
  } else if (!conectado && conectadoAnterior) {
    if (Serial) Serial.println("BLE desconectado; grabacion/buffer conservado");
    if (estado == ENVIANDO) finalizarEnvio();
    BLE.advertise();
  }
  conectadoAnterior = conectado;
}

void setup() {
  Serial.begin(115200);
  pinMode(LED_BUILTIN, OUTPUT);
  digitalWrite(LED_BUILTIN, LOW);
  if (!IMU.begin()) { if (Serial) Serial.println("No se detecto LSM9DS1"); falloFatal(); }
  modeloListo = iniciarModeloEnVivo();
  if (!modeloListo && Serial) Serial.println("No se pudo cargar el modelo INT8");
  if (!BLE.begin()) { if (Serial) Serial.println("Error al iniciar BLE"); falloFatal(); }

  BLE.setLocalName("HAR-Nano");
  BLE.setDeviceName("HAR-Nano");
  BLE.setAdvertisedService(servicio);
  BLE.setConnectionInterval(6, 12); // solicitud de intervalo, no una garantia
  servicio.addCharacteristic(controlChar);
  servicio.addCharacteristic(estadoChar);
  servicio.addCharacteristic(datosChar);
  servicio.addCharacteristic(crcChar);
  servicio.addCharacteristic(metaChar);
  servicio.addCharacteristic(resultadoChar);
  servicio.addCharacteristic(historialChar);
  servicio.addCharacteristic(cargaChar);
  servicio.addCharacteristic(estadoCargaChar);
  servicio.addCharacteristic(trazaChar);
  BLE.addService(servicio);

  uint8_t crcVacio[4] = {0, 0, 0, 0};
  crcChar.writeValue(crcVacio, sizeof(crcVacio));
  publicarResultado(SIN_TOMA_VIVA, 0, 0, 255, nullptr, 0);
  publicarResumen(historialChar, 0, 0);
  publicarResumen(trazaChar, 0, 0);
  publicarEstadoCarga();
  actualizarMeta();
  setEstado(REPOSO);
  BLE.advertise();
  if (Serial) Serial.println("HAR-Nano BLE v3 listo");
}

void loop() {
  if (estado == GRABANDO) {
    // Prioridad al reloj de muestreo; BLE.poll se llama espaciadamente dentro.
    if (reproduciendoCSV) actualizarReproduccion();
    else actualizarGrabacion();
    return;
  }

  BLE.poll();
  gestionarConexion();
  if (cargaChar.written()) procesarCargaCSV();
  if (controlChar.written()) procesarComando();
  switch (estado) {
    case CUENTA_ATRAS: actualizarCuentaAtras(); break;
    case ENVIANDO: actualizarEnvio(); break;
    default: break;
  }
}
