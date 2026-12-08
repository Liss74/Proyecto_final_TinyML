#pragma once

#include <stdint.h>

struct VentanaSalarian {
  uint8_t zancadas;
  float caracteristicas[4];  // Duración, apoyo, posición de MS, velocidad en MS.
};

class SalarianEnVivo {
 public:
  static constexpr int FS_HZ = 100;
  static constexpr int MUESTRAS_VENTANA = 250;
  static constexpr int MAX_MUESTRAS = 30 * FS_HZ;

  void reiniciar();
  bool agregar(float giroDps, VentanaSalarian& ventana);

 private:
  static constexpr int SEPARACION_MS = 50;
  static constexpr int BUSQUEDA_CONTACTO = 150;
  static constexpr int MARGEN_MS = 4;

  void detectar(int ahora);
  void registrar(int tc, int ms, int ic);

  float pasoAlto[MAX_MUESTRAS];
  float pasoBajo[MAX_MUESTRAS];
  float valores[4][MUESTRAS_VENTANA];
  int muestras, nZancadas, msAnterior, icAnterior, tcPendiente, msPendiente, indicePico;
  float entradaAnterior, estadoBajo1, estadoBajo2, valle, pico, basePico;
};
