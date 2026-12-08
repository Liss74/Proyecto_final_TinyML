#pragma once

#include <stdint.h>

struct TrazaInferencia {
  int8_t entrada[4];
  int8_t salida[3];
};

bool iniciarModeloEnVivo();
bool predecirTerreno(const float caracteristicas[4], uint8_t& clase,
                     uint16_t probabilidades[3], uint32_t& inferenciaUs,
                     TrazaInferencia* traza = nullptr);
