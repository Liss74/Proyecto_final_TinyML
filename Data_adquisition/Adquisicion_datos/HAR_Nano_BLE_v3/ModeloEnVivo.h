#pragma once

#include <stdint.h>

bool iniciarModeloEnVivo();
bool predecirTerreno(const float caracteristicas[4], uint8_t& clase, uint16_t probabilidades[3]);
