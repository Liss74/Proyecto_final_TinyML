#include "ModeloEnVivo.h"

#include <Chirale_TensorFlowLite.h>
#include <math.h>
#include <tensorflow/lite/micro/micro_interpreter.h>
#include <tensorflow/lite/micro/micro_mutable_op_resolver.h>
#include <tensorflow/lite/schema/schema_generated.h>

#include "modelo_mlp_data.h"

namespace {
alignas(16) uint8_t tensorArena[12 * 1024];
tflite::MicroInterpreter* interprete = nullptr;
TfLiteTensor* entrada = nullptr;
TfLiteTensor* salida = nullptr;

bool tensorValido(const TfLiteTensor* tensor, int elementos, float escala, int cero) {
  return tensor && tensor->type == kTfLiteInt8 && tensor->dims->size == 2 &&
         tensor->dims->data[0] == 1 && tensor->dims->data[1] == elementos &&
         tensor->params.scale == escala && tensor->params.zero_point == cero;
}
}  // namespace

bool iniciarModeloEnVivo() {
  static_assert(MLP_N_CARACT == 4 && MLP_N_CLASES == 3, "El modelo debe tener 4 entradas y 3 salidas");
  const tflite::Model* modelo = tflite::GetModel(modelo_mlp_tflite);
  if (modelo->version() != TFLITE_SCHEMA_VERSION) return false;
  static tflite::MicroMutableOpResolver<2> resolver;
  if (resolver.AddFullyConnected() != kTfLiteOk || resolver.AddSoftmax() != kTfLiteOk) return false;
  static tflite::MicroInterpreter instancia(modelo, resolver, tensorArena, sizeof(tensorArena));
  if (instancia.AllocateTensors() != kTfLiteOk) return false;
  entrada = instancia.input(0);
  salida = instancia.output(0);
  if (!tensorValido(entrada, MLP_N_CARACT, MLP_INPUT_SCALE, MLP_INPUT_ZERO_POINT) ||
      !tensorValido(salida, MLP_N_CLASES, MLP_OUTPUT_SCALE, MLP_OUTPUT_ZERO_POINT)) return false;
  interprete = &instancia;
  return true;
}

bool predecirTerreno(const float caracteristicas[4], uint8_t& clase, uint16_t probabilidades[3]) {
  if (!interprete) return false;
  for (int i = 0; i < MLP_N_CARACT; ++i) {
    const float normalizada = (caracteristicas[i] - MLP_MEDIA[i]) / MLP_DESV[i];
    const float cuantizada = nearbyintf(normalizada / MLP_INPUT_SCALE + MLP_INPUT_ZERO_POINT);
    entrada->data.int8[i] = static_cast<int8_t>(fmaxf(-128.0f, fminf(127.0f, cuantizada)));
  }
  if (interprete->Invoke() != kTfLiteOk) return false;
  clase = 0;
  for (uint8_t i = 0; i < MLP_N_CLASES; ++i) {
    if (salida->data.int8[i] > salida->data.int8[clase]) clase = i;
    const float p = (salida->data.int8[i] - MLP_OUTPUT_ZERO_POINT) * MLP_OUTPUT_SCALE;
    probabilidades[i] = static_cast<uint16_t>(lroundf(10000.0f * p));
  }
  return true;
}
