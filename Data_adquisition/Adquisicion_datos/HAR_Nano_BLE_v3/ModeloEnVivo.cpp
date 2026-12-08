#include "ModeloEnVivo.h"

#include <Arduino.h>
#include <Chirale_TensorFlowLite.h>
#include <math.h>
#include <string.h>

// La macro de Arduino interfiere con std::abs en las cabeceras de cuantización.
#undef abs
#include <tensorflow/lite/kernels/internal/quantization_util.h>
#include <tensorflow/lite/kernels/internal/reference/integer_ops/fully_connected.h>
#include <tensorflow/lite/kernels/kernel_util.h>
#include <tensorflow/lite/micro/kernels/fully_connected.h>
#include <tensorflow/lite/micro/kernels/kernel_util.h>
#include <tensorflow/lite/micro/micro_interpreter.h>
#include <tensorflow/lite/micro/micro_mutable_op_resolver.h>
#include <tensorflow/lite/schema/schema_generated.h>

#include "modelo_mlp_data.h"

namespace {
alignas(16) uint8_t tensorArena[12 * 1024];
tflite::MicroInterpreter* interprete = nullptr;
TfLiteTensor* entrada = nullptr;
TfLiteTensor* salida = nullptr;

// El operador CMSIS-NN de Chirale 2.0.0 usa una sola escala de pesos.
// Este modelo requiere uno o más multiplicadores según el tensor de pesos.
struct DenseInt8 {
  tflite::FullyConnectedParams parametros;
  int32_t* multiplicadores;
  int* desplazamientos;
};

void* iniciarDense(TfLiteContext* contexto, const char*, size_t) {
  return contexto->AllocatePersistentBuffer(contexto, sizeof(DenseInt8));
}

TfLiteStatus prepararDense(TfLiteContext* contexto, TfLiteNode* nodo) {
  using namespace tflite;
  auto* micro = GetMicroContext(contexto);
  auto* datos = static_cast<DenseInt8*>(nodo->user_data);
  const auto* opciones = static_cast<const TfLiteFullyConnectedParams*>(nodo->builtin_data);
  TF_LITE_ENSURE(contexto, datos && opciones);
  auto* x = micro->AllocateTempInputTensor(nodo, kFullyConnectedInputTensor);
  auto* pesos = micro->AllocateTempInputTensor(nodo, kFullyConnectedWeightsTensor);
  auto* sesgo = micro->AllocateTempInputTensor(nodo, kFullyConnectedBiasTensor);
  auto* y = micro->AllocateTempOutputTensor(nodo, kFullyConnectedOutputTensor);
  TF_LITE_ENSURE(contexto, x && pesos && sesgo && y);
  TF_LITE_ENSURE(contexto, x->type == kTfLiteInt8 && pesos->type == kTfLiteInt8 &&
                          sesgo->type == kTfLiteInt32 && y->type == kTfLiteInt8);
  TF_LITE_ENSURE(contexto, x->dims->size == 2 && pesos->dims->size == 2 &&
                          sesgo->dims->size == 1 && y->dims->size == 2);
  const int neuronas = y->dims->data[1];
  TF_LITE_ENSURE(contexto, neuronas > 0 && neuronas == pesos->dims->data[0] &&
                          neuronas == sesgo->dims->data[0] &&
                          x->dims->data[1] == pesos->dims->data[1] && x->dims->data[0] == y->dims->data[0]);
  TF_LITE_ENSURE(contexto, x->params.scale > 0.0f && y->params.scale > 0.0f &&
                          pesos->quantization.type == kTfLiteAffineQuantization);
  const auto* cuantizacion = static_cast<const TfLiteAffineQuantization*>(pesos->quantization.params);
  TF_LITE_ENSURE(contexto, cuantizacion && cuantizacion->scale && cuantizacion->zero_point);
  const int escalas = cuantizacion->scale->size;
  TF_LITE_ENSURE(contexto, escalas == 1 ||
                          (escalas == neuronas && cuantizacion->quantized_dimension == 0));
  TF_LITE_ENSURE(contexto, cuantizacion->zero_point->size == 1 || cuantizacion->zero_point->size == escalas);
  for (int i = 0; i < cuantizacion->zero_point->size; ++i) {
    TF_LITE_ENSURE_EQ(contexto, cuantizacion->zero_point->data[i], 0);
  }

  datos->multiplicadores = static_cast<int32_t*>(
      contexto->AllocatePersistentBuffer(contexto, neuronas * sizeof(int32_t)));
  datos->desplazamientos = static_cast<int*>(
      contexto->AllocatePersistentBuffer(contexto, neuronas * sizeof(int)));
  TF_LITE_ENSURE(contexto, datos->multiplicadores && datos->desplazamientos);
  for (int i = 0; i < neuronas; ++i) {
    const float escalaPeso = cuantizacion->scale->data[escalas == 1 ? 0 : i];
    TF_LITE_ENSURE(contexto, escalaPeso > 0.0f);
    const double escala = static_cast<double>(x->params.scale) * escalaPeso / y->params.scale;
    QuantizeMultiplier(escala, &datos->multiplicadores[i], &datos->desplazamientos[i]);
  }

  auto& parametros = datos->parametros;
  parametros = {};
  parametros.input_offset = -x->params.zero_point;
  parametros.output_offset = y->params.zero_point;
  const TfLiteStatus estado = CalculateActivationRangeQuantized(
      contexto, opciones->activation, y, &parametros.quantized_activation_min,
      &parametros.quantized_activation_max);
  micro->DeallocateTempTfLiteTensor(y);
  micro->DeallocateTempTfLiteTensor(sesgo);
  micro->DeallocateTempTfLiteTensor(pesos);
  micro->DeallocateTempTfLiteTensor(x);
  return estado;
}

TfLiteStatus ejecutarDense(TfLiteContext* contexto, TfLiteNode* nodo) {
  using namespace tflite;
  using namespace tflite::micro;
  const auto* datos = static_cast<const DenseInt8*>(nodo->user_data);
  const auto* x = GetEvalInput(contexto, nodo, kFullyConnectedInputTensor);
  const auto* pesos = GetEvalInput(contexto, nodo, kFullyConnectedWeightsTensor);
  const auto* sesgo = GetEvalInput(contexto, nodo, kFullyConnectedBiasTensor);
  auto* y = GetEvalOutput(contexto, nodo, kFullyConnectedOutputTensor);
  reference_integer_ops::FullyConnectedPerChannel(
      datos->parametros, datos->multiplicadores, datos->desplazamientos,
      GetTensorShape(x), GetTensorData<int8_t>(x),
      GetTensorShape(pesos), GetTensorData<int8_t>(pesos),
      GetTensorShape(sesgo), GetTensorData<int32_t>(sesgo),
      GetTensorShape(y), GetTensorData<int8_t>(y));
  return kTfLiteOk;
}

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
  const TfLiteRegistration denseInt8 = tflite::micro::RegisterOp(iniciarDense, prepararDense, ejecutarDense);
  if (resolver.AddFullyConnected(denseInt8) != kTfLiteOk || resolver.AddSoftmax() != kTfLiteOk) return false;
  static tflite::MicroInterpreter instancia(modelo, resolver, tensorArena, sizeof(tensorArena));
  if (instancia.AllocateTensors() != kTfLiteOk) return false;
  entrada = instancia.input(0);
  salida = instancia.output(0);
  if (!tensorValido(entrada, MLP_N_CARACT, MLP_INPUT_SCALE, MLP_INPUT_ZERO_POINT) ||
      !tensorValido(salida, MLP_N_CLASES, MLP_OUTPUT_SCALE, MLP_OUTPUT_ZERO_POINT)) return false;
  interprete = &instancia;
  return true;
}

bool predecirTerreno(const float caracteristicas[4], uint8_t& clase,
                     uint16_t probabilidades[3], uint32_t& inferenciaUs,
                     TrazaInferencia* traza) {
  if (!interprete) return false;
  for (int i = 0; i < MLP_N_CARACT; ++i) {
    const float normalizada = (caracteristicas[i] - MLP_MEDIA[i]) / MLP_DESV[i];
    const float cuantizada = nearbyintf(normalizada / MLP_INPUT_SCALE + MLP_INPUT_ZERO_POINT);
    entrada->data.int8[i] = static_cast<int8_t>(fmaxf(-128.0f, fminf(127.0f, cuantizada)));
  }
  if (traza) memcpy(traza->entrada, entrada->data.int8, sizeof(traza->entrada));
  const uint32_t inicioUs = micros();
  const TfLiteStatus estado = interprete->Invoke();
  inferenciaUs = static_cast<uint32_t>(micros()) - inicioUs;
  if (estado != kTfLiteOk) return false;
  if (traza) memcpy(traza->salida, salida->data.int8, sizeof(traza->salida));
  clase = 0;
  for (uint8_t i = 0; i < MLP_N_CLASES; ++i) {
    if (salida->data.int8[i] > salida->data.int8[clase]) clase = i;
    const float p = (salida->data.int8[i] - MLP_OUTPUT_ZERO_POINT) * MLP_OUTPUT_SCALE;
    probabilidades[i] = static_cast<uint16_t>(lroundf(10000.0f * p));
  }
  return true;
}
