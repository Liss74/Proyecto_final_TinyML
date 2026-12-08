#include "SalarianEnVivo.h"

#include <algorithm>

namespace {
// Equivalente a find_peaks(-senal, height=20, prominence=..., distance=...)
// en las secciones de hasta 150 muestras que usa Salarian_IIR.py.
int buscarMinimo(const float* senal, int inicio, int fin, float prominencia,
                 int distancia, bool ultimo) {
  if (fin - inicio < 3) return -1;
  int candidatos[75];
  int cantidad = 0;
  for (int i = inicio + 1; i + 1 < fin;) {
    if (senal[i] > -20.0f || senal[i] >= senal[i - 1]) {
      ++i;
      continue;
    }
    int derecha = i + 1;
    while (derecha < fin && senal[derecha] == senal[i]) ++derecha;
    if (derecha < fin && senal[derecha] > senal[i]) {
      candidatos[cantidad++] = (i + derecha - 1) / 2;
    }
    i = derecha;
  }

  // SciPy aplica separación por altura antes de evaluar la prominencia.
  std::sort(candidatos, candidatos + cantidad, [&](int a, int b) {
    return senal[a] == senal[b] ? a > b : senal[a] < senal[b];
  });
  int resultado = -1;
  for (int i = 0; i < cantidad; ++i) {
    const int indice = candidatos[i];
    if (indice < 0) continue;
    for (int j = i + 1; j < cantidad; ++j) {
      if (candidatos[j] >= 0 && candidatos[j] > indice - distancia &&
          candidatos[j] < indice + distancia) {
        candidatos[j] = -1;
      }
    }
    const float fondo = senal[indice];
    if (fondo >= -20.0f) continue;
    float izquierda = fondo;
    float derecha = fondo;
    for (int j = indice - 1; j >= inicio && senal[j] >= fondo; --j) {
      izquierda = std::max(izquierda, senal[j]);
    }
    for (int j = indice + 1; j < fin && senal[j] >= fondo; ++j) {
      derecha = std::max(derecha, senal[j]);
    }
    if (std::min(izquierda, derecha) - fondo >= prominencia &&
        (resultado < 0 || (ultimo ? indice > resultado : indice < resultado))) {
      resultado = indice;
    }
  }
  return resultado;
}
}  // namespace

void SalarianEnVivo::reiniciar() {
  muestras = nZancadas = indicePico = 0;
  msAnterior = -SEPARACION_MS;
  icAnterior = tcPendiente = msPendiente = -1;
  entradaAnterior = estadoBajo1 = estadoBajo2 = valle = pico = basePico = 0.0f;
}

void SalarianEnVivo::registrar(int tc, int ms, int ic) {
  if (icAnterior < 0 || icAnterior >= tc) return;
  const int zancada = ic - icAnterior;
  valores[0][nZancadas] = static_cast<float>(zancada) / FS_HZ;
  valores[1][nZancadas] = 100.0f * (tc - icAnterior) / zancada;
  valores[2][nZancadas] = 100.0f * (ms - tc) / (ic - tc);
  valores[3][nZancadas] = pasoAlto[ms];
  ++nZancadas;
}

void SalarianEnVivo::detectar(int ahora) {
  if (msPendiente >= 0) {
    const int fin = std::min(ahora + 1, msPendiente + BUSQUEDA_CONTACTO);
    const int ic = buscarMinimo(pasoAlto, msPendiente + MARGEN_MS, fin, 10.0f, 4, false);
    if (ic >= 0) {
      registrar(tcPendiente, msPendiente, ic);
      icAnterior = ic;
      msPendiente = -1;
    } else if (ahora >= msPendiente + BUSQUEDA_CONTACTO) {
      msPendiente = -1;
    }
  }

  const float valor = pasoAlto[ahora];
  valle = std::min(valle, valor);
  if (valor > pico) {
    pico = valor;
    indicePico = ahora;
    basePico = valle;
  }
  if (pico - valor < 25.0f) return;
  if (pico >= 50.0f && pico - basePico >= 25.0f && indicePico - msAnterior >= SEPARACION_MS) {
    const int ms = indicePico;
    const int inicio = std::max({0, ms - BUSQUEDA_CONTACTO, msAnterior + 10, icAnterior + 1});
    msAnterior = ms;
    tcPendiente = buscarMinimo(pasoBajo, inicio, ms - MARGEN_MS, 3.0f, 5, true);
    msPendiente = tcPendiente >= 0 ? ms : -1;
  }
  valle = pico = basePico = valor;
  indicePico = ahora;
}

bool SalarianEnVivo::agregar(float giroDps, VentanaSalarian& ventana) {
  if (muestras >= MAX_MUESTRAS) return false;
  const int ahora = muestras++;
  // lfilter de [1, -1] / [1, -0.995^2], inicializado en equilibrio.
  const float alto = ahora ? (giroDps - entradaAnterior) + 0.990025f * pasoAlto[ahora - 1] : 0.0f;
  entradaAnterior = giroDps;
  pasoAlto[ahora] = alto;
  // SOS de butter(2, 30 Hz, fs=100 Hz); estado inicial cero porque alto[0] es cero.
  const float bajo = 0.3913357725f * alto + estadoBajo1;
  estadoBajo1 = 0.7826715450f * alto - 0.3695273774f * bajo + estadoBajo2;
  estadoBajo2 = 0.3913357725f * alto - 0.1958157127f * bajo;
  pasoBajo[ahora] = bajo;
  detectar(ahora);

  // La zancada pertenece a la ventana en que se confirma su IC de cierre.
  if (muestras % MUESTRAS_VENTANA != 0) return false;
  ventana.zancadas = static_cast<uint8_t>(nZancadas);
  for (int i = 0; i < 4; ++i) {
    auto* columna = valores[i];
    std::sort(columna, columna + nZancadas);
    ventana.caracteristicas[i] = nZancadas
        ? (columna[(nZancadas - 1) / 2] + columna[nZancadas / 2]) * 0.5f : 0.0f;
  }
  nZancadas = 0;
  return true;
}
