// =============================================================================
// teste_serial_esp32.ino — o teste inteiro rodando no ESP32, pela serial
// =============================================================================
// O PC (scripts/teste_serial_esp32.py) manda as features de cada batimento do
// teste; o ESP32 roda o modelo e devolve a classe prevista e o tempo da
// inferência. O PC junta as previsões e calcula as métricas do TCC (AAMI e 8
// classes) com as previsões FEITAS NA PLACA, e confere batimento por batimento
// contra o Python.
//
// Protocolo (binário, little-endian, como o ESP32 e o PC):
//   PC  -> ESP32 : '?'                          pedido de identificação
//   ESP32 -> PC  : "PRONTO,<modelo>,<n_features>,<max_lote>,<MHz>\n"
//   PC  -> ESP32 : 0xAA 0x55 <n> + n x n_features float32   (lote de n batimentos)
//   ESP32 -> PC  : 0xCC <n> + n x (classe uint8 + ciclos uint32)
//   ESP32 -> PC  : 0xEE <código>                lote inválido (o PC reenvia)
//
// Um modelo por compilação (MODELO abaixo). Passo a passo: README.md.
// =============================================================================

// 1 = KAN, 2 = XGBoost, 4 = XGBoost pequeno (E3, xgboost_pequeno_model.h)
#ifndef MODELO
#define MODELO 1
#endif

#define BAUD      921600
#define MAX_LOTE  16

#if MODELO == 1
  #include "kan_model.h"
  #define N_FEAT KAN_N_IN
  const char* NOME_MODELO = "KAN";
#elif MODELO == 2
  #include "xgboost_model.h"
  #define N_FEAT XGB_N_FEATURES
  const char* NOME_MODELO = "XGBoost";
#elif MODELO == 4
  #include "xgboost_pequeno_model.h"
  #define N_FEAT XGB_N_FEATURES
  const char* NOME_MODELO = "XGBoost-pequeno";
#else
  #error "MODELO deve ser 1 (KAN), 2 (XGBoost) ou 4 (XGBoost pequeno)"
#endif

static float   lote[MAX_LOTE][N_FEAT];
static uint8_t resposta[2 + 5 * MAX_LOTE];

void setup() {
  Serial.setRxBufferSize(MAX_LOTE * N_FEAT * 4 + 64);   // cabe um lote inteiro
  Serial.begin(BAUD);
  Serial.setTimeout(2000);
}

static void erro(uint8_t codigo) {
  uint8_t e[2] = {0xEE, codigo};
  Serial.write(e, 2);
}

void loop() {
  if (!Serial.available()) return;
  int b = Serial.read();

  if (b == '?') {
    Serial.printf("PRONTO,%s,%d,%d,%u\n", NOME_MODELO, N_FEAT, MAX_LOTE, (unsigned)ESP.getCpuFreqMHz());
    return;
  }
  if (b != 0xAA) return;                       // fora de sincronia: descarta
  uint8_t cab[2];
  if (Serial.readBytes(cab, 2) != 2 || cab[0] != 0x55) { erro(1); return; }
  int n = cab[1];
  if (n < 1 || n > MAX_LOTE) { erro(2); return; }
  size_t bytes = (size_t)n * N_FEAT * sizeof(float);
  if (Serial.readBytes((uint8_t*)lote, bytes) != bytes) { erro(3); return; }

  resposta[0] = 0xCC;
  resposta[1] = (uint8_t)n;
  for (int k = 0; k < n; k++) {
    uint32_t t0 = ESP.getCycleCount();
    int p = predict_from_array(lote[k]);
    uint32_t dt = ESP.getCycleCount() - t0;
    uint8_t* r = &resposta[2 + 5 * k];
    r[0] = (uint8_t)p;
    memcpy(&r[1], &dt, 4);
  }
  Serial.write(resposta, 2 + 5 * n);
}
