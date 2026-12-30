// =============================================================================
// medicao_esp32.ino — mede no ESP32 os modelos exportados pelo pipeline
// =============================================================================
// Um modelo por compilação (MODELO abaixo). Para cada um, o sketch mede:
//
//   1. Fidelidade: a previsão de cada uma das 400 amostras do dataset.h
//      (batimentos do TESTE inter-paciente, já padronizados) sai pela serial
//      como "P,<amostra>,<rótulo>,<previsão>". O scripts/verificar_esp32.py
//      compara essas previsões com as do Python, amostra por amostra.
//   2. Acurácia e matriz de confusão nessas 400 amostras (8 classes).
//   3. Tempo de inferência por batimento: REPETICOES passadas pelas 400
//      amostras, cada chamada medida em ciclos de CPU (média, mínimo e máximo).
//      A cópia da amostra para a RAM fica fora da medida.
//   4. Memória: tamanho do sketch (flash), heap livre e pilha livre mínima.
//      A flash e a RAM estática DO MODELO saem da diferença para o MODELO 0
//      (o mesmo sketch, sem modelo).
//
// Os headers (kan_model.h, xgboost_model.h, rf_model.h e dataset.h) vêm do
// pipeline (firmware/generated_headers, nos artefatos do run no GitHub
// Actions) e são copiados para esta pasta. Passo a passo: README.md.
// =============================================================================

// 0 = base (sem modelo), 1 = KAN, 2 = XGBoost, 3 = Random Forest,
// 4 = XGBoost pequeno (E3: xgboost_pequeno_model.h, do tamanho da KAN)
#ifndef MODELO
#define MODELO 1
#endif

// Passadas pelas 400 amostras na medida do tempo (10 x 400 = 4.000 chamadas)
#ifndef REPETICOES
#define REPETICOES 10
#endif

#include "dataset.h"

#if MODELO == 1
  #include "kan_model.h"
  static_assert(KAN_N_IN == NUM_FEATURES, "kan_model.h e dataset.h têm números de features diferentes");
  const char* NOME_MODELO = "KAN";
#elif MODELO == 2
  #include "xgboost_model.h"
  static_assert(XGB_N_FEATURES == NUM_FEATURES, "xgboost_model.h e dataset.h têm números de features diferentes");
  const char* NOME_MODELO = "XGBoost";
#elif MODELO == 3
  #include "rf_model.h"
  const char* NOME_MODELO = "RandomForest";
#elif MODELO == 4
  // E3: o XGBoost reduzido ao tamanho da KAN (src/models/xgb_pequeno.py)
  #include "xgboost_pequeno_model.h"
  static_assert(XGB_N_FEATURES == NUM_FEATURES, "xgboost_pequeno_model.h e dataset.h têm números de features diferentes");
  const char* NOME_MODELO = "XGBoost-pequeno";
#else
  const char* NOME_MODELO = "base";
  // Sem modelo: o resultado depende da entrada para o compilador não apagar o
  // laço. Serve de referência para a flash e a RAM do sketch sem modelo.
  int predict_from_array(const float* input) {
    float s = 0.0f;
    for (int j = 0; j < NUM_FEATURES; j++) s += input[j];
    return s > 0.0f ? 1 : 0;
  }
#endif

#ifndef CONFIG_ARDUINO_LOOP_STACK_SIZE
  #define CONFIG_ARDUINO_LOOP_STACK_SIZE 8192
#endif

static float amostra[NUM_FEATURES];
static int   matriz[NUM_CLASSES][NUM_CLASSES];
static int   previsao[NUM_SAMPLES];
volatile int sumidouro = 0;   // impede o compilador de descartar as previsões

static void carregar_amostra(int i) {
  for (int j = 0; j < NUM_FEATURES; j++) amostra[j] = pgm_read_float_near(&dataset[i][j]);
}

static int rotulo(int i) {
  return (int)pgm_read_dword_near(&labels[i]);
}

void setup() {
  Serial.begin(115200);
  delay(2000);   // tempo para abrir o monitor serial

  Serial.println();
  Serial.println("==============================================================");
  Serial.printf("MODELO: %s\n", NOME_MODELO);
  Serial.println("==============================================================");
  Serial.printf("Chip: %s rev %d | CPU %u MHz | flash %u bytes\n",
                ESP.getChipModel(), (int)ESP.getChipRevision(),
                (unsigned)ESP.getCpuFreqMHz(), (unsigned)ESP.getFlashChipSize());
  Serial.printf("Sketch: %u bytes | espaço livre para sketch: %u bytes\n",
                (unsigned)ESP.getSketchSize(), (unsigned)ESP.getFreeSketchSpace());
  Serial.printf("Heap: total %u | livre %u bytes\n",
                (unsigned)ESP.getHeapSize(), (unsigned)ESP.getFreeHeap());
  unsigned pilha_antes = (unsigned)uxTaskGetStackHighWaterMark(NULL);
  Serial.printf("Amostras: %d | features: %d | classes: %d\n", NUM_SAMPLES, NUM_FEATURES, NUM_CLASSES);

  // ---- 1 e 2: previsões, acurácia e matriz de confusão ----
  Serial.println("\n# previsões (P,amostra,rótulo,previsão)");
  int acertos = 0;
  for (int i = 0; i < NUM_SAMPLES; i++) {
    carregar_amostra(i);
    int p = predict_from_array(amostra);
    int r = rotulo(i);
    previsao[i] = p;
    if (p >= 0 && p < NUM_CLASSES && r >= 0 && r < NUM_CLASSES) matriz[r][p]++;
    if (p == r) acertos++;
    Serial.printf("P,%d,%d,%d\n", i, r, p);
  }
  float acuracia = 100.0f * acertos / NUM_SAMPLES;
  Serial.printf("\nAcurácia nas %d amostras: %.2f%% (%d acertos)\n", NUM_SAMPLES, acuracia, acertos);

  Serial.println("\nMatriz de confusão (linhas = verdadeiro, colunas = previsto):");
  Serial.print("      ");
  for (int c = 0; c < NUM_CLASSES; c++) Serial.printf("%6s", CLASS_NAMES_DS[c]);
  Serial.println();
  for (int r = 0; r < NUM_CLASSES; r++) {
    Serial.printf("%6s", CLASS_NAMES_DS[r]);
    for (int c = 0; c < NUM_CLASSES; c++) Serial.printf("%6d", matriz[r][c]);
    Serial.println();
  }

  // Impressão digital das previsões: muda se qualquer previsão mudar
  uint32_t hash = 2166136261u;
  for (int i = 0; i < NUM_SAMPLES; i++) { hash ^= (uint32_t)previsao[i]; hash *= 16777619u; }
  Serial.printf("Impressão digital das previsões (FNV-1a): %08lx\n", (unsigned long)hash);

  // ---- 3: tempo por batimento ----
  uint32_t mhz = ESP.getCpuFreqMHz();
  uint64_t total = 0;
  uint32_t minimo = 0xFFFFFFFFu, maximo = 0;
  for (int rep = 0; rep < REPETICOES; rep++) {
    for (int i = 0; i < NUM_SAMPLES; i++) {
      carregar_amostra(i);
      uint32_t t0 = ESP.getCycleCount();
      int p = predict_from_array(amostra);
      uint32_t dt = ESP.getCycleCount() - t0;
      sumidouro += p;
      total += dt;
      if (dt < minimo) minimo = dt;
      if (dt > maximo) maximo = dt;
    }
  }
  uint32_t n = (uint32_t)REPETICOES * NUM_SAMPLES;
  float medio_us = (float)total / n / mhz;
  float min_us = (float)minimo / mhz, max_us = (float)maximo / mhz;
  Serial.printf("\nTempo por batimento (%u chamadas, %u MHz): médio %.1f us | mínimo %.1f us | máximo %.1f us\n",
                (unsigned)n, (unsigned)mhz, medio_us, min_us, max_us);

  // ---- 4: memória ----
  unsigned pilha_depois = (unsigned)uxTaskGetStackHighWaterMark(NULL);
  Serial.printf("Heap livre: %u bytes (mínimo desde o boot: %u)\n",
                (unsigned)ESP.getFreeHeap(), (unsigned)ESP.getMinFreeHeap());
  Serial.printf("Pilha do loop: %u bytes | livre mínima antes das previsões: %u | depois: %u\n",
                (unsigned)CONFIG_ARDUINO_LOOP_STACK_SIZE, pilha_antes, pilha_depois);

  Serial.printf("\nRESUMO,%s,acuracia=%.2f,tempo_medio_us=%.1f,tempo_min_us=%.1f,tempo_max_us=%.1f,"
                "sketch_bytes=%u,heap_livre=%u,pilha_livre_min=%u,digital=%08lx\n",
                NOME_MODELO, acuracia, medio_us, min_us, max_us,
                (unsigned)ESP.getSketchSize(), (unsigned)ESP.getFreeHeap(), pilha_depois,
                (unsigned long)hash);
  Serial.println("FIM");
}

void loop() {
  delay(1000);
}
