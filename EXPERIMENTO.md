# Experimento deste run

<!--
Este arquivo é impresso no início e no fim do log do Kaggle e no topo do
resumo do GitHub Actions. Atualize a seção "Run atual" a cada commit que
dispara um run e mova a anterior para o "Histórico" com o resultado.
Obs.: um push que muda SÓ arquivos .md não dispara o Kaggle (paths-ignore).
-->

## Run atual

**Branch:** lr-bloqueio-ramo
**Título:** Figuras de V1 (só diagnóstico, SO_FIGURAS_V1=1)

**Objetivo:** ver se o 118 (quase todo o R do treino) tem o padrão de
bloqueio de ramo direito em V1. No run anterior ele deu área terminal
negativa (-4,2) e QRS 75% negativo, ao contrário do 207 do treino (+24,2) e
dos R do teste (212, 231, 232). Morfologia do paciente ou erro de medição?

**O que muda em relação ao run anterior:**
- novo src/analysis/plot_v1.py: batimento mediano por paciente em MLII e V1
  (R: 118, 207, 212, 231, 232 e N do 212/231; L: 109, 207, 111, 214 e N do
  101/106), 4 batimentos individuais por caso e tabela com amplitudes,
  ordem das ondas e correlação com o 207 do treino (direta e invertida).
- SO_FIGURAS_V1=1 no run_pipeline.sh: roda só ingest + prepare + figuras e
  para (~25 min). Nenhum modelo é treinado. Voltar para 0 no próximo run.

**O que olhar no log e na saída:**
- tabela "V1 — BATIMENTO MEDIANO POR PACIENTE": 118 × 207 (corr direta e
  invertida; ordem das ondas; R e S em mV).
- benchmark_resultados/diag_v1/v1_modelos_R.png e v1_118_R.png.

## Histórico

- **Segunda derivação (V1): 60 features** — commit 7ebb977. Com V1: treino
  R 59% (124 sem V1), N 47% (SVDB sem V1); teste 82%. KAN (grid 3, 24 ép.):
  AAMI 91,7% / 60,9% (F caiu 68,6 → 34,8; 232: 172 S → V); 8 classes 36,3%;
  L 0,7% / 8,7%; **R 9,5% / 83,1%**. XGBoost AAMI **94,1% / 72,6%**
  (F 70,6/77,0), 8 classes 40,7%, mas L 0,1% e R 1,4%. RF AAMI 91,9% / 70,3%.
  diag_v1: no teste o R separa de N pela área terminal (AUC 0,99), no treino
  não (0,79): o 118 tem área terminal -4,2 e 75% negativo; o 207 (85 R) e os
  R do teste são típicos (+17 a +28). L: em V1 o N também é negativo (rS),
  só a largura separa. 111 min.
- **Linha de base de L/R (49 features, uma derivação)** — commit aa784b0.
  Derivações: channel_1 é V1 em 8 dos 9 pacientes de L/R (124 tem V4).
  KAN AAMI 90,8% / macro-F1 67,0% (config. 32-16, 33 épocas, ~100 KB);
  S 29,1/30,0; V 95,1/91,6; F 68,6/39,5. 8 classes: macro-F1 38,5%;
  L 0,3% recall / 7,0% precisão; R 1,1% / 5,4%. XGBoost AAMI 91,8% / 66,2%.
  L e R ~0 em todos os modelos. 106 min.
