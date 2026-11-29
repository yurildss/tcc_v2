# Experimento deste run

<!--
Este arquivo é impresso no início e no fim do log do Kaggle e no topo do
resumo do GitHub Actions. Atualize a seção "Run atual" a cada commit que
dispara um run e mova a anterior para o "Histórico" com o resultado.
Obs.: um push que muda SÓ arquivos .md não dispara o Kaggle (paths-ignore).
-->

## Run atual

**Branch:** lr-bloqueio-ramo
**Título:** Revisão do código: diagnóstico leave-one-patient-out de L/R

**Objetivo:** testar a principal suspeita da revisão sem usar o teste: as
features relativas ao paciente (RR / rr_ref, amplitudes, FFT e wavelet /
amp_ref...) fazem o batimento dominante de um paciente parecer N. No log,
falham justamente as classes que dominam o próprio paciente (L, R, B e o S
do 232); as ectópicas isoladas (V, S dos outros, F do 213) funcionam.

**O que muda em relação ao run anterior:**
- src/analysis/lopo_lr.py: deixa 109, 207, 118 e 124 de fora um por vez,
  treina XGBoost com o resto e mede o recall de L/R do paciente de fora com
  3 conjuntos de features (todas, absolutas, relativas ao paciente).
- benchmark: CNN1D/LSTM guardavam a referência do state_dict (o "melhor"
  era sempre a última época); agora copiam. RandomForest com random_state.
  KAN e XGBoost não mudam.
- SO_FIGURAS_V1 volta a 0 (pipeline completo); as figuras de V1 também
  saem na etapa 5.5.

**O que olhar no log:**
- "LEAVE-ONE-PATIENT-OUT": recall de L/R com "todas" × "absolutas" ×
  "relativas". Absolutas bem acima de todas => a normalização esconde L/R.
- tabela e figuras de V1 (118 × 207).
- KAN e XGBoost devem repetir o run de V1 (mesma entrada); CNN/LSTM/RF mudam.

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
