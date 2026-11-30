# Experimento deste run

<!--
Este arquivo é impresso no início e no fim do log do Kaggle e no topo do
resumo do GitHub Actions. Atualize a seção "Run atual" a cada commit que
dispara um run e mova a anterior para o "Histórico" com o resultado.
Obs.: um push que muda SÓ arquivos .md não dispara o Kaggle (paths-ignore).
-->

## Run atual

**Branch:** correcoes-consolidadas (commit sobre c999743)
**Título:** Corte das caudas das features para a grade do KAN

**Objetivo:** o KAN não aproveita os escores de Huang que o XGBoost usou
(R 7,3% contra 57,6%). A grade das splines fica nos quantis do treino mas vai
até o mínimo e o máximo; com grid 5, o último intervalo cobre do percentil 80
ao maior valor. Um extremo estica esse intervalo e a cauda (onde estão os R e
os L nesses escores) cai num trecho só.

**O que muda em relação ao run anterior (c999743):**
- Depois do StandardScaler, cada feature é cortada nos percentis 0,5 e 99,5
  do treino da fase (fase 1: 20 pacientes; final: 24). Validação e teste
  usam os limites do treino. CORTE_PCT=0 desliga.
- Log novo "Caudas no treino escalonado": as 10 features em que o extremo
  mais estica a ponta da grade.
- scaler.h ganha SCALER_CLIP_LO/HI (no ESP32: clamp depois da padronização).

**O que olhar no log:**
- "Caudas no treino escalonado": se os escores de Huang [63-65] aparecem.
- KAN: L e R nas 8 classes; AAMI contra 92,4% / 71,4%.
- XGBoost e RF devem ficar praticamente iguais (80,7% e 80,2%).

## Histórico

- **Correções consolidadas (66 features)** — commit c999743. KAN (sem pesos
  de FN, 32-16, grid 5, 17 épocas): AAMI 92,4% / 71,4% (antes 60,7%);
  S 66,7/55,0 (232: 10,0 -> 65,9%); V 93,1/86,1; F 79,4/26,7 (847 falsos F).
  8 classes 75,6% / 44,6%; L 0,0%, R 7,3%. XGBoost 94,2% / 80,7% (S 86,7/53,4;
  V 97,1/92,6; F 76,0/57,1); 8 classes R 57,6% (+P 94,3%), L 0,2%. RF 94,3 /
  80,2. CNN1D 88,1 / 62,0 (232: 0,8%). Escores de Huang no teste (mediana):
  N×L  N -90 | L +9 | R -220. 84 min.

- **Linha de base de Huang et al. (2014) + KAN determinístico** — commit
  08b37e9. Huang A+B (RR em s), comitê no DS2: R Se 88,5% / +P 95,9%
  (artigo 92,8 / 88,8); L 37,7% / 19,2% (artigo 91,4 / 37,3); N×R sozinho
  R 99,1 / 95,6. Só MLII: R 57,7 / 40,2. N×L (centroide) é o elo fraco:
  62,4% contra 91,4% (214: 24,6%); sensível à unidade do RR (29,8% em
  amostras). XGBoost repetiu 94,09 / 72,65 (features iguais). KAN grid 3,
  24 épocas: AAMI 91,7% / 60,7% (S 25,4/25,8; V 95,3/86,0; F 34,3/28,5);
  8 classes 74,1% / 36,2%; L 0,7%, R 9,3%. Impressão digital fase 1 grid 3
  0.7988975597, fase 2 0.8014353780. RF (semente fixa) 91,8 / 69,7.
  130 min.

- **Revisão do código: leave-one-patient-out de L/R** — commit 978c0f2.
  LOPO (XGBoost, com V1): todas 0–0,2%; absolutas 0–15% (207 R); relativas
  0% -> a normalização por paciente NÃO esconde L/R; o modelo memoriza os
  pacientes. Sem o 118, 39% dos R dele viram L (largo, mas sem saber o ramo).
  plot_v1: o 118 NÃO tem polaridade trocada (corr 0,38 / -0,38) e tem R
  depois do S em V1, com S profundo (-1,11 mV) e R cedo (+11 ms); a feature
  "área dos últimos 40 ms" cai no S. Critério AHA (tempo até o pico do R em
  V1 > 50 ms) cobriria o 118. KAN não determinístico: mesma entrada, época 1
  difere na 3ª casa; grid 3 com 38 épocas (antes 24): AAMI 92,4% / 58,1%
  (antes 91,7 / 60,9). XGBoost idêntico (94,1 / 72,6). CNN1D com a cópia do
  melhor estado: 60,7% (antes 58,5). B -> f (~2.000) = paciente 102 (V5/V2,
  como o 104). 118 min.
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
