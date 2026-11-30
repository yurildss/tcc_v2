# Experimento deste run

<!--
Este arquivo é impresso no início e no fim do log do Kaggle e no topo do
resumo do GitHub Actions. Atualize a seção "Run atual" a cada commit que
dispara um run e mova a anterior para o "Histórico" com o resultado.
Obs.: um push que muda SÓ arquivos .md não dispara o Kaggle (paths-ignore).
-->

## Run atual

**Branch:** correcoes-consolidadas (a partir da lr-bloqueio-ramo, commit 08b37e9)
**Título:** Todas as correções conhecidas num run só (66 features)

**Objetivo:** juntar numa branch todos os defeitos de implementação achados
na revisão e nos últimos runs, mais as features que a literatura e os dados
indicam. Foco: AAMI (S e F) e, nas 8 classes, L e R.

**O que muda em relação ao run anterior (08b37e9):**
- RR relativo pela MÉDIA, não pela mediana [0-1] e [46-48] (paciente e
  local). No 232 (~80% A) a mediana é o RR do próprio A e o RR relativo dava
  ~1. Escolha feita SÓ com o DS1 (validação cruzada por paciente, XGBoost,
  cortes antigos): Se S 48,2 -> 54,8%, +P 37,7 -> 40,1%. Retirar o RR em
  segundos ajudava o S do teste, mas não no DS1: fica (não escolher pelo teste).
- Onda P [40-42]: a janela ia do pico anterior até o QRS e pegava a onda T
  ("P presente" = 1 em 96%). Agora: 250 ms a 20 ms antes do início do QRS;
  features = intervalo P -> QRS (s), amplitude da P, variância da janela.
- Features duplicadas [43-44] (cópias exatas de 18 e 23) substituídas por:
  largura do QRS pela inclinação em MLII e duração do S terminal em MLII.
- V1 [60-62] (critérios AHA): tempo até o pico do R em V1, largura do QRS
  em V1 pela inclinação e largura combinada MLII+V1 pela inclinação.
- [63-65] escores lineares de Huang et al. (2014): N×L, N×R, L×R. Um
  projetor por fase, ajustado só nos batimentos originais de treino; viram
  uma matriz 3×401 (huang_proj.npz). A linha de base deles achou 88,5% dos
  R do teste, contra 9% do KAN.
- Augment: o "timeshift" só somava uma constante ao sample # (batimento
  idêntico ao original em ~1/5 dos casos). Virou esticamento no tempo
  (±6%, RR e morfologia). L passa a ter augmentation (3.947 -> 8.075).
  O canal 1 de qualquer derivação recebe a mesma transformação.
- huang_lr (diagnóstico): só A+B com RR em segundos (~3 min em vez de 14).

**O que olhar no log:**
- KAN, AAMI sem marcapasso: S (232 e demais) e F (213), contra 91,7% /
  60,7% do run anterior; nas 8 classes, L e R.
- XGBoost: comparar com 94,1% / 72,6%.
- "Escores de Huang": medianas por classe no teste (L alto no N×L, R alto
  no N×R e no L×R).
- Teste local (sintético) passou do prepare ao export com 66 features.

## Histórico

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
