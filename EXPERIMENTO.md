# Experimento deste run

<!--
Este arquivo é impresso no início e no fim do log do Kaggle e no topo do
resumo do GitHub Actions. Atualize a seção "Run atual" a cada commit que
dispara um run e mova a anterior para o "Histórico" com o resultado.
Obs.: um push que muda SÓ arquivos .md não dispara o Kaggle (paths-ignore).
-->

## Run atual

**Branch:** lr-bloqueio-ramo
**Título:** Linha de base de Huang et al. (2014) para N/L/R + KAN determinístico

**Objetivo:** reproduzir o único trabalho que acerta L e R no mesmo
DS1/DS2 (Huang et al. 2014, BioMed Eng OnLine 13:72: L Se 91,4% / +P 37,3%;
R Se 92,8% / +P 88,8%). Se o nosso pipeline de dados chegar perto disso com
2 derivações, o caminho para L/R está validado; se não, há defeito nos dados.
Também tornar o KAN reprodutível (no run anterior a mesma entrada deu
época 24 x 38 e ~3 pontos de macro-F1 AAMI de diferença).

**O que muda em relação ao run anterior:**
- prepare guarda o channel_1 bruto de TODOS os registros do MIT-BIH (antes
  era NaN fora de V1) e grava data/processed/canal1_derivacao.json; extract
  e augment só tratam como V1 o que é V1. Features e sintéticos do modelo
  idênticos aos de antes (conferido com dados sintéticos, arquivo a arquivo).
- src/analysis/huang_lr.py (etapa 5.5): janela de 200 amostras por
  derivação, z-score, centroide N×L, ICA + LDA ponderado N×R, SVM linear L×R,
  voto. Derivação A e A+B; RR em segundos e em amostras (o artigo não define).
  Parâmetros do artigo, nada ajustado no teste.
- KAN: threads fixas (KAN_THREADS=4), MKL_CBWR=COMPATIBLE, algoritmos
  determinísticos do PyTorch, CPU e "impressão digital" (loss da época 1 com
  10 casas) no log.

**O que olhar no log:**
- "LINHA DE BASE — Huang": derivação A+B, comitê e por paciente (111, 214,
  212, 231, 232) contra os números do artigo impressos ao lado.
- Teste local (cortes antigos, só derivação A): N×R reproduziu o artigo
  (R Se 49,5 / +P 43,0 / N 93,8 contra 48,1 / 43,8 / 94,1); N×L não
  (L Se 5,0 contra 32,4).
- "determinismo:" e "[impressão digital]" nas fases 1 e 2.

## Histórico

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
