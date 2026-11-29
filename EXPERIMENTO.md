# Experimento deste run

<!--
Este arquivo é impresso no início e no fim do log do Kaggle e no topo do
resumo do GitHub Actions. Atualize a seção "Run atual" a cada commit que
dispara um run e mova a anterior para o "Histórico" com o resultado.
Obs.: um push que muda SÓ arquivos .md não dispara o Kaggle (paths-ignore).
-->

## Run atual

**Branch:** lr-bloqueio-ramo
**Título:** Segunda derivação (V1): 60 features

**Objetivo:** melhorar L e R com a 2ª derivação. Em V1 o bloqueio de ramo
direito tem rSR' (R terminal) e o esquerdo tem QS/rS largo, negativo.

**O que muda em relação ao run anterior:**
- prepare mantém o channel_1 só quando é V1 (decisão 1b); nos outros
  registros (100, 123 com V5; 103, 117 com V2; 124 com V4; 102, 104, 114)
  e em toda a SVDB (decisão 2a) ele vira NaN. amp_ref_1 por paciente.
- 114: canais trocados (channel_0 passa a ser MLII). Muda um pouco o
  channel_0 de um paciente de treino em relação à linha de base.
- augment: mesma transformação nos dois canais; o channel_0 aumentado é
  idêntico ao da linha de base (sorteios do canal 1 em RNG separado).
- 11 features novas [49-59]: largura do QRS em V1, largura combinada
  MLII+V1, maior largura, área, R e S máximos, nº de picos positivos
  (rSR'), posição do R, área dos últimos 40 ms, fração da energia na 2ª
  metade, fração negativa. Sem V1: mediana do treino (sem coluna indicadora).
- diagnóstico novo (diag_v1) e matriz de confusão de 8 classes no benchmark.

**O que olhar no log:**
- "Batimentos COM V1": % por classe em cada split (R do treino perde o 124).
- diag_v1: AUC das features de V1 contra N, no treino e no teste, e as
  medianas por paciente (118 × 212/231/232 no R; 109/207 × 111/214 no L).
- 8 classes: recall/precisão de L e R e a matriz de confusão (para onde vão).
- AAMI sem marcapasso: não pode piorar muito (S, sobretudo, por causa da SVDB).
- a configuração escolhida na fase 1 (no run anterior foi 32-16).

## Histórico

- **Linha de base de L/R (49 features, uma derivação)** — commit aa784b0.
  Derivações: channel_1 é V1 em 8 dos 9 pacientes de L/R (124 tem V4).
  KAN AAMI 90,8% / macro-F1 67,0% (config. 32-16, 33 épocas, ~100 KB);
  S 29,1/30,0; V 95,1/91,6; F 68,6/39,5. 8 classes: macro-F1 38,5%;
  L 0,3% recall / 7,0% precisão; R 1,1% / 5,4%. XGBoost AAMI 91,8% / 66,2%.
  L e R ~0 em todos os modelos. 106 min.
