# Experimento deste run

<!--
Este arquivo é impresso no início e no fim do log do Kaggle e no topo do
resumo do GitHub Actions. Atualize a seção "Run atual" a cada commit que
dispara um run e mova a anterior para o "Histórico" com o resultado.
Obs.: um push que muda SÓ arquivos .md não dispara o Kaggle (paths-ignore).
-->

## Run atual

**Branch:** lr-bloqueio-ramo
**Título:** Linha de base de L/R (49 features, uma derivação)

**Objetivo:** medir o ponto de partida das classes L e R antes de usar a
segunda derivação (channel_1). Mesmo código da svdb-treino com grade_copia
e rr_local; a única mudança é o log das derivações no ingest.

**O que muda em relação ao run anterior:**
- ingest grava data/raw/record_leads.json e imprime a derivação de cada canal.
- nenhuma mudança no modelo, nas features ou no split.

**O que olhar no log:**
- "DERIVAÇÕES POR REGISTRO": qual derivação é o channel_1 nos pacientes de
  L e R (109, 207, 111, 214, 118, 124, 212, 231, 232) e quais registros têm
  channel_0 diferente de MLII.
- relatório de 8 classes: recall e precisão de L e R (referência com 46
  features: L 0,5% / 5,1%; R 3,0% / 10,0%).
- AAMI sem marcapasso do KAN (referência: 87,0% acurácia, 59,5% macro-F1).

## Histórico

- (vazio: este é o primeiro run da branch)
