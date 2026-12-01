# Experimento deste run

<!--
Este arquivo é impresso no início e no fim do log do Kaggle e no topo do
resumo do GitHub Actions. Atualize a seção "Run atual" a cada commit que
dispara um run e mova a anterior para o "Histórico" com o resultado.
Obs.: um push que muda SÓ arquivos .md não dispara o Kaggle (paths-ignore).
-->

## Run atual

**Branch:** correcoes-consolidadas
**Título:** Melhorias do KAN escolhidas por validação cruzada: destilação do
XGBoost, comitê e 2 sementes por grupo

**Objetivo:** diminuir a distância para o XGBoost (77,0% contra 66,8% ± 2,2 do
KAN) sem usar o teste. Pelo macro-F1 de cada classe, a distância vem quase toda
do F (5,6 pontos), depois do S (2,4), do V (1,5) e do N (0,6).

**O que muda em relação a b58785ca8:**
- Destilação (src/models/professor.py): o KAN aprende também com as
  probabilidades do XGBoost do benchmark (mesmos hiperparâmetros e features).
  Cada probabilidade vem de um XGBoost que não viu o paciente da linha: 5
  grupos de pacientes para a fase 2 e as sementes; na validação cruzada, para
  o grupo de fora k, só os outros 4 grupos (o grupo k não entra em nada que
  treina o KAN que o avalia; 20 ajustes). Perda: (1 - alfa) x perda original +
  alfa x KL(professor || KAN) + regularização, T = 1. Sem destilação, a perda
  e a ordem dos lotes são as de antes (impressões digitais conferidas).
- Validação cruzada: 4 candidatas, todas 16-8 (17.472 parâmetros): menor
  (16-8), menor sem pesos de FN, menor + destilação 50%, menor + destilação
  90%. 2 sementes por grupo (antes 1). Épocas 5, 10, ..., 40 (antes a partir
  de 10; a escolhida foi a 10, na borda). A base e a "sem pesos de FN" (32-16)
  saem: em b58785ca8 ficaram a até 2 pontos e a regra escolheu a 16-8.
- O professor aparece na validação cruzada (só registro): KAN e XGBoost no
  mesmo protocolo, sem o teste.
- Comitê: logits médios de KANs de sementes diferentes. Sementes no teste: 6
  (0 a 5), e os comitês 0+1+2 e 3+4+5 (só registro).

**Regras de decisão (definidas ANTES do run; o teste não decide):**
1. Destilação: a melhor linha (configuração x época) com destilação contra a
   melhor sem, pelo macro-F1 AAMI médio das 2 sementes; adotada se superar por
   >= 1 ponto. Senão, só as sem destilação concorrem (e vice-versa).
2. Entre as que concorrem: a melhor; entre as que ficam a até 2 pontos dela, a
   de menos parâmetros (aqui todas iguais) e, nela, a melhor época.
3. Comitê de 3: adotado se, na escolhida, os logits médios das 2 sementes
   superarem a média delas sozinhas em >= 1 ponto. Se adotado, o próximo patch
   exporta os 3 KANs para o ESP32 (~175 KB de flash) e o benchmark mostra o
   comitê como KAN principal; só depois vem o run final.
4. Ajuste de S e F: como antes (>= 1 ponto), no modelo adotado.

**Ressalvas:** o F do DS1 vem quase todo do 208, então a validação cruzada mal
mede o F, justamente onde a destilação pode ajudar. Escolher entre 4
configurações x 8 épocas tem algum otimismo de seleção, menor com 2 sementes.

**O que olhar no log:**
- Linha do professor na validação cruzada; tabela da validação cruzada (4 x 8
  linhas); linha "Destilação: ..."; tabela do comitê; ponto de operação.
- Teste (só registro): KAN, 6 sementes, comitês 0+1+2 e 3+4+5; RF e XGBoost.
- Tempo esperado: ~4h40 (validação cruzada ~3h40: 4 x 2 x 5 treinos de ~5,5
  min; professor ~10 min; sementes ~20 min). Limite do job: 5h50.

## Histórico

- **Run final (FINAL=1): CNN1D e LSTM no benchmark** — disparo manual (final =
  true) no commit b0fc55409, código de b58785ca8. Cache lido (chave
  f49c8712413a5704). Conferências OK: as 20 impressões digitais, a tabela da
  fase 1, o teste do KAN (90,7 / 66,9), do XGBoost (95,4 / 77,0) e do RF
  (93,8 / 77,8), as 5 sementes (66,8 ± 2,2) e a variação das árvores
  repetiram b58785ca8 exatamente. Novos (só registro; uma execução cada, 30
  épocas): CNN1D AAMI 91,1% / 64,4% (S 27,0/45,8; V 98,4/74,1; F 68,8/31,7);
  LSTM 83,1% / 51,1% (S 21,6/25,7; V 87,3/69,6; F 42,5/7,6). São os mesmos
  de ba628c79a: as features não mudaram desde lá. 8 classes (Acc /
  macro-F1): KAN 75,0 / 42,6; XGBoost 79,1 / 47,0; RF 75,7 / 44,9; CNN1D
  80,9 / 46,8; LSTM 66,7 / 34,3. AAMI com todos os registros (macro-F1): KAN
  71,1; XGBoost 76,0; RF 77,9; CNN1D 67,8; LSTM 50,2. Modelo salvo em Python
  / inferência na CPU do Kaggle: KAN 93 KB / 0,070 ms; XGBoost 1.390 KB /
  0,008 ms; RF 9.188 KB / 0,003 ms; CNN1D 147 KB / 0,014 ms; LSTM 72 KB /
  0,156 ms. Headers: KAN 229 KB de texto (~58 KB de flash), XGBoost 1.415
  KB, RF 11.982 KB. 155 min: extração 7, diagnóstico 1, fase 1 115 (a mesma
  conta de b58785ca8 levou 101: a máquina variou ~13%), fase 2 3, benchmark
  13, sementes 16.

- **Fase 1 por validação cruzada por paciente + ponto de operação de S e F** —
  commit b58785ca8. Cache lido (chave f49c8712413a5704), etapas 1-4 puladas.
  Grupos (N/S/V/F originais do MIT-BIH): 0 = 104 109 114 201 215
  (883/43/443/9); 1 = 106 115 118 203 220 (1.025/190/980/1); 2 = 107 116 124
  205 223 (917/78/700/30); 3 = 108 119 207 208 230 (902/110/1.559/374); 4 =
  101 112 122 209 (1.254/388/1/0). Validação cruzada (21.812 batimentos,
  macro-F1 AAMI N/S/V/F, melhor época de cada): sem pesos de FN 61,0% (época
  40), menor (16-8) 59,8% (época 10), base 59,2% (época 10). As três ficam a
  até 2 pontos -> escolhida a menor (16-8) com 10 épocas (a mesma
  configuração de antes; a validação antiga tinha dado 39 épocas). Ajuste de
  S e F NÃO adotado: o melhor (b_S = +0,5, b_F = 0) sobe 0,2 ponto (regra:
  >= 1). A validação cruzada não mede o F: 374 dos 414 F são do grupo 3 (208);
  quando ele sai, o KAN acha 9% dos F. Teste (só registro): semente 0 AAMI
  90,7% / 66,9% (S 81,2/46,2; V 91,9/87,4; F 80,4/14,3); 8 classes 75,0% /
  42,6% (L 0,1%, R 13,7%). 5 sementes: 66,9 | 68,5 | 65,5 | 69,1 | 63,8 ->
  66,8 ± 2,2 (64-69), antes 65,7 ± 4,0 (62-71). Acc 91,3 ± 1,0; S Se 74,5 ±
  8,1 / +P 46,1 ± 5,2; V Se 91,3 ± 0,7 / +P 87,9 ± 4,5; F Se 75,2 ± 8,1 / +P
  15,3 ± 2,2 (falsos F 1.379 a 1.872, antes 1.006 a 3.397); R 20,5 ± 10,3; L
  0,2. Árvores entre sementes: RF 77,9 ± 1,4 (76-80), XGBoost sub. 78,9 ± 0,8
  (78-80). Leitura: a média é a mesma (+1,1 ponto, t de Welch p = 0,61); o
  desvio caiu de 4,0 para 2,2 e os falsos F ficaram estáveis, mas com 5
  sementes a queda do desvio não se confirma (F(4,4) = 3,3, p = 0,14). A
  distância para as árvores (~11 pontos) é maior que o ruído e vem do F: +P F
  15 contra 79 do RF; dos falsos F da semente 0, 1.388 são N e 279 são L. A
  época 10 está na borda da grade (10-40). KAN ~58 KB de flash. 126 min:
  extração 7, diagnóstico 1, fase 1 101, fase 2 3, benchmark 1, sementes 14.

- **Versões fixadas + 5 sementes do KAN** — commit 392c3a243 (versões em
  d0adab945). wfdb 5.12.0, physionet 0.11.0, micromlgen 1.1.28, pykan
  ecde4ec: números principais IGUAIS a e8641ac86 (7 impressões digitais,
  fase 1, KAN 93,4 / 70,7, KAN F-aj 94,1 / 72,8, XGBoost 95,4 / 77,0, RF
  93,8 / 77,8). Cache novo (chave f49c8712413a5704; 3 chaves no dataset).
  SEMENTES 0-4 (mesma configuração "menor 16-8", 39 épocas), teste AAMI sem
  marcapasso, macro-F1: 70,7 | 65,7 | 68,4 | 61,9 | 61,7 -> 65,7 ± 4,0
  (62-71). A semente 0, o modelo principal, foi a MELHOR das 5. Acc 90,9 ±
  1,8; S Se 67,0 ± 9,7 / +P 49,2 ± 3,9; V Se 93,2 ± 1,1 / +P 82,7 ± 7,5; F Se
  72,3 ± 19,3 / +P 14,4 ± 6,8 (falsos F 1.006 a 3.397); R (8 classes) 30,3 ±
  10,7; L 0. KAN F-aj (registro): 67,1 ± 4,7, acima do sem ajuste em 4 de 5
  sementes. Leitura: as diferenças entre os runs desde c999743 (71,4 / 65,4 /
  70,7 / 66,8) cabem dentro da variação entre sementes; um run único não
  mede ganhos menores que ~8 pontos (2 desvios). 151 min: ingest 11, prepare
  9, augment 14, extração 17, diagnóstico 2, fase 1 65, fase 2 7, sementes 26.

- **Ajuste do logit de F escolhido na validação (só registro)** — commit
  e8641ac86. Regra definida antes do run: adota se b != 0 e o macro-F1 AAMI
  de 4 classes na validação subir >= 2 pontos. Validação: b = -1,0 e
  59,9% -> 60,1% (+0,2). NÃO adotado. A validação não mede o F: sem ajuste o
  KAN acha 1 dos 16 F (Se 6,2%), então só os falsos F mudam (120 -> 65 com
  b = -1). Teste (só registro, não decide): KAN F-aj 94,1% / 72,8% (F
  68,0/31,2; 582 falsos F, antes 1.006) contra 93,4% / 70,7%. O resto saiu
  idêntico a fcd18667e (7 impressões digitais, fase 1, KAN, XGBoost, RF).
  Cache: o wfdb passou de 5.11.0 para 5.12.0 no Kaggle, a chave mudou
  (d68c27507738c68f) e a extração rodou de novo, com as mesmas features.
  132 min (extração completa; fase 1 70).

- **Escores de Huang de volta + falsos F na fase 1** — commits 5380060f0 e
  fcd18667e (CI: log do Kaggle no log do job). Conferência do cache: features
  lidas do cache (chave 39282cea1bcf4b80) e TUDO igual a ba628c79a: as 7
  impressões digitais, a tabela da fase 1, KAN 93,4% / 70,7%, XGBoost 95,4% /
  77,0%, RF 93,8% / 77,8%. 72 min (antes 140): extração 7 (Huang), diagnóstico
  1, fase 1 57, fase 2 7, benchmark 1. Falsos F na validação, na época
  escolhida: menor (16-8) 120 | reg. forte 167 | sem entropia 169 | base 238 |
  sem pesos de FN 241 | grid 3 414 (a validação tem 16 F). A escolhida já é
  a de menos falsos F: mudar a regra da fase 1 não mudaria nada.

- **KAN sem os escores de Huang (63 features)** — commit 9804d628e. Regra
  definida antes do run: sem Huang, a melhor configuração precisava de
  >= 76,4% na validação; deu 76,0% (reg. forte). Todas as 6 pioraram: base
  77,4 -> 75,8 | menor 78,4 -> 75,7 | grid 3 75,1 -> 73,6 | reg. forte
  77,6 -> 76,0 | sem entropia 77,5 -> 75,4 | sem pesos de FN 76,7 -> 75,8.
  Decisão: os escores FICAM. Teste (só registro): KAN 91,2% / 66,8% (menor
  16-8, 10 épocas; S 69,0/49,5; V 94,2/86,7; F 68,6/14,6 com 1.560 falsos F);
  XGBoost 94,1 / 79,9 (S 84,3/51,8; F 72,7/55,7); RF 93,7 / 76,6. Cache das
  features criado (chave 39282cea1bcf4b80, 201 MB). 111 min: ingest 11,
  prepare 9, augment 13, extração 11, diagnóstico 2, fase 1 60, fase 2 3,
  benchmark 1.

- **Escores de Huang do treino fora da amostra** — commit ba628c79a.
  Hipótese não confirmada: fora da amostra, os escores dos pacientes de
  treino saem INVERTIDOS para L e R (L×R: L +0,33, R -0,53; dentro da
  amostra L -1,23, R +1,38; teste L -0,53, R +0,68. N×L: L -682 fora, +54
  dentro, +9 no teste). Com 2-3 pacientes por classe, o projetor ajustado
  sem um paciente não generaliza para ele (o mesmo que o LOPO mostrou).
  Fase 1 escolheu "menor (16-8)", 39 épocas (val 78,4%). KAN AAMI 93,4% /
  70,7%: S 70,6/51,0 (232: 75,1%); V 94,8/90,3; F 74,7/22,4 (1.006 falsos
  F: 222 341, 234 185, 202 140). 8 classes 78,3% / 48,1%: L 0,0%, R 26,6%
  (+P 78,5%). XGBoost 95,4 / 77,0 (S 87,3/56,5; F 77,3/33,4), R 1,3%
  (antes 57,6%). RF 93,8 / 77,8. CNN1D 91,1 / 64,4; LSTM 83,1 / 51,1.
  140 min: ingest 11, prepare 9, augment 13, extração 18 (Huang 7),
  diagnóstico 7 (huang_lr 5), fase 1 60, fase 2 8, benchmark 13 (CNN1D e
  LSTM 12).

- **Corte das caudas (percentis 0,5/99,5)** — commit 6987e3b. Hipótese
  errada: os escores de Huang não estavam entre as caudas longas (as maiores:
  wavelet lv4 16,6x, variância da P 12,8x, wavelet approx 11,2x; 31 de 66
  features acima de 1x). Fase 1 escolheu grid 3 (11 épocas; "sem pesos de FN"
  81,3% e grid 3 79,4% na validação, desempate pelo menor). KAN AAMI 88,4% /
  65,4%: S 81,3/46,2 (232: 81,1%); V 92,7/93,2; F 79,4/9,0 (3.112 falsos F:
  233 873, 214 540, 105 472). 8 classes: L 0,1%, R 8,6%. XGBoost 94,3 / 81,5
  (R 59,4%); RF 94,3 / 80,5. 132 min.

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
