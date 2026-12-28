# Experimento deste run

<!--
Este arquivo é impresso no início e no fim do log do Kaggle e no topo do
resumo do GitHub Actions. Atualize a seção "Run atual" a cada commit que
dispara um run e mova a anterior para o "Histórico" com o resultado.
Obs.: um push que muda SÓ arquivos .md não dispara o Kaggle (paths-ignore).
-->

## Run atual

Nenhum run em andamento. O DS2 da calibração e da FAN já foi usado (run 2,
no Histórico) e não deve ser rodado de novo: o padrão de EXTENSAO no
run_pipeline.sh voltou a vazio.

## Histórico

- **Calibração por paciente e FAN no DS2 (run 2, uma única vez)** — branch
  calibracao-e-fan, commit d7f69a8, run 52306831305 (67 min: extração 20,
  calibracao --teste 13, fan --teste 0,3). Regra registrada antes, em
  e2d0adc. DS2, 22 pacientes, 41.140 batimentos depois dos 5 minutos, média
  de 3 sementes:

  | Opção | Macro-F1 | F1 de N, S e V | Ganho [IC95 por paciente] | Se S ausente | Se V ausente |
  |---|---|---|---|---|---|
  | Sem calibração | 66,0 | 80,4 | | 70 | 100 |
  | Última camada | 90,1 | 94,6 | +14,1 [-5,8; +18,8] | 0 | 44 |
  | Última camada + memória | 78,0 | 90,3 | +9,8 [+4,1; +13,5] | 63 | 96 |
  | Todas as camadas | 91,8 | 95,0 | +14,5 [+4,6; +18,1] | 32 | 96 |
  | **Todas as camadas + memória (principal)** | **82,0** | **91,0** | **+10,5 [+4,0; +17,8]** | **70** | **96** |

  Por classe, F1 da principal: N 98,4, S 78,0, V 96,6, F 55,1 (sem
  calibração: 95,1, 56,0, 90,2, 22,8). S presente (5 pacientes, 1.250
  batimentos): Se de 73 para 98. S ausente: 7 pacientes, 258 batimentos. V
  ausente: 5 pacientes e só 9 batimentos, sem peso para conclusão.
  Leitura pela regra: medida principal +10,5 pontos no F1 de N, S e V, com
  o IC95 por paciente acima de zero. Medida secundária: a Se de S ausente
  fica igual (70 contra 70); sem a memória ela cai (todas: 32; última: 0),
  como no DS1. Sem memória o ganho em N, S e V é maior (+14,5), mas o
  modelo esquece a classe que não apareceu nos 5 minutos.
  FAN x MLP no DS2 (66 features, 3 épocas): MLP 65,2 / 81,6, FAN 64,6 / 79,7
  (macro-F1 / F1 de N, S e V); diferença -0,7 [-2,7; +1,9] e -1,9 [-3,2;
  -0,1]. A vantagem da FAN nos pacientes de treino (+4,3) não se repete no
  teste.

- **Calibração por paciente e FAN no DS1 (run 1 do LEIA-ME do orientador)**
  — branch calibracao-e-fan, base correcoes-consolidadas + a2dd842 + a
  extração do cv_orig da kan-prevalencia-real. Tentativa 1 (0c8340b, run
  52224540288): o job bateu no limite de 350 min sem o log voltar (4
  processos x 4 threads em 4 CPUs). Tentativa 2 (3b4079c, run 52277745001,
  119 min): 1 thread por processo e limite por script; extração 23 min
  (cv_orig: 55.042 batimentos, N 38.230), calibracao 38 min, fan 0,6 min,
  sinal --curva 23 min, sem AVISO de limite.
  Calibração, DS1, 22 pacientes, 42.151 batimentos depois dos 5 minutos,
  média de 3 sementes (entre parênteses, o LEIA-ME):

  | Opção | Macro-F1 | F1 de N, S e V | Ganho [IC95] | Se V ausente | Se S ausente |
  |---|---|---|---|---|---|
  | Sem calibração | 51,4 (51,2) | 66,0 (66,7) | | 83 (88) | 23 (24) |
  | Última camada | 81,7 (81,9) | 83,7 (84,1) | +17,7 [+7,1; +28,7] | 9 (39) | 0 (0) |
  | Última camada + memória | 76,0 (76,0) | 80,2 (80,7) | +14,2 [+6,5; +20,8] | 62 (82) | 12 (10) |
  | Todas as camadas | 84,5 (84,2) | 84,6 (84,3) | +18,6 [+9,0; +28,8] | 38 (62) | 4 (4) |
  | Todas as camadas + memória | 82,3 (81,1) | 83,9 (82,9) | +17,9 [+9,8; +24,5] | 81 (90) | 11 (10) |

  CRITÉRIO ATENDIDO: as cinco opções a até 1,0 ponto do LEIA-ME no F1 de N,
  S e V; Se de V ausente em "todas + memória" = 81% (>= 80). A Se de V
  ausente das opções sem memória mudou bem mais (última 9 contra 39; todas
  38 contra 62): são 200 batimentos, 198 do registro 201, então ela oscila
  muito entre computadores. A ordem não muda: com memória é sempre maior.
  FAN, 66 features, 3 épocas: MLP 61,7 e FAN 65,9 (iguais ao LEIA-ME),
  diferença +4,3 [+1,7; +7,9]. Sinal, F1 de N, S e V (LEIA-ME entre
  parênteses): 1 época CNN 60,4 (61,0) x CNN-FAN 63,8 (64,1); 3 épocas 63,9
  (63,6) x 65,3 (64,5); 5 épocas 61,9 (62,8) x 64,4 (64,8).

- **Medição no ESP32 (placa real, feita pelo Yuri em 2-3/12/2026)** — ESP32-D0WD-V3
  (rev 3.1), 240 MHz, flash de 4 MB, Arduino IDE 1.8.19, partição Huge APP;
  headers dos runs b0fc55409 e d40550363 (KAN e XGBoost idênticos).
  (1) firmware/medicao_esp32, 400 amostras do dataset.h (50 por classe):
  sketch base 379.824 bytes, KAN 440.864 (+61.040 = 59,6 KB), XGBoost
  751.088 (+371.264 = 362,6 KB); RAM estática pela queda do heap total: KAN
  528 bytes (os dois buffers de 66 floats), XGBoost 248; nenhum usa heap;
  tempo médio KAN 4.654 us, XGBoost 8.088 us. Acurácia KAN 52,00% (= Python);
  XGBoost 51,25% (Python 51,75%: 2 amostras, efeito das 6 casas decimais do
  dataset.h, já corrigido). (2) firmware/teste_serial_esp32, teste inteiro
  (53.737 batimentos) pela serial a 921600 baud: concordância ESP32 x Python
  de 100% nos dois modelos (53.737 de 53.737), o que também mostra que as 2
  amostras do item 1 vieram do arredondamento do dataset.h e não da placa.
  Medido na placa: AAMI sem marcapasso KAN 90,74% / 66,94% e XGBoost 95,41% /
  77,05% (iguais ao Python); AAMI com todos os registros KAN 90,81 / 71,14 e
  XGBoost 92,88 / 76,00 (Q, marcapasso: Se 91,4% no KAN e 60,8% no
  XGBoost); 8 classes KAN 74,95 / 42,60 e XGBoost 79,09 / 47,00. Tempo no
  teste inteiro: KAN 4.645 us (4.623 a 4.681), XGBoost 8.114 us (6.947 a
  8.950). O XGBoost, 9x mais rápido no PC, é 1,7x mais lento no ESP32:
  provavelmente porque 363 KB de código de árvores rodam da flash por um cache
  de 32 KB.

- **Modo rápido: reproduzir o KAN e salvar o teste completo para o ESP32** —
  disparo manual (rapido = true) no commit d40550363. Conferências OK: cache
  lido (f49c8712413a5704); as linhas da 16-8 na validação cruzada são
  idênticas às do patch 10 (58,8% na época 10); escolhida a 16-8 com 10
  épocas, comitê (+0,9) e ajuste (+0,0) não adotados; impressão digital da
  fase 2 igual à do run final (loss época 1 = 0,8404747166); teste AAMI sem
  marcapasso igual (KAN 90,7 / 66,9; XGBoost 95,4 / 77,0; RF 93,8 / 77,8).
  teste_completo.npz: 53.737 batimentos do teste (todos os registros), 66
  features, 10,4 MB, no artefato kaggle-output (id 15668795819). 64 min:
  extração 8, diagnóstico 1, fase 1 51, fase 2 3, benchmark 1, export 0,3.

- **Melhorias do KAN pela validação cruzada: destilação, comitê e 2 sementes
  por grupo** — commit 91ca15f36. NADA ADOTADO; o KAN principal é o mesmo do
  run final (impressões digitais da fase 2 e das sementes 1-4 iguais, ~58 KB
  de flash). Validação cruzada (média de 2 sementes): menor (16-8) 58,8% na
  época 10 (com 1 semente, em b58785ca8, 59,8%); menor sem pesos de FN 58,6%
  (época 10); destilação 50% 59,6% (época 25); destilação 90% 59,0% (época
  35). Destilação: +0,8 ponto sobre a melhor sem (regra: >= 1) -> NÃO
  adotada. Com destilação a +P de S sobe (52 -> 72%) e a Se de S cai (44 ->
  40%), e o F some (Se 0-3%): o professor, sem o grupo do 208, quase não
  acha F (Se 1,2%, +P 6,6%) e ensina isso ao KAN. Comitê de 2 na escolhida:
  +0,9 (regra: >= 1) -> NÃO adotado (na "sem pesos de FN" seria +1,3, mas
  ela não foi a escolhida). Ajuste de S e F: +0,0 -> NÃO adotado. Professor
  (XGBoost) na validação cruzada, mesmo protocolo: 57,7% (S 41,2/61,2; V
  95,3/77,2; F 1,2/6,6), abaixo do KAN (58,8%): no DS1 os dois empatam; a
  distância de ~10 pontos só aparece no teste (DS2). Teste (só registro):
  KAN 90,7 / 66,9 (igual); 6 sementes 66,7 ± 2,0 (64-69; a semente 5 deu
  66,4); comitês 0+1+2 = 68,1 e 3+4+5 = 68,0 (as sementes sozinhas: 67,0 e
  66,4), ou seja, no teste o comitê daria ~+1,3, perto do que a validação
  cruzada mostrou (+0,9); a regra fica como foi escrita. Árvores (6
  sementes): RF 78,2 ± 1,5; XGBoost sub. 78,4 ± 1,5. 237 min: extração 7,
  diagnóstico 1, fase 1 207 (professor 2,3), fase 2 3, benchmark 1,
  sementes 18.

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
