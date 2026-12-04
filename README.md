# Classificação de Arritmias Cardíacas com TinyML no ESP32

> **TCC — Trabalho de Conclusão de Curso**  
> Classificação de batimentos cardíacos em tempo real em dispositivo embarcado, usando a base MIT-BIH Arrhythmia Database, Kolmogorov-Arnold Networks e comparação com CNN1D, LSTM, XGBoost e Random Forest.

> **Sobre esta branch (`lr-bloqueio-ramo`):** continua a `svdb-treino` (SVDB só no treino, grade das splines ajustada, RR local) e investiga os bloqueios de ramo, L e R, que ficavam perto de 0% em todos os modelos. Entram a segunda derivação (V1, 49 → 60 features), diagnósticos de L/R, uma reprodução da linha de base de Huang et al. (2014) e o treino determinístico do KAN. Cada run passa a ser descrito no `EXPERIMENTO.md`. A versão final do trabalho é a `correcoes-consolidadas`.

---

## Índice

1. [Contexto e Motivação](#1-contexto-e-motivação)
2. [Objetivo](#2-objetivo)
3. [Dataset — MIT-BIH Arrhythmia Database](#3-dataset--mit-bih-arrhythmia-database)
4. [Evolução do Trabalho](#4-evolução-do-trabalho)
5. [Pipeline Completo](#5-pipeline-completo)
6. [Etapa 1 — Preparação do Dataset](#etapa-1--preparação-do-dataset)
7. [Etapa 2 — Data Augmentation](#etapa-2--data-augmentation)
8. [Etapa 3 — Divisão Train / Val / Test](#etapa-3--divisão-train--val--test)
9. [Etapa 4 — Extração de Features](#etapa-4--extração-de-features)
10. [Etapa 5 — Modelos Treinados](#etapa-5--modelos-treinados)
11. [Etapa 6 — Exportação para ESP32](#etapa-6--exportação-para-esp32)
12. [Resultados](#12-resultados)
13. [Problemas Encontrados e Soluções](#13-problemas-encontrados-e-soluções-retirar)
14. [Scripts — Referência](#14-scripts--referência)
15. [Dependências](#15-dependências)

---

## 1. Contexto e Motivação

Doenças cardiovasculares são a principal causa de morte no mundo. O diagnóstico precoce de arritmias cardíacas é fundamental — mas hoje em dia ele depende de equipamentos hospitalares caros, interpretados por especialistas, e que não estão disponíveis no dia a dia de um paciente.

A ideia deste trabalho nasceu de uma pergunta simples: **seria possível colocar um classificador de arritmias dentro de um ESP32 — um microcontrolador de ~R$30 — que funciona em tempo real, sem internet e sem servidor?**

Para isso, o caminho não é simplesmente treinar um modelo em Python e torcer para caber no hardware. É necessário pensar desde a forma como o dado é coletado, passando pela extração de características clinicamente relevantes, até a estratégia de exportação do modelo para C++ puro — sem nenhuma biblioteca de deep learning no microcontrolador.

Este trabalho documenta cada decisão tomada nesse caminho, incluindo os erros, os aprendizados e as versões que não funcionaram.

---

## 2. Objetivo

O objetivo principal é **classificar batimentos cardíacos de pacientes que o modelo nunca viu** diretamente em um ESP32, em tempo real, com sensibilidade suficiente para uso clínico de triagem.

O resultado principal segue o padrão **ANSI/AAMI EC57**, como os trabalhos inter-paciente da literatura: as classes N, S, V e F, sem os registros de marcapasso. A classificação em 8 classes (A, B, F, L, N, R, V, f) continua sendo o que o modelo aprende e fica como extensão.

**Objetivos específicos:**
- Processar e segmentar a base MIT-BIH de forma clinicamente correta
- Separar treino e teste por paciente, sem nenhum batimento (real ou sintético) de um paciente de teste no treino
- Aplicar data augmentation preservando as características morfológicas dos batimentos
- Extrair features que capturem as assinaturas clínicas de cada tipo de arritmia, relativas ao padrão do próprio paciente
- Treinar e comparar múltiplos modelos (KAN, CNN1D, LSTM, XGBoost, Random Forest)
- Exportar o melhor modelo para C++ puro e validar a acurácia no hardware real

**O que não é objetivo:** substituir um diagnóstico médico. O sistema é pensado como ferramenta de triagem e monitoramento contínuo de baixo custo.

---

## 3. Dataset — MIT-BIH Arrhythmia Database

A [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/) é a principal base pública de ECG para pesquisa em arritmias. Contém 48 gravações de 30 minutos cada, de 47 pacientes diferentes (os registros 201 e 202 são do mesmo paciente), amostradas a **360 Hz** com dois canais de ECG. Cada batimento foi anotado manualmente por dois cardiologistas independentes.

### Distribuição original das classes

| Tipo | Descrição Clínica | Quantidade |
|------|-------------------|------------|
| NC | Amostra sem anotação (não é um tipo de batimento: é cada amostra do sinal entre as anotações) | 31.087.353 |
| N | Batimento Sinusal Normal | 75.052 |
| L | Bloqueio de Ramo Esquerdo (LBBB) | 8.075 |
| R | Bloqueio de Ramo Direito (RBBB) | 7.259 |
| V | Batimento Prematuro Ventricular | 7.130 |
| / | Batimento de marcapasso | 7.028 |
| A | Batimento Prematuro Atrial | 2.546 |
| f | Fusão de batimento normal e marcapasso | 982 |
| F | Fusão Ventricular-Normal | 803 |
| Q | Batimento não classificável | 33 |
| S | Batimento Prematuro Supraventricular (sem subtipo) | 2 |

A base também tem outros símbolos de batimento, em pequeno número (`a`, `J`, `e`, `j`, `E`, `!`), e anotações que não são batimentos (`+` mudança de ritmo, `~` ruído, `|` artefato, `x` onda P não conduzida, entre outras). Eles não entram como classe neste trabalho.

### Classes excluídas

**Q e S** foram excluídas por terem amostras insuficientes (33 e 2 respectivamente) — inviáveis para treino e avaliação estatisticamente significativa.

### Renomeação `/` → `B`

O símbolo `/` é interpretado como separador de diretório, quebrando qualquer operação de arquivo. A renomeação para `B` é feita **imediatamente após carregar o CSV**, antes de qualquer processamento:

```python
df['type'] = df['type'].replace('/', 'B')
```

Isso garante consistência em todo o pipeline — nomes de arquivos, pastas, arrays C++ e relatórios usam `B` de forma uniforme.

### Classes trabalhadas

| Símbolo | Classe | Original MIT-BIH |
|---------|--------|-----------------|
| `A` | Batimento Prematuro Atrial (PAC) | `A` |
| `B` | Batimento de marcapasso | `/` |
| `F` | Fusão Ventricular-Normal | `F` |
| `L` | Bloqueio de Ramo Esquerdo | `L` |
| `N` | Normal | `N` |
| `R` | Bloqueio de Ramo Direito | `R` |
| `V` | Batimento Prematuro Ventricular | `V` |
| `f` | Fusão de batimento normal e marcapasso | `f` |

### Base extra só no treino: SVDB

A [MIT-BIH Supraventricular Arrhythmia Database](https://physionet.org/content/svdb/1.0.0/) (SVDB) tem 78 registros de 30 minutos, a **128 Hz**, ricos em batimentos supraventriculares. Ela entra **só no treino** (`EXTRA_DB=svdb`, padrão nesta branch):

- os registros são reamostrados de 128 para 360 Hz (`resample_poly`, 45/16, sem deslocar o sinal no tempo), e só o primeiro canal é usado;
- a SVDB só tem rótulos no estilo AAMI: todo batimento supraventricular é `S`, sem subtipo. No esquema de 8 classes deste trabalho ele vira `A`. N, V e F têm o mesmo significado nas duas bases;
- validação e teste continuam só MIT-BIH, então os números são comparáveis com as branches anteriores.

**Por que a SVDB?** No teste, quase todo S vem de um paciente (232), e o treino tem poucos pacientes com S. O modelo precisava ver batimentos S de mais pessoas.

---

## 4. Evolução do Trabalho

O trabalho passou por três grandes fases, cada uma com aprendizados que moldaram a fase seguinte. Depois delas, uma revisão da avaliação levou às branches de correção.

### Fase 1 — Problema de Classificação com abordagem inicial

A primeira tentativa usava features genéricas (média, desvio padrão, FFT, wavelet) calculadas sobre o sinal inteiro do batimento, sem aproveitar a estrutura dos três picos presentes em cada segmento. O modelo era treinado com `CrossEntropyLoss` padrão.

**Problema**: os resultados não foram satisfatórios. A acurácia era moderada no Python, mas quando o modelo foi exportado para o ESP32, a acurácia despencou para ~17%. A causa foi descoberta depois e tinha duas partes: a conversão simbólica do KAN (`auto_symbolic()`, ver [Etapa 6](#etapa-6--exportação-para-esp32)) mudava o modelo, e a wavelet e a FFT recalculadas no ESP32 divergiam do Python por diferenças de implementação (extensão de sinal, precisão numérica).

### Fase 2 — Problema de Decisão (existe ou não arritmia?)

Diante dos resultados ruins na classificação multiclasse, foi tentada uma abordagem mais simples: classificação binária entre "Normal" e "Anormal" (qualquer arritmia). Isso aumentou a acurácia mas perdeu a informação clínica relevante — saber *qual* arritmia está presente é muito mais útil do que saber apenas *se* existe uma.

### Fase 3 — Reclassificação com pipeline completamente reformulado

Com os aprendizados das duas fases anteriores, o pipeline foi reconstruído do zero com três mudanças fundamentais:

1. **Features estruturais** baseadas nas anotações exatas do cardiologista (posição dos 3 picos), extraindo intervalos RR, morfologia do QRS, onda P e segmentos clínicos
2. **Exportação numérica** do modelo (sem conversão simbólica), implementando o forward pass com o algoritmo de De Boor em C++
3. **Loop de treino customizado** com FBeta Loss + Focal Loss + BCE para reduzir Falsos Negativos nas classes mais críticas

Esta fase chegou a 97,9% de acurácia no teste (8 classes) e levou a acurácia no ESP32 para perto da do Python. Esse é o estado da `main`.

### Avaliação entre pacientes (branch `split-inter-paciente`)

Na `main`, o split sorteava batimentos sem olhar o paciente e o augment rodava antes dele: o mesmo paciente aparecia no treino e no teste. A branch `split-inter-paciente` passou a dividir por paciente (DS1/DS2 de de Chazal et al., 2004), com augment só no treino, avaliação AAMI e features relativas ao paciente. Sem vazamento, o KAN caiu de 97,9% para 73,3% de acurácia nas 8 classes.

### Escolha do modelo em pacientes de validação (branch `validacao-entre-pacientes`)

A configuração e a época do KAN passaram a ser escolhidas em 4 pacientes de validação (106, 201, 220 e 223), sem olhar o teste. O primeiro número sem nenhuma escolha feita olhando o teste foi **55,3% de macro-F1 AAMI**.

### Mais exemplos de S (branch `svdb-treino`)

A SVDB entrou só no treino, a grade das splines passou a ser ajustada aos dados e 3 features de RR local foram somadas (46 → 49). O KAN foi a **66,3% de macro-F1 AAMI** e empatou com o XGBoost (66,2%).

### Bloqueios de ramo, L e R (esta branch)

**O problema:** depois da `svdb-treino`, todos os modelos tinham L e R entre 0% e 1,2% de sensibilidade nas 8 classes. Como nenhum modelo acertava, o problema estava nas features e nos dados, não no KAN. No AAMI, L e R fazem parte de N, então isso não aparece no resultado principal, mas aparece nas 8 classes.

**O que mudou:**

1. **Segunda derivação (V1)**: o `channel_1` passa a ser usado, e 11 features novas descrevem o QRS em V1 (49 → 60) ([Etapa 4](#etapa-4--extração-de-features))
2. **Diagnósticos de L/R** sem usar o teste: figuras de V1 por paciente, separação de cada feature no treino e no teste e leave-one-patient-out ([5.7](#57--investigação-de-l-e-r))
3. **Linha de base de Huang et al. (2014)**, o único trabalho revisado que acerta L e R no mesmo split DS1/DS2, reproduzida no nosso pipeline de dados
4. **KAN determinístico**: com a mesma entrada, a loss da época 1 mudava na terceira casa decimal. Desde a correção, ela serve de "impressão digital" para conferir se dois runs treinaram igual
5. **Correções nos baselines**: CNN1D e LSTM guardam de fato o melhor estado, e o Random Forest tem semente fixa

**O que a investigação mostrou:** L e R vêm de poucos pacientes (L: 109 e 207 no treino, 111 e 214 no teste; R: 118 e 124 no treino, mais 85 batimentos do 207; 212, 231 e 232 no teste), e nenhum paciente da validação tem L ou R. O modelo aprende a reconhecer os 2 pacientes de cada classe, e não o bloqueio. Com V1, o XGBoost ganhou 6,4 pontos de macro-F1 AAMI e o R do KAN passou a ter +P de 83,1%; a reprodução de Huang et al. achou 88,5% dos R do teste. A decisão foi levar V1, os critérios da AHA e os escores de Huang como features do KAN para a branch `correcoes-consolidadas`.

### O que veio depois (branches)

| Branch | O que mudou |
|--------|-------------|
| `correcoes-consolidadas` | Versão final: 66 features (critérios da AHA e escores de Huang), escolha por validação cruzada por paciente, variação entre sementes, run final com os 5 modelos e teste inteiro medido no ESP32 |

---

## 5. Pipeline Completo

Ordem de execução de `scripts/run_pipeline.sh` nesta branch:

```
EXPERIMENTO.md
    │  Descrição do run, impressa no início e no fim do log com branch e commit
    ▼
MIT-BIH + SVDB (PhysioNet, baixadas com wfdb)
    │
    ▼
src/data/ingest.py
    │  MIT-BIH: CSVs com os 2 canais; derivação de cada canal → record_leads.json
    │  SVDB (EXTRA_DB=svdb): reamostrada para 360 Hz, S → A
    ▼
src/data/prepare.py
    │  Só símbolos de batimento viram picos
    │  1 CSV por batimento com os 3 picos, channel_0, channel_1 e o RR local
    │  Mediana do RR e da amplitude do QRS (nos 2 canais) → record_stats.json
    ▼
src/data/split.py
    │  Teste: DS2 + 102, 217 | Validação: 106, 201, 220, 223
    │  Treino da fase 1: os outros 20 + SVDB | fase 2: os 24 + SVDB
    ▼
src/data/augment.py  (2 vezes, os 2 canais)
    │  No máximo 50% de cada classe da SVDB (FRAC_EXTRA)
    ▼
src/models/pipeline_kan.py  ←──── src/features/extract.py
    │  60 features: 49 de MLII + 11 de V1
    │  Sem V1 no registro: mediana do treino nas 11 de V1
    ▼
src/analysis/  (diagnóstico, etapa 5.5)
    │  diag_qrs, plot_qrs, diag_v1, plot_v1, lopo_lr, huang_lr
    ▼
src/models/selecao_kan.py  (FASE 1)
    │  6 configurações × 40 épocas, treino determinístico
    │  Macro-F1 AAMI nos 4 pacientes de validação → kan_config.json
    ▼
src/models/train_custom.py  (FASE 2)
    │  Configuração e nº de épocas escolhidos, treino com os 24 pacientes + SVDB
    ▼
src/models/benchmark.py
    │  KAN vs CNN1D vs LSTM vs XGBoost vs Random Forest no teste inter-paciente
    │  8 classes + AAMI (sem marcapasso e com todos) + análise por paciente
    ▼
src/export/export_all_esp32.py
    │  kan_model.h + verificação, rf_model.h, xgboost_model.h, scaler.h, dataset.h
    ▼
firmware/generated_headers/
    Headers prontos para o ESP32
```

Opções no topo do `run_pipeline.sh`:

| Variável | Padrão | O que faz |
|----------|--------|-----------|
| `EXTRA_DB` | `svdb` | Base extra no treino; vazio = só MIT-BIH |
| `FRAC_EXTRA` | `0.5` | Fração máxima de cada classe que pode vir da SVDB |
| `SVDB_MAX_N` | `500` | Batimentos N da SVDB guardados por registro |
| `HARMONIZAR_BANDA` | `0` | `1` = passa-baixa de 60 Hz em todos os registros das duas bases |
| `SO_FIGURAS_V1` | `0` | `1` = roda só ingest, prepare e as figuras de V1 e para (~25 min) |
| `KAN_THREADS` | `4` | Threads do PyTorch, fixas para o treino do KAN ser reprodutível |

---

## Etapa 1 — Preparação do Dataset

**Script:** `src/data/prepare.py` (antigo `cortar_batimentos.py`)

### O problema com `find_peaks()`

A abordagem inicial usava o `scipy.signal.find_peaks()` para detectar os picos R e definir os limites de cada batimento. Isso funciona razoavelmente para batimentos normais, mas falha para batimentos anômalos:

- **Classe V** (Batimento Prematuro Ventricular): o QRS é alargado e tem morfologia diferente — frequentemente não é o pico mais alto do segmento
- **Classe L/R** (Bloqueios de Ramo): o QRS pode ser negativo ou bifásico
- **Classes B e f** (marcapasso): a forma do batimento depende do estímulo do marcapasso e foge do padrão de um QRS normal

A solução foi usar diretamente as **anotações do cardiologista** já presentes na coluna `type` do CSV, com precisão de amostra, sem nenhuma estimativa.

### Só batimentos viram picos

Nem toda anotação do MIT-BIH é um batimento. Na `main`, mudanças de ritmo (`+`), ruído (`~`), artefatos (`|`), ondas P não conduzidas (`x`) e outras anotações também entravam como "pico vizinho", o que gerava intervalos RR errados nos batimentos ao lado delas. Agora só os símbolos de batimento da PhysioNet (`N L R B A a J S V F e j E f Q !`) contam como pico; as demais anotações viram `NC`. Só as 8 classes alvo são salvas como batimento central.

### Estrutura do corte

Para cada batimento de classe alvo, o segmento extraído vai do `sample#` do pico anterior até o `sample#` do pico posterior:

```
Arquivo: A_beat_6_100_labeled.csv
                │    │   └── registro de origem (paciente 100)
                │    └────── índice sequencial
                └─────────── classe do batimento central
```

O arquivo resultante tem exatamente 3 linhas com `type != NC`:

```
sample 279382 → type=N   (pico anterior)
sample 279576 → type=A   (pico central — o classificado)
sample 279918 → type=N   (pico posterior)
```

**Por que incluir os picos adjacentes?**  
A classificação de um batimento cardíaco não é feita olhando só para ele — o cardiologista analisa o contexto. O intervalo antes (RR pré) e depois (RR pós) do batimento é parte do diagnóstico. Um batimento prematuro, por exemplo, chega antes do esperado e costuma ser seguido de uma pausa: o que o define é o ritmo, não apenas a morfologia do QRS.

Os arquivos **não têm tamanho fixo** porque o intervalo RR varia naturalmente entre batimentos e entre pacientes. Truncar ou paddar artificialmente para um tamanho fixo destruiria a informação temporal.

A classe N é limitada a 8.000 batimentos por registro do MIT-BIH e a 500 por registro da SVDB (`SVDB_MAX_N`).

### Dois canais

Cada CSV de batimento guarda o `channel_0` e, a partir desta branch, o **`channel_1`**. No MIT-BIH, o canal 0 é MLII na maioria dos registros, e o canal 1 é V1 em boa parte deles, mas não em todos: o `ingest.py` grava a derivação de cada canal (`sig_name`) em `data/raw/record_leads.json`, e as features de V1 só usam o canal 1 quando ele é V1. Entre os 9 pacientes de L e R, o canal 1 é V1 em 8 (o 124 tem V4). Os registros da SVDB não têm V1.

**Por que V1?** Os critérios clínicos de bloqueio de ramo olham principalmente V1: o bloqueio de ramo direito tem rSR' (R tardio) em V1, e o esquerdo tem QRS largo e negativo. Com uma derivação só, o QRS largo é subestimado: o treino de R misturava um paciente de QRS largo (118, mediana de 117 ms) com um estreito (124, 56 ms).

### RR local

Cada CSV de batimento ganha a coluna `rr_local`: a **mediana dos até 10 intervalos RR anteriores** ao RR pré do batimento. Ela usa só o passado, então dá para calcular em tempo real, e a mediana resiste a ectópicos isolados dentro da janela.

### Estatísticas por paciente

Para cada registro (MIT-BIH e SVDB), o `prepare.py` grava em `data/processed/record_stats.json` a mediana dos intervalos RR (`rr_ref`) e a mediana da amplitude pico-a-pico do QRS em cada canal (`amp_ref`, `amp_ref_1`). Elas não usam o rótulo de classe, só a posição dos batimentos. A [Etapa 4](#etapa-4--extração-de-features) usa essas referências para normalizar as features.

### Harmonização de banda (opcional)

Reamostrada para 360 Hz, a SVDB não tem conteúdo acima de 64 Hz, e o MIT-BIH tem. Com `HARMONIZAR_BANDA=1`, o mesmo passa-baixa de 60 Hz (Butterworth de 4ª ordem, ida e volta, sem defasagem) é aplicado a todos os registros das duas bases, treino e teste. O padrão é desligado.

---

## Etapa 2 — Data Augmentation

**Script:** `src/data/augment.py` (antigo `augmentation_ecg.py`)

### Por que augmentation é necessário

O dataset MIT-BIH é fortemente desbalanceado: a classe N tem 75.052 batimentos enquanto F tem apenas 803. Treinar sem correção faria o modelo aprender a "chutar N" e obter ~70% de acurácia com zero aprendizado real.

### Proporção de augmentation por classe

A estratégia foi conservadora em classes abundantes e mais agressiva em classes raras, seguindo a lógica clínica: para classes raras, mesmo uma representação sintética imperfeita é melhor que nenhuma.

| Classe | Meta | Augmentation |
|--------|------|--------------|
| N | 10.000 | Não (subsample) |
| L | 8.075 | Não |
| R | 8.000 | Sim |
| B | 8.000 | Sim |
| V | 8.000 | Sim |
| A | 6.000 | Sim |
| f | 4.000 | Sim |
| F | 4.000 | Sim |

### Mistura MIT-BIH + SVDB

`FRAC_EXTRA = 0.5`: **no máximo 50% de cada classe** pode vir da SVDB. Com a mesma fração em N, A e V, a base de origem deixa de "dizer" a classe. Sem esse limite, quase todo A viria da SVDB e quase todo N do MIT-BIH, e o modelo poderia aprender a reconhecer a base em vez do batimento.

O augmentation usa **só originais do MIT-BIH** quando eles existem; a SVDB entra como batimentos reais, sem cópias sintéticas.

### Técnicas implementadas

As técnicas foram escolhidas por não modificar as características que definem cada arritmia:

| Técnica | Parâmetros | O que simula | O que preserva |
|---------|------------|--------------|----------------|
| **TimeShift** | ±20 amostras (±55ms) | Variação no timing de aquisição | Morfologia e intervalo RR |
| **Jitter** | 0.2–0.8% do std | Ruído eletrônico do eletrodo | Amplitude relativa |
| **AmplitudeScale** | ±15% | Variação de impedância entre pacientes | Razões entre amplitudes |
| **BaselineWander** | 0.05–0.5 Hz, 1–5% amp | Movimento / artefato respiratório | Frequências do QRS (>5 Hz) |
| **Smooth** | Janela 2–4 amostras | Variação no filtro do equipamento | QRS — janela pequena demais para deformar |

**Atenção — TimeShift:** a técnica só soma uma constante à coluna `sample #`. O sinal não muda, e os intervalos RR são diferenças entre amostras, então também não mudam: sozinho, o TimeShift gera uma cópia idêntica ao original. Na branch `correcoes-consolidadas` ele foi trocado por um esticamento no tempo.

**Combinação de técnicas**: cada amostra aumentada sorteia entre 1 e 3 técnicas em sequência, com pesos 30%/50%/20%. O nome do arquivo registra as técnicas usadas e o registro de origem: `A_aug_jitter_amplitude_scale_42_src101.csv`.

**Regra crítica de qualidade dos dados**: o augment roda **depois** do split e só com originais de treino. Ele roda duas vezes: uma com os pacientes de treino da fase 1 (`train_orig` → `split/train`) e outra com os da fase 2 (`train_full_orig` → `split/train_full`). Nenhum batimento sintético deriva de um batimento de validação da fase 1 ou de teste.

---

## Etapa 3 — Divisão Train / Val / Test

**Script:** `src/data/split.py` (antigo `split_dataset.py`)

### Divisão inter-paciente (DS1/DS2)

Cada **registro (paciente)** vai inteiro para um único conjunto, seguindo o protocolo de de Chazal et al. (2004, IEEE TBME 51(7)):

```python
DS1 = ["101", "106", "108", "109", "112", "114", "115", "116", "118", "119", "122",
       "124", "201", "203", "205", "207", "208", "209", "215", "220", "223", "230"]
DS2 = ["100", "103", "105", "111", "113", "117", "121", "123", "200", "202", "210",
       "212", "213", "214", "219", "221", "222", "228", "231", "232", "233", "234"]
PACED_TRAIN = ["104", "107"]
PACED_TEST  = ["102", "217"]
RECORDS_VAL = ["201", "220", "223", "106"]   # do DS1
```

```
Treino da fase 1 : DS1 + 104, 107, menos os 4 de validação = 20 registros + SVDB
Validação        : 106, 201, 220, 223                      =  4 registros
Treino da fase 2 : treino da fase 1 + validação           = 24 registros + SVDB
Teste            : DS2 + 102, 217                          = 24 registros
```

Os 78 registros da SVDB vão **todos para o treino** (fases 1 e 2). Validação e teste continuam só MIT-BIH.

**Por que dividir os marcapassos 2 e 2?** As classes B (marcapasso) e f (fusão com marcapasso) só existem nesses 4 registros. Com 2 de cada lado, as duas aparecem no treino e no teste: 104 (B e f) e 107 (B) no treino; 102 e 217 (B e f) no teste.

**Por que por paciente?** Batimentos do mesmo paciente têm características muito similares — o "estilo de ECG" de cada pessoa é único (frequência cardíaca habitual, morfologia do QRS, etc.). Com o paciente nos dois lados, o modelo reconhece o paciente em vez de classificar o batimento. Separando os pacientes, o teste mede o que importa: o desempenho em uma pessoa nova.

Ressalva conhecida da divisão: os registros 201 (DS1) e 202 (DS2) são do mesmo paciente.

### Validação por pacientes

A validação usa **4 pacientes inteiros** do DS1, que ficam fora do treino da fase 1. Assim ela mede o mesmo que o teste: desempenho em pacientes que o modelo nunca viu.

Os 4 foram escolhidos para ter N, S (A) e V sem tirar do treino a única fonte de nenhuma classe:

| Registro | Classes |
|----------|---------|
| 201 | N, A, V |
| 220 | N, A |
| 223 | N, A, V, F |
| 106 | N, V |

Ficam no treino o 208 (F), o 109 e o 207 (L), o 118 e o 124 (R), o 104 e o 107 (marcapasso) e o 209 (maior fonte de A).

**Limitação:** 4 pacientes são uma validação pequena: eles têm só 16 batimentos F e nenhum L ou R. Por isso o F fica fora do critério de escolha, e L e R não são vistos pela escolha. Na branch `correcoes-consolidadas`, essa validação foi trocada por validação cruzada por paciente.

O modo antigo continua disponível com `VAL_MODE=batimentos` (15% dos batimentos dos pacientes de treino), só para comparação.

### Ordem e checagens

```
prepare (cut_beats) → SPLIT → augment (só treino, 2 vezes)

data/processed/train_orig/<classe>/       → augment → split/train       (fase 1)
data/processed/train_full_orig/<classe>/  → augment → split/train_full  (fase 2)
data/processed/split/val/<classe>/
data/processed/split/test/<classe>/
```

O split para o pipeline (asserts) se houver arquivo aumentado na entrada, registro desconhecido, registro compartilhado entre treino e teste ou pacientes de validação diferentes dos 4 esperados.

---

## Etapa 4 — Extração de Features

**Script:** `src/features/extract.py` (antigo `features_estruturais.py`)

### Versão 1 — Features Genéricas (23 features) — descontinuada

A primeira versão tratava o sinal como um bloco genérico:

```python
# Problemático: find_peaks falha para V, L, f
peaks, _ = find_peaks(signal, distance=int(0.4 * fs))
peak = peaks[np.argmin(np.abs(peaks - center))]
```

Além do problema de detecção, as features de wavelet e FFT eram recalculadas no ESP32 com implementações diferentes, o que contribuiu para a queda de 92% → 17% na acurácia.

### Versão 2 — Features Estruturais (60 features) — atual

A versão atual usa a posição exata da anotação:

```python
peak_indices = np.where(types != 'NC')[0]
p_prev, p_central, p_next = peak_indices
rr_pre  = samples[p_central] - samples[p_prev]   # exato, em amostras
rr_post = samples[p_next]    - samples[p_central]
```

### Normalização por paciente

Features absolutas (RR em amostras, amplitudes em mV) funcionam como uma "impressão digital" do paciente e não generalizam para pacientes novos. Com as referências da [Etapa 1](#etapa-1--preparação-do-dataset) (`rr_ref` e `amp_ref`, chamada de A abaixo):

- intervalos RR são divididos por `rr_ref`;
- tudo que está em mV é dividido por A, e variâncias e energias (mV²) por A².

Assim as features descrevem o batimento **relativo ao padrão do próprio paciente**. No teste inter-paciente, essa mudança levou o KAN de 65,6% / 33,3% para 73,4% / 36,6% (acurácia / F1 macro, 8 classes).

### As 60 features por bloco

```
Bloco 1 — Intervalos RR [0-4]
  [0-1] RR pré e pós relativos ao RR típico do paciente (1,0 = típico; < 1 = prematuro)
  [2]   razão RR pós / RR pré
  [3-4] RR pré e pós em segundos. Tempo é fisiológico e comparável entre pessoas, e
        o RR relativo sozinho falha quando a arritmia domina o registro (ex.: 232,
        quase todo A: o "típico" é o A).

Bloco 2 — Amplitudes [5-10]
  Picos anterior, central e posterior sem o nível DC (linha de base), a amplitude
  pico-a-pico do QRS e as diferenças entre o central e os vizinhos, todos / A.

Bloco 3 — Morfologia do QRS [11-14]
  Largura (s), tempo de subida, tempo de descida e fração da largura antes do pico.
  O QRS é delimitado no sinal: o pico é o maior desvio |sinal − linha de base| a até
  ±50 ms da anotação, e o QRS termina quando o desvio fica abaixo de 15% do pico por
  8 ms seguidos (busca de ±150 ms, sem invadir os batimentos vizinhos). Antes, a janela
  fixa de ±60 ms nunca deixava a largura passar de 120 ms, justamente o limiar clínico
  do bloqueio de ramo (L, R). A largura fica absoluta (> 0,12 s = bloqueio de ramo).

Bloco 4 — Segmento pré-QRS / Onda P [15-19]
  Média, desvio, máximo, assimetria e curtose antes do QRS, onde fica a onda P.

Bloco 5 — Segmento pós-QRS / Onda T e ST [20-24]
  Amplitude e forma da onda T. Alterações do segmento ST.

Bloco 6 — Áreas sob a curva [25-27]
  Integral do sinal (sem a linha de base) antes, durante e depois do QRS, / A.

Bloco 7 — Variância isoelétrica [28-30]
  Variância antes, durante e depois do QRS, / A².

Bloco 8 — FFT do segmento central [31-34]
  Calculada apenas no segmento central (±250 ms), sem a linha de base e / A.
  Bandas: <5 Hz, 5–15 Hz (QRS), 15–40 Hz, >40 Hz (ruído).

Bloco 9 — Wavelet db4 level=4 [35-39]
  Energias das bandas wavelet do mesmo segmento normalizado.

Bloco 10 — Onda P [40-42]
  Presença (0/1, P acima de 5% da amplitude típica do QRS), amplitude / A e
  posição relativa da onda P.

Bloco 11 — Skew/Kurt por segmento [43-45]
  Assimetria do pré e do pós-QRS e curtose do segmento central.
  [43] e [44] repetem as features [18] e [23].

Bloco 12 — RR local [46-48]
  RR pré e pós relativos ao RR local (mediana dos 10 RR anteriores, Etapa 1) e o
  RR local relativo ao RR típico do paciente. É o "local average RR" dos trabalhos
  inter-paciente clássicos (de Chazal et al., 2004). Sem RR local (1º batimento
  do registro), usa o RR típico do paciente.

Bloco 13 — Segunda derivação, V1 [49-59]
  [49] largura do QRS em V1 (s)          [50] largura combinada MLII + V1 (s)
  [51] maior largura entre as duas (s)   [52] área do QRS em V1 (polaridade)
  [53] maior deflexão positiva / amp V1  [54] maior deflexão negativa / amp V1
  [55] nº de picos positivos no QRS (2 ou mais sugere rSR')
  [56] posição do maior pico positivo (0-1)
  [57] área dos últimos 40 ms (R' > 0, S < 0)
  [58] fração da energia na 2ª metade do QRS
  [59] fração do QRS abaixo da linha de base
```

As 11 features de V1 só existem quando o canal 1 do registro é V1 ([Etapa 1](#etapa-1--preparação-do-dataset)). Sem V1 (alguns registros do MIT-BIH e toda a SVDB), elas valem NaN na extração e recebem a mediana do treino no `pipeline_kan.py`, um valor neutro (≈ 0 depois do scaler). Uma única linha com NaN contaminaria todos os pesos do KAN no primeiro batch, então o pipeline confere que as 11 faltam sempre juntas.

Em segmentos (quase) constantes, assimetria e curtose valem 0 por convenção. Antes elas viravam NaN e levavam a loss do treino a NaN.

A extração roda uma vez só, em paralelo em todos os núcleos (`ProcessPoolExecutor`, ordem determinística), e grava o paciente de cada batimento (`r_*.npy`) para a avaliação AAMI.

---

## Etapa 5 — Modelos Treinados

### 5.1 — Kolmogorov-Arnold Network (KAN)

**Por que KAN?**

As KANs diferem das MLPs tradicionais: em vez de funções de ativação fixas nos nós, as KANs aprendem funções B-spline nas arestas. Para ECG, isso traz duas vantagens práticas importantes:

1. **Interpretabilidade**: é possível visualizar exatamente como cada feature contribui para cada classe
2. **Exportabilidade**: B-splines têm coeficientes explícitos, exportáveis para C++ sem biblioteca de deep learning. E o tamanho do modelo exportado pela KAN é MUITO menor se comparado com os outros modelos testados.

![alt text](image-6.png)

**Loop de treino customizado** (`src/models/kan_treino.py`, o mesmo nas duas fases):

O `model.fit()` do pykan foi substituído por um loop PyTorch manual. Isso foi necessário para implementar a loss customizada focada em reduzir Falsos Negativos:

```
L_total = 0.34 × L_FBeta(β=2)
        + 0.33 × L_Focal_per_class
        + 0.33 × L_BCE_multiclass
        + λ₁ × L1(coef_splines)
        + λ₂ × L2(coef_splines)
        + λ_ent × Entropia(logits)
```

- **FBeta (β=2)**: recall vale 4× mais que precision — diretamente minimiza FN
- **Focal per-class**: gamma maior nas classes com mais FN (A=3.0, B=2.5)
- **BCE multiclasse**: sigmoid independente por classe — sem competição via softmax
- **Class weights por FN**: pesos proporcionais aos FN observados, não à frequência
- **Label smoothing** de 0,1 nos três termos

Batch de 512, Adam com lr = 1e-3 e gradient clipping em 1,0. O KAN roda em modo rápido (`model.speed()`), com a saída idêntica.

**Treino determinístico:** com a mesma entrada, a loss da época 1 mudava na terceira casa decimal de um run para outro. O treino agora usa `torch.use_deterministic_algorithms(True)`, um número fixo de threads (`KAN_THREADS=4`) e `MKL_CBWR=COMPATIBLE`. A loss da época 1, impressa com 10 casas decimais no log, serve de **impressão digital**: se ela se repete, os dois runs treinaram igual.

**Grade das B-splines:** o pykan cria a grade em [−1, 1]; fora dela a spline fica incompleta e sobra só o termo base (SiLU). Antes, a grade só era atualizada em épocas múltiplas de 50, ou seja, nunca nos treinos de 10 a 40 épocas. Agora ela é ajustada aos dados (quantis das ativações de cada camada) no início das épocas 1 a 5 (`GRID_EPOCAS`), como o `fit()` do pykan faz no começo do treino. Depois de cada ajuste, parâmetros e buffers são copiados: o pykan monta a grade nova como uma fatia de tensores do tamanho do treino, e sem a cópia o checkpoint salvo ia de 72 KB para ~188 MB.

### Fase 1 — escolha da configuração

**Script:** `src/models/selecao_kan.py`

Cada configuração é treinada por 40 épocas nos 20 pacientes de treino (mais a SVDB) e medida pelo **macro-F1 AAMI nos 4 pacientes de validação**. O teste não é usado.

| Configuração | O que muda em relação à base |
|--------------|------------------------------|
| base | `[60, 32, 16, 8]`, grid 5, k 3, λ₁ = λ₂ = 1e-4, λ_ent = 5e-3, pesos de FN |
| menor (16-8) | camadas ocultas `[16, 8]` |
| grid 3 | grid = 3 |
| regularização forte | λ₁ = λ₂ = 1e-3 |
| sem termo de entropia | λ_ent = 0 |
| sem pesos de FN | sem class weights |

**Regras de escolha**, porque com 4 pacientes a curva de validação oscila:

- a curva de cada configuração é suavizada por média móvel de 5 épocas;
- só épocas a partir da 10ª podem ser escolhidas;
- classes com menos de 50 batimentos na validação ficam fora do macro-F1 (o F tem só 16);
- entre as configurações a até 2 pontos da melhor, fica a de menos parâmetros (diferenças menores que isso são ruído com 4 pacientes, e a menor ocupa menos no ESP32).

A configuração e a época escolhidas vão para `firmware/generated_headers/kan_config.json`, que o treino final, o benchmark e a exportação leem.

### Fase 2 — treino final

**Script:** `src/models/train_custom.py`

A configuração escolhida é retreinada do zero com os **24 pacientes** de treino (os 20 mais os 4 de validação) e a SVDB, pelo número de épocas escolhido na fase 1. Nada é escolhido aqui, e o teste não é usado. O scaler final (`scaler.pkl`, que vai para o firmware) é ajustado nesses 24 pacientes.

### 5.2 — CNN 1D

Recebe as **60 features** escalonadas, tratadas como uma sequência de 60 valores (não o sinal bruto).

```
Conv(1→16, k=5) → BN → ReLU → MaxPool(2)
Conv(16→32, k=5) → BN → ReLU → MaxPool(2)
FC(32×15→64) → ReLU → FC(64→8)
```

Treinada com os 24 pacientes e a SVDB, `CrossEntropyLoss`, Adam (lr = 1e-3), 30 épocas e batch de 64; fica o estado com menor loss nos 4 pacientes de validação. Até a branch anterior, o código guardava uma referência aos pesos (`model.state_dict()` sem cópia), e na prática ficava a última época; agora os tensores do melhor estado são copiados.

### 5.3 — LSTM

Recebe as mesmas 60 features como sequência temporal de 60 passos.

```
LSTM(1→64, 1 camada, unidirecional)
→ último timestep → FC(64→8)
```

Mesmo treino da CNN 1D.

### 5.4 — XGBoost

Recebe as 60 features estruturais dos 24 pacientes e da SVDB. Gradient boosting sobre árvores de decisão — bom desempenho em dados tabulares, treino rápido.

```
n_estimators=100, max_depth=5, tree_method='hist'
```

### 5.5 — Random Forest

Recebe as 60 features estruturais dos 24 pacientes e da SVDB. Ensemble de árvores — baseline robusto, interpretável e com exportação trivial para C++.

```
n_estimators=100, max_depth=10, random_state=42
```

### 5.6 — Avaliação no padrão AAMI

**Script:** `src/analysis/aami.py`, chamado pelo `src/models/benchmark.py` e pela fase 1

Os modelos aprendem as 8 classes, e as previsões são reagrupadas nas classes da norma ANSI/AAMI EC57 (não há novo treino):

| AAMI | Tipos do MIT-BIH |
|------|------------------|
| N | N, L, R (e, j) |
| S | A (a, J, S) |
| V | V (E) |
| F | F |
| Q | B (marcapasso), f, Q |

Dois protocolos são reportados:

1. **Sem marcapasso** (principal, padrão da literatura inter-paciente): os registros 102, 104, 107 e 217 saem da avaliação, e ficam as classes N, S, V e F nos 22 registros do DS2.
2. **Com todos os registros**: as 5 classes, incluindo Q.

Por classe: Se (sensibilidade), +P (valor preditivo positivo), FPR e F1. O macro-F1 AAMI é a média do F1 de N, S, V e F.

**Análise por paciente:** no teste, quase todo S vem do paciente 232 e quase todo F do 213; o maior grupo de V é do 233. Um paciente sozinho pode mover o resultado de uma classe inteira, então o benchmark separa a sensibilidade no paciente dominante e nos demais (`aami_dominante_vs_demais.csv`).


### 5.7 — Investigação de L e R

L e R ficavam perto de 0% de sensibilidade nas 8 classes em todos os modelos. Os diagnósticos abaixo foram feitos para entender por quê, sem usar o teste para escolher nada.

**Poucos pacientes.** L vem de 109 e 207 no treino, e de 111 e 214 no teste. R vem de 118 e 124 no treino (mais 85 batimentos do 207), e de 212, 231 e 232 no teste. Nenhum dos 4 pacientes de validação tem L ou R, então a escolha do modelo não enxerga essas classes.

**O modelo decora os pacientes** (`src/analysis/diag_v1.py`, `diag_qrs.py`). Algumas features separam os 2 pacientes de L do N no treino e não no teste. Em V1, o R do teste se separa do N pela área dos últimos 40 ms (AUC 0,99), mas no treino não (0,79): o 118, quase todo o R do treino, tem área terminal negativa e 75% do QRS abaixo da linha de base.

**A normalização por paciente não é a causa** (`src/analysis/lopo_lr.py`). Deixando um paciente de L/R de fora de cada vez (leave-one-patient-out, só com pacientes de treino), um XGBoost reconhece 0 a 0,2% do L/R dele com todas as features, 0% só com as relativas ao paciente e 0 a 15% só com as absolutas (15% no R do 207). Sem o 118, 39% dos R dele viram L: o modelo vê o QRS largo, mas não sabe de qual ramo.

**O 118 em V1** (`src/analysis/plot_v1.py`). A polaridade não está trocada: o 118 tem R depois do S em V1, com S profundo (−1,11 mV) e R cedo (+11 ms), e por isso a "área dos últimos 40 ms" cai no S. O critério da AHA para bloqueio de ramo direito (tempo até o pico do R em V1 > 50 ms) cobriria o 118.

**Huang et al. (2014)** (`src/analysis/huang_lr.py`): o método do artigo (classificadores por pares N×L, N×R e L×R sobre a forma de onda de MLII + canal 1, em comitê) acha 88,5% dos R do teste. A informação está no sinal; as features feitas à mão é que não a capturam ([seção 12](#12-resultados)).

---

## Etapa 6 — Exportação para ESP32

### O problema que levou à reprojeto da exportação

Na versão 1, o modelo KAN foi exportado usando `model.auto_symbolic()`, que converte as B-splines em fórmulas matemáticas simbólicas (sin, x², tanh, etc.). Isso pareceu elegante — um único arquivo `.h` com fórmulas fechadas.

**Na prática**: a aproximação simbólica introduziu erro suficiente para reduzir a acurácia de 92% para **17%** no ESP32. O modelo no Python e o modelo no ESP32 eram matematicamente diferentes.

### Solução: forward pass numérico com as B-splines do pykan

Em vez de converter para símbolos, os **tensores brutos das B-splines** são exportados diretamente e o forward pass é reimplementado em C++ (`src/export/export_kan_cpp.py`). Por nó j da camada l:

```
out[j] = node_bias[l][j]
         + Σ_i mask[i,j] × ( scale_base[i,j] × silu(x_i)
                           + scale_sp[i,j]  × spline(x_i, grid[i], coef[i,j]) )
```

As bases B-spline são calculadas pela recursão de **Cox–de Boor** sobre o grid estendido inteiro, exatamente como o `kan/spline.py` do pykan: sem prender x ao domínio do grid, e fora dele a parte spline vale 0. A versão anterior prendia x ao domínio (clamp) e divergia do PyTorch quando alguma entrada caía fora do grid.

**Verificação antes de embarcar:** um espelho em NumPy do C++ é comparado com o PyTorch nos batimentos do `dataset.h`. A concordância é de **100%**.

### O que é exportado

**Script:** `src/export/export_all_esp32.py` (etapa 7 do pipeline), a partir dos arquivos salvos pelas etapas anteriores:

| Arquivo | Origem | Verificação |
|---------|--------|-------------|
| `kan_model.h` | `kan_best_state.pt` | espelho NumPy × PyTorch |
| `rf_model.h` | Random Forest do benchmark, via `micromlgen` | só a acurácia do Python nas amostras do `dataset.h` |
| `xgboost_model.h` | XGBoost do benchmark, árvores em `if/else` | espelho em Python das árvores exportadas × XGBoost |
| `scaler.h` | `scaler.pkl` (média e desvio das 60 features) | — |
| `dataset.h` | 400 batimentos do **teste** inter-paciente (até 50 por classe) | — |

A exportação tinha virado um esqueleto na reorganização do código em `src/`. Os exportadores foram restaurados da versão original (`exportar_kan_cpp.py` e `exportar_todos_esp32.py`, commit 123a194).

CNN1D e LSTM não são exportados: os exportadores originais foram escritos para arquiteturas diferentes das definidas hoje em `src/models/benchmark.py`.

**Defeitos conhecidos nesta branch** (encontrados ao compilar na placa e corrigidos na branch `correcoes-consolidadas`): o wrapper `predict_from_array()` do `rf_model.h` não compila, e o `xgboost_model.h` pode ter limiares inteiros escritos como `3f`, que o C++ não aceita. Além disso, o C++ do `micromlgen` vota por maioria entre as árvores, enquanto o scikit-learn faz a média das probabilidades, então o Random Forest exportado não é garantidamente igual ao do Python.

### Estimativa de tamanho na flash do ESP32

| Modelo | Estimativa | ESP32 (4MB) | ESP32-S3 (8MB+) |
|--------|-----------|-------------|-----------------|
| KAN | ~140 KB | ✓ | ✓ |
| Random Forest | ~200–500 KB | ✓ | ✓ |
| XGBoost | ~300–800 KB | ✓ | ✓ |

A medição real na placa foi feita na branch `correcoes-consolidadas`.

### Por que as features são pré-computadas no ESP32 (modo validação)

As features estruturais dependem das anotações do cardiologista (posição exata dos picos). No ESP32 em campo, essas anotações não existem — seria necessário implementar um detector de picos R em tempo real.

Para **validação do modelo no hardware**, as features são pré-computadas em Python (com todas as bibliotecas exatas) e embarcadas no `dataset.h`. O ESP32 executa somente o `predict_from_array()`, sem nenhuma extração de feature. Isso elimina completamente as divergências de implementação de wavelet e FFT.

---

## 12. Resultados

Todos os números desta seção são do **teste inter-paciente** (DS2 + marcapassos, só MIT-BIH, que o modelo nunca viu). O resultado principal é o macro-F1 AAMI sem marcapasso; L e R são a sensibilidade do KAN nas 8 classes. Cada run está descrito no `EXPERIMENTO.md`.

### Runs desta branch

| Run | Mudança | KAN | XGBoost | L / R no KAN |
|-----|---------|-----|---------|--------------|
| aa784b0 | Linha de base de L/R (49 features, uma derivação) | 67,0% | 66,2% | 0,3% / 1,1% |
| 7ebb977 | Segunda derivação, V1 (60 features) | 60,9% | **72,6%** | 0,7% / 9,5% |
| 978c0f2 | Revisão do código e leave-one-patient-out | 58,1% | 72,6% | — |
| 08b37e9 | Linha de base de Huang et al. (2014) e KAN determinístico | 60,7% | 72,6% | 0,7% / 9,3% |

- **V1:** o XGBoost ganhou 6,4 pontos, e o R do KAN passou a ter +P de 83,1% (acerta pouco R, mas quando diz R quase sempre está certo). O KAN caiu porque o F foi de 68,6% para 34,8% de sensibilidade e parte do S do paciente 232 virou V.
- **Revisão:** o KAN do 978c0f2 ainda não era determinístico (a fase 1 escolheu grid 3 com 38 épocas, antes 24); o XGBoost repetiu exatamente. A CNN1D, guardando o melhor estado de verdade, foi de 58,5% para 60,7%.
- **08b37e9:** KAN com grid 3 e 24 épocas: 91,7% de acurácia, 60,7% de macro-F1 AAMI, 36,2% de F1 macro nas 8 classes. Random Forest com semente fixa: 91,8% / 69,7%.

### Linha de base de Huang et al. (2014)

Reprodução do método do artigo no nosso DS1 → DS2 (sem os registros de marcapasso), com MLII e o canal 1:

| | Este trabalho (Se / +P) | Artigo (Se / +P) |
|---|-------------------------|------------------|
| R (comitê dos três classificadores) | **88,5% / 95,9%** | 92,8% / 88,8% |
| R (só N×R) | 99,1% / 95,6% | — |
| R (comitê, só MLII) | 57,7% / 40,2% | — |
| L (comitê) | 37,7% / 19,2% | 91,4% / 37,3% |

- O R do teste está na forma de onda de MLII + canal 1: o método acha 88,5%, enquanto o KAN e o XGBoost com as features acham 9% e 1%. As features feitas à mão é que não capturam essa informação.
- O elo fraco é o N×L (classificador de distância mínima): sozinho acha 62,4% dos L, contra 91,4% no artigo, e é sensível à unidade do RR.
- A linha de base não é usada pelo KAN nesta branch. Na `correcoes-consolidadas`, os três classificadores viram 3 features do KAN.

### Evolução da acurácia no ESP32 (fases anteriores)

| Versão | Abordagem | Python | ESP32 | Divergência |
|--------|-----------|--------|-------|-------------|
| v1 | 23 features + `auto_symbolic()` | ~92% | **~17%** | −75% |
| v2 | 46 features estruturais + De Boor | ~92% | **~91%** | −1% |

Esses números são da `main`, com o split por batimento. A diferença de 75 pontos percentuais entre Python e ESP32 na v1 foi eliminada na v2 ao abandonar a conversão simbólica e embarcar features pré-computadas.

As imagens `image.png` a `image-5.png` na raiz do repositório são resultados da `main` e não valem para esta branch.

---

## 13. Problemas Encontrados e Soluções (retirar)

| Problema | Causa Raiz | Solução |
|----------|------------|---------|
| Acurácia 17% no ESP32 | Wavelet/FFT reimplementadas em C++ divergiam do Python | Embarcar features pré-computadas; usar forward pass numérico |
| `AttributeError: layer.bias` | `MultKAN` não tem `layer.bias` | Usar `model.node_bias[l_idx]` (lista no modelo pai) |
| `TypeError: input_size + 1` | `model.width` retorna `[[46,0],...]`, não `[46,...]` | Usar `int(model.width[0][0])` |
| `TypeError: verbose` no scheduler | Parâmetro removido no PyTorch recente | Remover `verbose=False` |
| `SystemExit` no Jupyter com `argparse` | `argparse` parseia args do kernel Jupyter | Detectar Jupyter com `get_ipython()` e usar valores padrão |
| Muitas amostras descartadas | Código v1 usava `find_peaks` — falhava para morfologias anômalas | Usar anotações do CSV diretamente (`type != NC`) |
| `/` no nome do arquivo | Classe `/` do MIT-BIH é separador de diretório | Renomear para `B` imediatamente após carregar o CSV |
| Divergência 7.5% no `verify_export` | `node_scale`/`node_bias` aplicados de forma diferente | Mapear o forward pass real do pykan antes de reimplementar em C++ |
| ~98% de acurácia no teste da `main` | Mesmo paciente no treino e no teste; augment antes do split | Divisão DS1/DS2 por paciente e augment depois do split, só no treino |
| RR errado em parte dos batimentos | Anotações de ritmo e ruído (`+`, `~`) tratadas como pico vizinho | Só símbolos de batimento viram picos |
| Loss NaN no treino | Assimetria e curtose de segmentos constantes | Valem 0 nesses segmentos |
| C++ divergia do PyTorch com entradas fora do grid | Clamp de x ao domínio das B-splines | Cox–de Boor no grid estendido, sem clamp, como o pykan |
| Validação a ~99% que não refletia o teste | Validação com batimentos dos próprios pacientes de treino | 4 pacientes inteiros de validação |
| Época 3 escolhida, KAN subtreinado (47,3%) | Máximo bruto de uma curva ruidosa (4 pacientes) | Curva suavizada, época ≥ 10, F fora do critério |
| Grade das splines nunca atualizada | `update_grid` só em épocas múltiplas de 50 | Grade ajustada aos dados nas épocas 1 a 5 |
| Checkpoint do KAN com 188 MB | A grade nova do `update_grid` é uma fatia de tensores do tamanho do treino | Copiar parâmetros e buffers depois do `update_grid` (volta a 72 KB) |
| Base de origem poderia "dizer" a classe | Quase todo A viria da SVDB e quase todo N do MIT-BIH | No máximo 50% de cada classe da SVDB (`FRAC_EXTRA`) |
| L e R perto de 0% em todos os modelos | 2 pacientes de cada no treino; o modelo reconhece o paciente, não o bloqueio | Investigado (V1, leave-one-patient-out, Huang et al.); levado para a `correcoes-consolidadas` |
| Mesmo run do KAN dava números diferentes | Algoritmos não determinísticos e número de threads variável | `torch.use_deterministic_algorithms`, 4 threads, `MKL_CBWR=COMPATIBLE`; loss da época 1 como impressão digital |
| CNN1D e LSTM ficavam com a última época | `model.state_dict()` guardado sem cópia | Cópia dos tensores do melhor estado |
| Random Forest mudava a cada run | Sem semente | `random_state=42` |

---

## 14. Scripts — Referência

### Ordem de execução

```bash
# PIPELINE COMPLETO (descreva o run no EXPERIMENTO.md antes)
bash scripts/run_pipeline.sh
SO_FIGURAS_V1=1 bash scripts/run_pipeline.sh   # só as figuras de V1 (~25 min)

# OU ETAPA POR ETAPA (com as variáveis do run_pipeline.sh exportadas)
python3 scripts/wrap_ingest.py          # baixa MIT-BIH (e a SVDB); record_leads.json
python3 scripts/wrap_prepare.py         # 1 CSV por batimento (2 canais) + RR local + record_stats.json
python3 scripts/wrap_split.py           # split inter-paciente + 4 pacientes de validação
python3 scripts/wrap_augment.py         # augment do treino da fase 1
AUG_INPUT=data/processed/train_full_orig AUG_OUTPUT=data/processed/split/train_full \
    python3 scripts/wrap_augment.py     # augment do treino da fase 2
python3 scripts/wrap_pipeline_kan.py    # 60 features, scalers e .npy
python3 -m src.analysis.diag_qrs        # diagnóstico das features de QRS e RR
python3 -m src.analysis.plot_qrs        # figuras da delimitação do QRS
python3 -m src.analysis.diag_v1         # separação de cada feature de V1, treino × teste
python3 -m src.analysis.plot_v1         # figuras de V1 por paciente
python3 -m src.analysis.lopo_lr         # leave-one-patient-out de L/R (sem teste)
python3 -m src.analysis.huang_lr        # linha de base de Huang et al. (2014)
python3 -m src.models.selecao_kan       # FASE 1: escolha da configuração e da época
python3 scripts/wrap_train.py           # FASE 2: treino final com 24 pacientes
python3 -m src.models.benchmark         # compara os modelos (8 classes + AAMI)
python3 scripts/wrap_export.py          # headers C++ para o ESP32

# CONFERÊNCIA
python3 -m src.data.check_split         # nenhum paciente de teste em train/val
```

### Descrição de todos os scripts

| Script | Descrição |
|--------|-----------|
| `src/data/ingest.py` | Baixa a MIT-BIH (e a SVDB) com wfdb; derivação de cada canal |
| `src/data/prepare.py` | Corta em batimentos (2 canais); RR local; estatísticas por paciente |
| `src/data/split.py` | Split inter-paciente DS1/DS2 + marcapassos; 4 pacientes de validação; SVDB no treino |
| `src/data/augment.py` | Augment dos originais de treino (2 canais); fração máxima da SVDB por classe |
| `src/data/check_split.py` | Confere que nenhum paciente de teste aparece em train/val |
| `src/features/extract.py` | 60 features: 49 de MLII, normalizadas por paciente, e 11 de V1 |
| `src/models/pipeline_kan.py` | Extração paralela, preenchimento de V1, scalers, encoder e `.npy` |
| `src/models/kan_config.py` | Configuração do KAN (`kan_config.json`) e `build_kan` |
| `src/models/kan_treino.py` | Loop de treino do KAN, determinismo, grade das splines e escolha da época |
| `src/models/selecao_kan.py` | Fase 1: 6 configurações nos pacientes de validação |
| `src/models/train_custom.py` | Fase 2: treino final com os 24 pacientes |
| `src/models/benchmark.py` | Compara KAN, CNN1D, LSTM, XGBoost, RF no teste |
| `src/analysis/aami.py` | Avaliação AAMI (EC57) e análise por paciente |
| `src/analysis/diag_qrs.py` | Diagnóstico das features de QRS e RR por classe |
| `src/analysis/plot_qrs.py` | Figuras da delimitação do QRS em batimentos reais |
| `src/analysis/diag_v1.py` | AUC de cada feature de V1 (L × N, R × N) no treino e no teste |
| `src/analysis/plot_v1.py` | Batimento mediano de MLII e V1 por paciente de L/R |
| `src/analysis/lopo_lr.py` | Leave-one-patient-out de L/R com features todas, absolutas e relativas |
| `src/analysis/huang_lr.py` | Reprodução da linha de base de Huang et al. (2014) para N/L/R |
| `src/export/export_kan_cpp.py` | KAN → C++ (Cox–de Boor) + espelho NumPy |
| `src/export/export_all_esp32.py` | Todos os headers + verificações (etapa 7) |
| `src/export/generate_scaler_h.py` | StandardScaler → `scaler.h` (60 features) |
| `src/export/generate_dataset_h.py` | Features do teste → `dataset.h` |
| `scripts/wrap_*.py` | Rodam cada módulo de `src/` como script |
| `scripts/run_pipeline.sh` | Pipeline completo, com `EXPERIMENTO.md` no log e o tempo de cada etapa |

---

## 15. Dependências

### Python

```
torch >= 2.0
pykan                  # pip install git+https://github.com/KindXiaoming/pykan
numpy
pandas
scipy
PyWavelets (pywt)
scikit-learn
xgboost
micromlgen             # exportação do Random Forest para C++
joblib
matplotlib
seaborn
wfdb                   # download da MIT-BIH
pyyaml                 # leitura do config.yaml no benchmark
```

### Arduino / ESP32

- **Placa**: ESP32 Dev Module (para KAN, RF, XGBoost) ou ESP32-S3 (para CNN1D, LSTM)
- **Framework**: Arduino via Arduino IDE ou PlatformIO
- **Bibliotecas externas**: nenhuma — todos os `.h` gerados usam apenas `<cmath>` e `<pgmspace.h>` (built-in)
- **Baud rate**: 115200

### Configuração do Arduino IDE para ESP32

1. *File → Preferences → Additional Boards Manager URLs*:
   ```
   https://raw.githubusercontent.com/espressif/arduino-esp32/gh-pages/package_esp32_index.json
   ```
2. Instalar **esp32 by Espressif Systems** no Boards Manager
3. Selecionar **ESP32 Dev Module**
4. No `setup()`:
   ```cpp
   analogReadResolution(12);
   analogSetAttenuation(ADC_11db);
   ```

---

*TCC — Classificação de Arritmias Cardíacas via TinyML no ESP32*  
*Dataset: MIT-BIH Arrhythmia Database — PhysioNet*  
*Documentação gerada em maio de 2026 e revisada em dezembro de 2026*

---

## Repositório — Layout e Quickstart (reorganização modular)

### Estrutura de diretórios

- `EXPERIMENTO.md` — o que cada run testa e, no histórico, o resultado de cada um
- `src/` — código-fonte modular do pipeline
  - `src/data/` — ingestão (MIT-BIH e SVDB), preparação, divisão, aumento e conferência do split (`ingest.py`, `prepare.py`, `split.py`, `augment.py`, `check_split.py`)
  - `src/features/` — extração de features (`extract.py`)
  - `src/models/` — pipelines, treino em duas fases e benchmark (`pipeline_kan.py`, `kan_config.py`, `kan_treino.py`, `selecao_kan.py`, `train_custom.py`, `benchmark.py`)
  - `src/analysis/` — avaliação AAMI e diagnósticos (`aami.py`, `diag_qrs.py`, `plot_qrs.py`, `diag_v1.py`, `plot_v1.py`, `lopo_lr.py`, `huang_lr.py`)
  - `src/export/` — geradores de headers e verificação (`export_kan_cpp.py`, `export_all_esp32.py`, `generate_scaler_h.py`, `generate_dataset_h.py`)
- `data/raw/` — dados brutos do MIT-BIH e da SVDB (CSVs, `record_leads.json`, `extra_records.json`)
- `data/processed/` — dados processados (cut_beats, record_stats.json, canal1_derivacao.json, train_orig, train_full_orig, split/)
- `notebooks/` — notebooks Jupyter do projeto (`TCC_KAN.ipynb`) e o notebook que o Kaggle executa (`play.ipynb`)
- `firmware/generated_headers/` — headers gerados para o ESP32 e a configuração escolhida do KAN (`kan_config.json`)
- `benchmark_resultados/` — relatórios, tabelas AAMI, tabela da fase 1, figuras de V1 e `EXPERIMENTO.txt` de cada run
- `ArduinoCode/` — headers antigos, da `main` (split por batimento)
- `scripts/` — wrappers executáveis para os módulos e run_pipeline.sh
- `.github/workflows/run_kaggle.yml` e `.github/scripts/` — rodam o pipeline no Kaggle, esperam o fim e anexam os resultados ao run do GitHub Actions
- `*.patch` (raiz) — cópia dos patches aplicados nos commits destas branches; não são usados pelo pipeline
- `requirements.txt` — dependências do projeto
- `config.yaml` — caminhos e parâmetros globais

### Quickstart — executar o pipeline completo

1. **Instale as dependências** (recomendado em virtualenv/venv):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. **Descreva o run** na seção "Run atual" do `EXPERIMENTO.md` (ela vai para o início e o fim do log).

3. **Execute o pipeline completo:**

```bash
bash scripts/run_pipeline.sh
```

4. **Ou execute etapas separadas** com os wrappers individuais (ordem na [seção 14](#14-scripts--referência)): split antes do augment, e a fase 1 antes da fase 2.

### Notas importantes

- Os wrappers em `scripts/` usam `runpy` para executar os arquivos em `src/` sem modificar o código-fonte.
- Os dados brutos em `data/raw/` são baixados da PhysioNet pelo `wrap_ingest.py` (wfdb) na primeira execução.
- A SVDB só entra no treino. Validação e teste são só MIT-BIH.
- O teste não é usado em nenhuma escolha. Os diagnósticos de L/R que decidem algo (`lopo_lr`) usam só pacientes de treino; os que olham o teste (`diag_v1`, `huang_lr`) servem para explicar, não para escolher.
- O treino do KAN é determinístico: a loss da época 1, impressa com 10 casas, deve se repetir entre runs com o mesmo código e os mesmos dados.
- O GitHub Actions envia o notebook `notebooks/play.ipynb` para o Kaggle a cada push, apontado para a branch e o commit do push, espera o fim do run e anexa a saída como artefato `kaggle-output`. Mudanças só em arquivos `.md` ou `.png` não disparam o run.

### Próximos passos

- Usar V1, os critérios da AHA e os escores de Huang como features do KAN (feito na branch `correcoes-consolidadas`).
- Adicionar testes unitários para validar cada etapa do pipeline.
