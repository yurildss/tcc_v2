# Classificação de Arritmias Cardíacas com TinyML no ESP32

> **TCC — Trabalho de Conclusão de Curso**  
> Classificação de batimentos cardíacos em tempo real em dispositivo embarcado, usando a base MIT-BIH Arrhythmia Database, Kolmogorov-Arnold Networks e comparação com CNN1D, LSTM, XGBoost e Random Forest.

> **Sobre esta branch (`split-inter-paciente`):** primeira correção da avaliação. Aqui cada paciente fica inteiro no treino ou no teste (divisão DS1/DS2 de de Chazal et al., 2004), o augment roda só no treino e o resultado principal passa a ser o padrão AAMI. A época do KAN ainda é escolhida numa validação com batimentos dos próprios pacientes de treino, o que deixa o número um pouco otimista; isso é corrigido na branch `validacao-entre-pacientes`. A versão final do trabalho é a `correcoes-consolidadas`.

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

---

## 4. Evolução do Trabalho

O trabalho passou por três grandes fases, cada uma com aprendizados que moldaram a fase seguinte. Depois delas, uma revisão da avaliação deu origem a esta branch.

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

### Avaliação entre pacientes (esta branch)

**O problema encontrado:** na `main`, o split sorteava batimentos de cada classe, sem olhar o paciente, e o augment rodava antes do split. O mesmo paciente aparecia no treino e no teste, e o treino recebia até cópias aumentadas de batimentos de teste. Como os batimentos de uma pessoa se parecem muito entre si, o modelo reconhecia o paciente, e os 97,9% não mediam o que importa: classificar batimentos de uma pessoa nova. de Chazal et al. (2004) mostraram esse efeito e propuseram a divisão por paciente (DS1/DS2), hoje o padrão da literatura.

**O que mudou:**

1. **Divisão inter-paciente** DS1/DS2, com os 4 registros de marcapasso divididos 2 e 2, e augment depois da divisão, só no treino ([Etapa 3](#etapa-3--divisão-train--val--test))
2. **Avaliação AAMI** (EC57) no benchmark, com dois protocolos (sem marcapasso, o principal, e com todos os registros) e uma análise por paciente
3. **Features relativas ao paciente**: RR dividido pela mediana do RR do paciente e amplitudes pela mediana da amplitude do QRS dele ([Etapa 4](#etapa-4--extração-de-features))
4. **QRS delimitado no sinal**, no lugar da janela fixa de ±60 ms, e RR também em segundos
5. **Só batimentos viram picos**: anotações de ritmo, ruído e artefato deixam de ser tratadas como pico vizinho
6. **Exportação para o ESP32 restaurada**, com as B-splines do C++ iguais às do pykan

Sem vazamento, o KAN caiu de 97,9% / 96,4% (acurácia / F1 macro, 8 classes) para 73,3% / 38,2%. Esse é o resultado honesto: o que o modelo acerta em pacientes que nunca viu. Os números desta branch estão na [seção 12](#12-resultados).

### O que veio depois (branches)

| Branch | O que mudou |
|--------|-------------|
| `validacao-entre-pacientes` | Escolha da configuração e da época do KAN em 4 pacientes de validação, sem usar o teste |
| `svdb-treino` | MIT-BIH Supraventricular (SVDB) só no treino, grade das splines ajustada aos dados e RR local (49 features) |
| `lr-bloqueio-ramo` | Segunda derivação (V1, 60 features), investigação de L/R, linha de base de Huang et al. (2014) e treino determinístico |
| `correcoes-consolidadas` | Versão final: 66 features, escolha por validação cruzada por paciente, variação entre sementes, run final com os 5 modelos e teste inteiro medido no ESP32 |

---

## 5. Pipeline Completo

Ordem de execução de `scripts/run_pipeline.sh` nesta branch:

```
MIT-BIH (PhysioNet, baixada com wfdb)
    │
    ▼
src/data/ingest.py
    │  1 CSV por registro (channel_0, channel_1, sample #, type)
    │  CSV único com todos os registros, amostras renumeradas
    ▼
src/data/prepare.py
    │  Só símbolos de batimento viram picos (+, ~, | etc. viram NC)
    │  Salva 1 CSV por batimento com os 3 picos (N limitado a 8.000 por registro)
    │  Mediana do RR e da amplitude do QRS de cada paciente → record_stats.json
    ▼
src/data/split.py
    │  Inter-paciente: DS1 + 104, 107 → treino | DS2 + 102, 217 → teste
    │  Validação: 15% dos originais dos registros de treino
    │  Asserts param o pipeline se um registro estiver nos dois lados
    ▼
src/data/augment.py
    │  Só os originais de treino (data/processed/train_orig)
    │  TimeShift, Jitter, AmplitudeScale, BaselineWander, Smooth
    │  Somente nas classes deficitárias: A, B, F, R, V, f
    ▼
src/models/pipeline_kan.py  ←──── src/features/extract.py
    │  46 features, normalizadas pelo padrão do paciente
    │  Extração única e paralela (todos os núcleos)
    │  StandardScaler (fit no train) → X_*.npy, y_*.npy, r_*.npy (paciente)
    ▼
src/analysis/diag_qrs.py + plot_qrs.py
    │  Diagnóstico das features de QRS e RR e figuras da delimitação do QRS
    ▼
src/models/train_custom.py
    │  KAN [46, 32, 16, 8] em modo rápido (model.speed()), 50 épocas
    │  FBeta(β=2) + FocalPerClass + BCE + L1/L2 splines + entropia
    │  Melhor época pela acurácia na validação
    ▼
src/models/benchmark.py
    │  KAN vs CNN1D vs LSTM vs XGBoost vs Random Forest no teste inter-paciente
    │  8 classes + AAMI (sem marcapasso e com todos) + análise por paciente
    ▼
src/export/export_all_esp32.py
    │  kan_model.h (Cox–de Boor igual ao pykan) + verificação
    │  rf_model.h, xgboost_model.h + verificação
    │  scaler.h e dataset.h (400 batimentos do teste)
    ▼
firmware/generated_headers/
    Headers prontos para o ESP32
```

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

A classe N é limitada a 8.000 batimentos por registro. Só o `channel_0` (MLII na maioria dos registros) é salvo.

### Estatísticas por paciente

Para cada registro, o `prepare.py` grava em `data/processed/record_stats.json`:

- `rr_ref`: mediana dos intervalos RR entre batimentos consecutivos (amostras);
- `amp_ref`: mediana da amplitude pico-a-pico do QRS (janela de ±60 ms), em mV.

Elas não usam o rótulo de classe, só a posição dos batimentos. No ESP32, num modo "grava e analisa", dá para calcular as mesmas medianas sobre o registro gravado. A [Etapa 4](#etapa-4--extração-de-features) usa essas referências para normalizar as features.

O corte também ficou mais rápido: busca binária para achar cada segmento, um `groupby` em vez de um filtro por registro e gravação direta dos CSVs.

---

## Etapa 2 — Data Augmentation

**Script:** `src/data/augment.py` (antigo `augmentation_ecg.py`)

### Por que augmentation é necessário

O dataset MIT-BIH é fortemente desbalanceado: a classe N tem 75.052 batimentos enquanto F tem apenas 803. Treinar sem correção faria o modelo aprender a "chutar N" e obter ~70% de acurácia com zero aprendizado real.

### Proporção de augmentation por classe

A estratégia foi conservadora em classes abundantes e mais agressiva em classes raras, seguindo a lógica clínica: para classes raras, mesmo uma representação sintética imperfeita é melhor que nenhuma. As metas são as mesmas da `main`; como agora só os originais de treino entram, a parte sintética de cada classe fica maior.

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

**Regra crítica de qualidade dos dados**: o augment roda **depois** do split e lê só os originais dos registros de treino (`data/processed/train_orig`). Nenhum batimento sintético pode derivar de um batimento de validação ou de teste, e o registro de origem no nome permite conferir isso (`src/data/check_split.py`).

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
```

```
Treino : DS1 (22 registros) + 104 e 107 (marcapasso) = 24 registros
Teste  : DS2 (22 registros) + 102 e 217 (marcapasso) = 24 registros
```

**Por que dividir os marcapassos 2 e 2?** As classes B (marcapasso) e f (fusão com marcapasso) só existem nesses 4 registros. Com 2 de cada lado, as duas aparecem no treino e no teste: 104 (B e f) e 107 (B) no treino; 102 e 217 (B e f) no teste.

**Por que por paciente?** Batimentos do mesmo paciente têm características muito similares — o "estilo de ECG" de cada pessoa é único (frequência cardíaca habitual, morfologia do QRS, etc.). Com o paciente nos dois lados, o modelo reconhece o paciente em vez de classificar o batimento. Separando os pacientes, o teste mede o que importa: o desempenho em uma pessoa nova.

Ressalva conhecida da divisão: os registros 201 (DS1) e 202 (DS2) são do mesmo paciente.

### Validação

A validação é um hold-out de **15% dos batimentos originais** de cada classe, tirados dos registros de treino (semente 42). Ela serve só para escolher a melhor época do KAN e dos modelos de deep learning; o teste nunca é usado em decisões de treino.

**Limitação:** esses batimentos são dos mesmos pacientes do treino, então a validação mede desempenho intra-paciente (perto de 99%) e não reflete o teste. A branch `validacao-entre-pacientes` troca isso por pacientes inteiros de validação.

### Ordem e checagens

```
prepare (cut_beats) → SPLIT → augment (só treino)

data/processed/train_orig/<classe>/   → entrada do augment.py
data/processed/split/val/<classe>/
data/processed/split/test/<classe>/
data/processed/split/train/<classe>/  → saída do augment.py
```

O split roda **antes** do augment e para o pipeline (asserts) se houver arquivo aumentado na entrada, registro fora de DS1/DS2/marcapasso ou registro compartilhado entre treino e teste.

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

### Versão 2 — Features Estruturais (46 features) — atual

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

### As 46 features por bloco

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
```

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

**Arquitetura** (`src/models/kan_config.py`, usada igual pelo treino, benchmark e exportação):

```
[46 features] → [32] → [16] → [8 classes]
  B-splines: grid=5, k=3 (cúbicas)
```

**Loop de treino customizado:**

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
- **Label smoothing** de 0,1 nos três termos; λ₁ = λ₂ = 1e-4 e λ_ent = 5e-3

**Treino:** 50 épocas, batch de 512, Adam com lr = 1e-3, `ReduceLROnPlateau` sobre a acurácia de validação e gradient clipping em 1,0. O modelo salvo é o da época com maior acurácia na validação ([Etapa 3](#validação): pacientes de treino).

**Modo rápido:** o KAN é criado com `model.speed()`, que desliga o ramo simbólico (zerado, não contribui para a saída) e o salvamento das ativações a cada forward. A saída é idêntica e a época caiu de 66,4 s para 1,9 s. O treino lê as features já extraídas (`X_*.npy`) em vez de refazer a extração.

### 5.2 — CNN 1D

Recebe as **46 features** escalonadas, tratadas como uma sequência de 46 valores (não o sinal bruto).

```
Conv(1→16, k=5) → BN → ReLU → MaxPool(2)
Conv(16→32, k=5) → BN → ReLU → MaxPool(2)
FC(32×11→64) → ReLU → FC(64→8)
```

Treinada com `CrossEntropyLoss`, Adam (lr = 1e-3), 30 épocas e batch de 64. A ideia era ficar com o estado de menor loss de validação, mas o código guardava uma referência aos pesos (`model.state_dict()` sem cópia), e na prática fica a última época. Corrigido na branch `lr-bloqueio-ramo`.

### 5.3 — LSTM

Recebe as mesmas 46 features como sequência temporal de 46 passos.

```
LSTM(1→64, 1 camada, unidirecional)
→ último timestep → FC(64→8)
```

Mesmo treino da CNN 1D.

### 5.4 — XGBoost

Recebe as 46 features estruturais. Gradient boosting sobre árvores de decisão — bom desempenho em dados tabulares, treino rápido.

```
n_estimators=100, max_depth=5, tree_method='hist'
```

### 5.5 — Random Forest

Recebe as 46 features estruturais. Ensemble de árvores — baseline robusto, interpretável e com exportação trivial para C++.

```
n_estimators=100, max_depth=10
```

### 5.6 — Avaliação no padrão AAMI

**Script:** `src/analysis/aami.py`, chamado pelo `src/models/benchmark.py`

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
| `scaler.h` | `scaler.pkl` (média e desvio das 46 features) | — |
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

Todos os números desta seção são do **teste inter-paciente** (24 registros do DS2 + marcapassos, que o modelo nunca viu).

### Do split por batimento ao split por paciente (KAN)

| Passo | Acurácia (8 classes) | F1 macro (8 classes) |
|-------|----------------------|----------------------|
| `main` (mesmo paciente no treino e no teste) | 97,9% | 96,4% |
| Split DS1/DS2, augment só no treino | 73,3% | 38,2% |
| Correção do NaN nas features e exportação restaurada | 65,6% | 33,3% |
| RR e amplitudes relativos ao paciente (mesmo commit do treino rápido) | 73,4% | 36,6% |
| QRS delimitado no sinal, RR em segundos | 75,0% | 39,0% |

A queda de 97,9% para ~75% não é uma perda do modelo: é o efeito de parar de medir pacientes já vistos.

### AAMI sem marcapasso (protocolo principal)

O KAN fica em **91,3% de acurácia e 60,8% de macro-F1 AAMI** (N, S, V e F, 22 registros do DS2). As tabelas completas dos 5 modelos, por protocolo e por paciente, ficam em `benchmark_resultados/` a cada run (`comparacao_aami.csv`, `aami_por_paciente.csv`, `aami_dominante_vs_demais.csv` e os `*_aami_report.txt`).

### Fidelidade da exportação

O espelho em NumPy do `kan_model.h` concorda com o PyTorch em **100%** das amostras do `dataset.h`.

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
| Exportação incompleta em `src/export` | Exportadores viraram esqueleto na reorganização | Restaurados da versão original, com verificação |
| C++ divergia do PyTorch com entradas fora do grid | Clamp de x ao domínio das B-splines | Cox–de Boor no grid estendido, sem clamp, como o pykan |
| Treino lento (66,4 s por época) | Ramo simbólico e ativações salvas a cada forward; extração repetida | `model.speed()` e extração única e paralela (1,9 s por época) |
| Largura do QRS nunca passava de 120 ms | Janela fixa de ±60 ms | QRS delimitado no sinal |

A delimitação do QRS pela inclinação do sinal também foi testada nesta branch, piorou o resultado e foi revertida.

---

## 14. Scripts — Referência

### Ordem de execução

```bash
# PIPELINE COMPLETO
bash scripts/run_pipeline.sh

# OU ETAPA POR ETAPA
python3 scripts/wrap_ingest.py          # baixa a MIT-BIH e gera os CSVs
python3 scripts/wrap_prepare.py         # CSV bruto → 1 CSV por batimento + record_stats.json
python3 scripts/wrap_split.py           # split inter-paciente (DS1/DS2 + marcapassos)
python3 scripts/wrap_augment.py         # augment só dos originais de treino
python3 scripts/wrap_pipeline_kan.py    # features, scaler e .npy
python3 -m src.analysis.diag_qrs        # diagnóstico das features de QRS e RR
python3 -m src.analysis.plot_qrs        # figuras da delimitação do QRS
python3 scripts/wrap_train.py           # treina o KAN
python3 -m src.models.benchmark         # compara os modelos (8 classes + AAMI)
python3 scripts/wrap_export.py          # headers C++ para o ESP32

# CONFERÊNCIA
python3 -m src.data.check_split         # nenhum paciente de teste em train/val
```

### Descrição de todos os scripts

| Script | Descrição |
|--------|-----------|
| `src/data/ingest.py` | Baixa a MIT-BIH com wfdb e gera os CSVs rotulados |
| `src/data/prepare.py` | Corta o CSV em batimentos; estatísticas por paciente |
| `src/data/split.py` | Split inter-paciente DS1/DS2 + marcapassos; validação hold-out |
| `src/data/augment.py` | Data augmentation só dos originais de treino |
| `src/data/check_split.py` | Confere que nenhum paciente de teste aparece em train/val |
| `src/features/extract.py` | 46 features estruturais, normalizadas por paciente |
| `src/models/pipeline_kan.py` | Extração paralela, scaler, encoder e arrays `.npy` |
| `src/models/kan_config.py` | Arquitetura única do KAN (`build_kan`) |
| `src/models/train_custom.py` | Loop PyTorch com FBeta + Focal + BCE |
| `src/models/benchmark.py` | Compara KAN, CNN1D, LSTM, XGBoost, RF no teste |
| `src/analysis/aami.py` | Avaliação AAMI (EC57) e análise por paciente |
| `src/analysis/diag_qrs.py` | Diagnóstico das features de QRS e RR por classe |
| `src/analysis/plot_qrs.py` | Figuras da delimitação do QRS em batimentos reais |
| `src/export/export_kan_cpp.py` | KAN → C++ (Cox–de Boor) + espelho NumPy |
| `src/export/export_all_esp32.py` | Todos os headers + verificações (etapa 7) |
| `src/export/generate_scaler_h.py` | StandardScaler → `scaler.h` (46 features) |
| `src/export/generate_dataset_h.py` | Features do teste → `dataset.h` |
| `scripts/wrap_*.py` | Rodam cada módulo de `src/` como script |
| `scripts/run_pipeline.sh` | Pipeline completo, com o tempo de cada etapa no log |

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

- `src/` — código-fonte modular do pipeline
  - `src/data/` — ingestão, preparação, divisão, aumento e conferência do split (`ingest.py`, `prepare.py`, `split.py`, `augment.py`, `check_split.py`)
  - `src/features/` — extração de features (`extract.py`)
  - `src/models/` — pipelines, treino e benchmark (`pipeline_kan.py`, `kan_config.py`, `train_custom.py`, `benchmark.py`)
  - `src/analysis/` — avaliação AAMI e diagnósticos (`aami.py`, `diag_qrs.py`, `plot_qrs.py`)
  - `src/export/` — geradores de headers e verificação (`export_kan_cpp.py`, `export_all_esp32.py`, `generate_scaler_h.py`, `generate_dataset_h.py`)
- `data/raw/` — dados brutos do MIT-BIH (mitbih/, mit-bih-arrhythmia-database-1.0.0/, CSVs originais)
- `data/processed/` — dados processados (cut_beats, record_stats.json, train_orig, split/train, split/val, split/test)
- `notebooks/` — notebooks Jupyter do projeto (`TCC_KAN.ipynb`) e o notebook que o Kaggle executa (`play.ipynb`)
- `firmware/generated_headers/` — headers gerados para o ESP32 (kan_model.h, rf_model.h, xgboost_model.h, scaler.h, dataset.h)
- `benchmark_resultados/` — relatórios, matrizes de confusão e tabelas AAMI de cada run
- `ArduinoCode/` — headers antigos, da `main` (split por batimento)
- `scripts/` — wrappers executáveis para os módulos e run_pipeline.sh
- `.github/workflows/run_kaggle.yml` e `.github/scripts/` — rodam o pipeline no Kaggle, esperam o fim e anexam os resultados ao run do GitHub Actions
- `*.patch` (raiz) — cópia dos patches aplicados nos commits desta branch; não são usados pelo pipeline
- `requirements.txt` — dependências do projeto
- `config.yaml` — caminhos e parâmetros globais

### Quickstart — executar o pipeline completo

1. **Instale as dependências** (recomendado em virtualenv/venv):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. **Execute o pipeline completo:**

```bash
bash scripts/run_pipeline.sh
```

3. **Ou execute etapas separadas** com os wrappers individuais (ordem na [seção 14](#14-scripts--referência)): split antes do augment.

### Notas importantes

- Os wrappers em `scripts/` usam `runpy` para executar os arquivos em `src/` sem modificar o código-fonte.
- Os dados brutos em `data/raw/` são baixados da PhysioNet pelo `wrap_ingest.py` (wfdb) na primeira execução.
- Dados aumentados (`data/processed/split/train/`) vêm só dos originais de treino e **nunca** aparecem em val/test.
- O GitHub Actions envia o notebook `notebooks/play.ipynb` para o Kaggle a cada push, apontado para a branch e o commit do push, espera o fim do run e anexa a saída como artefato `kaggle-output`. Mudanças só em arquivos `.md` ou `.png` não disparam o run.

### Próximos passos

- Escolher a época e a configuração do KAN em pacientes que não estão no treino (feito na branch `validacao-entre-pacientes`).
- Adicionar testes unitários para validar cada etapa do pipeline.
