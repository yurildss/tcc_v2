# Classificação de Arritmias Cardíacas com TinyML no ESP32

> **TCC — Trabalho de Conclusão de Curso**  
> Classificação de batimentos cardíacos em tempo real em dispositivo embarcado, usando a base MIT-BIH Arrhythmia Database, Kolmogorov-Arnold Networks e comparação com CNN1D, LSTM, XGBoost e Random Forest.

> **Sobre esta branch (`main`):** aqui está a primeira versão do trabalho. Nela, batimentos do mesmo paciente aparecem no treino e no teste (ver [Etapa 3](#etapa-3--divisão-train--val--test)), então os resultados desta branch são otimistas. A avaliação entre pacientes, a escolha do modelo sem olhar o teste e a medição na placa estão nas branches seguintes (ver [O que veio depois](#o-que-veio-depois-branches)). A versão final é a `correcoes-consolidadas`.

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

O objetivo principal é **classificar batimentos cardíacos em 8 classes** (normal, bloqueios de ramo, batimentos prematuros, fusões e marcapasso) diretamente em um ESP32, em tempo real, com acurácia e recall suficientes para uso clínico de triagem.

**Objetivos específicos:**
- Processar e segmentar a base MIT-BIH de forma clinicamente correta
- Aplicar data augmentation preservando as características morfológicas dos batimentos
- Extrair features que capturem as assinaturas clínicas de cada tipo de arritmia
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

O trabalho passou por três grandes fases, cada uma com aprendizados que moldaram a fase seguinte.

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

Esta fase levou a acurácia no ESP32 para perto da do Python (~91% contra ~92%, tabela da [seção 12](#12-resultados)).

### O que veio depois (branches)

Em novembro de 2026 foi encontrado um problema na avaliação desta versão: o mesmo paciente aparecia no treino e no teste ([Etapa 3](#etapa-3--divisão-train--val--test)). As correções foram feitas em branches, uma por etapa, sem mexer na `main`:

| Branch | O que mudou |
|--------|-------------|
| `split-inter-paciente` | Divisão por paciente (DS1/DS2 de de Chazal et al., 2004), augment só no treino, avaliação AAMI, features normalizadas por paciente, exportação para o ESP32 restaurada |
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
    │  Usa as anotações (type != NC) como picos — sem find_peaks()
    │  Salva 1 CSV por batimento com os 3 picos
    │  N limitado a 8.000 por registro
    ▼
src/data/augment.py
    │  TimeShift, Jitter, AmplitudeScale, BaselineWander, Smooth
    │  Combinação de 1-3 técnicas por amostra
    │  Somente nas classes deficitárias: A, B, F, R, V, f
    ▼
src/data/split.py
    │  Sorteio estratificado por classe (NÃO é por paciente)
    │  Val 15% | Test 15% dos originais de cada classe
    │  Train = originais restantes + TODOS os aumentados
    ▼
src/models/pipeline_kan.py  ←──── src/features/extract.py
    │  46 features clínicas estruturais
    │  StandardScaler (fit no train, transform no val/test)
    │  Salva X_*.npy / y_*.npy e cria o KAN [46, 32, 16, 8]
    ▼
src/models/train_custom.py
    │  Loop PyTorch manual, 50 épocas
    │  FBeta(β=2) + FocalPerClass + BCE + L1/L2 splines + entropia
    │  Class weights por FN observados
    │  ReduceLROnPlateau, gradient clipping, grid update
    ▼
src/models/benchmark.py
    │  KAN vs CNN1D vs LSTM vs XGBoost vs Random Forest
    │  Mesmas features, mesmo split, mesmas métricas
    ▼
src/export/export_all_esp32.py
    │  Nesta branch a exportação modular está incompleta (ver Etapa 6)
    ▼
ArduinoCode/*.h
    Headers gerados pelos scripts originais, antes da reorganização em src/
```

---

## Etapa 1 — Preparação do Dataset

**Script:** `src/data/prepare.py` (antigo `cortar_batimentos.py`)

### O problema com `find_peaks()`

A abordagem inicial usava o `scipy.signal.find_peaks()` para detectar os picos R e definir os limites de cada batimento. Isso funciona razoavelmente para batimentos normais, mas falha para batimentos anômalos:

- **Classe V** (Batimento Prematuro Ventricular): o QRS é alargado e tem morfologia diferente — frequentemente não é o pico mais alto do segmento
- **Classe L/R** (Bloqueios de Ramo): o QRS pode ser negativo ou bifásico
- **Classes B e f** (marcapasso): a forma do batimento depende do estímulo do marcapasso e foge do padrão de um QRS normal

A solução foi usar diretamente as **anotações do cardiologista** já presentes na coluna `type` do CSV. Cada linha com `type != 'NC'` é uma anotação com precisão de amostra, sem nenhuma estimativa.

**Limitação desta versão:** nem toda anotação é um batimento. Mudanças de ritmo (`+`), ruído (`~`), artefatos (`|`) e outras anotações também têm `type != 'NC'` e entram como "pico vizinho", o que gera intervalos RR errados nos batimentos ao lado delas. A branch `split-inter-paciente` passa a usar só os símbolos de batimento como picos.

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

A classe N é limitada a 8.000 batimentos por registro, para não criar um dataset gigante e desbalanceado. Só o `channel_0` (MLII na maioria dos registros) é salvo.

---

## Etapa 2 — Data Augmentation

**Script:** `src/data/augment.py` (antigo `augmentation_ecg.py`)

### Por que augmentation é necessário

O dataset MIT-BIH é fortemente desbalanceado: a classe N tem 75.052 batimentos enquanto F tem apenas 803. Treinar sem correção faria o modelo aprender a "chutar N" e obter ~70% de acurácia com zero aprendizado real.

### Proporção de augmentation por classe

A estratégia foi conservadora em classes abundantes e mais agressiva em classes raras, seguindo a lógica clínica: para classes raras, mesmo uma representação sintética imperfeita é melhor que nenhuma.

| Classe | Originais | Meta | Aug% | Razão |
|--------|-----------|------|------|-------|
| N | 75.016 | 10.000 | —% | Subsample |
| L | 8.072 | 8.075 | 0% | Já suficiente |
| R | 7.256 | 8.000 | 10% | Classe abundante |
| B | 7.024 | 8.000 | 14% | Classe abundante |
| V | 7.130 | 8.000 | 12% | Classe abundante |
| A | 2.544 | 6.000 | 136% | Classe rara |
| f | 982 | 4.000 | 307% | Classe muito rara |
| F | 803 | 4.000 | 398% | Classe muito rara |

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

**Combinação de técnicas**: cada amostra aumentada sorteia entre 1 e 3 técnicas em sequência, com pesos 30%/50%/20%. O nome do arquivo registra quais técnicas foram usadas: `A_aug_jitter_amplitude_scale_42.csv`.

**Regra de qualidade dos dados**: arquivos aumentados (`_aug_`) **nunca** vão para val ou test. Val e test contêm somente batimentos reais.

**Limitação desta versão:** o augment roda **antes** da divisão. As cópias aumentadas são geradas a partir de todos os originais, inclusive dos que o split manda depois para val e test, e todas elas vão para o treino. Assim, o treino recebe versões ligeiramente alteradas de batimentos de teste. Na branch `split-inter-paciente` a ordem passa a ser split → augment, só com originais de treino.

---

## Etapa 3 — Divisão Train / Val / Test

**Script:** `src/data/split.py` (antigo `split_dataset.py`)

### Como a divisão é feita nesta versão

O split é **estratificado por classe, sorteando batimentos** (semente 42). Para cada classe, os batimentos originais são embaralhados: 15% vão para val, 15% para test, e o restante vai para train junto com **todos** os aumentados daquela classe. O paciente de origem não é considerado.

```
Train : originais restantes de cada classe + TODOS os aumentados
Val   : 15% dos originais de cada classe
Test  : 15% dos originais de cada classe
```

### Por que isso infla os resultados

O arquivo de cada batimento contém o registro de origem no nome: `A_beat_6_100_labeled.csv` → paciente `100`. Como o sorteio é por batimento, **o mesmo paciente aparece no treino, na validação e no teste**.

Isso é importante porque batimentos do mesmo paciente têm características muito similares — o "estilo de ECG" de cada pessoa é único (frequência cardíaca habitual, morfologia do QRS, etc.). Um modelo que aprendeu o ECG do paciente 100 no treino tem acurácia inflada no teste quando também há batimentos do paciente 100 no test. Somado ao augment feito antes da divisão ([Etapa 2](#etapa-2--data-augmentation)), o teste desta branch mede o reconhecimento de pacientes já vistos, e não o desempenho em um paciente novo.

Versões anteriores deste README descreviam um "modo por paciente" com `RECORDS_VAL` e `RECORDS_TEST`. Esse modo não existe no código desta branch. A divisão por paciente (DS1/DS2 de de Chazal et al., 2004, o padrão da literatura) foi implementada na branch `split-inter-paciente`.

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

### As 46 features por bloco

```
Bloco 1 — Intervalos RR [0-4]
  RR pré e pós em amostras, a razão pós/pré e cada um relativo à média dos dois.
  RR pré curto seguido de RR pós longo (razão > 1) é a assinatura de um
  batimento prematuro (A e V).

Bloco 2 — Amplitudes dos 3 picos [5-10]
  Amplitudes brutas dos picos anterior, central e posterior, a amplitude do
  central relativa à linha de base e as razões entre o central e os vizinhos.

Bloco 3 — Morfologia do QRS [11-14]
  Largura, upstroke, downstroke e assimetria, numa janela fixa de ±60 ms em
  torno do pico central. A largura é o tempo acima de 50% da amplitude do R,
  então nunca passa de 120 ms, que é justamente o limiar do bloqueio de ramo
  (L, R). Corrigido na branch split-inter-paciente, que delimita o QRS no sinal.

Bloco 4 — Segmento pré-QRS / Onda P [15-19]
  Média, desvio, máximo, assimetria e curtose antes do QRS, onde fica a onda P.
  No batimento prematuro atrial (classe A), a P chega cedo ou tem forma diferente.

Bloco 5 — Segmento pós-QRS / Onda T e ST [20-24]
  Amplitude e forma da onda T. Alterações do segmento ST.

Bloco 6 — Áreas sob a curva [25-27]
  Integral do sinal em cada região, normalizada pela frequência de amostragem.

Bloco 7 — Variância isoelétrica [28-30]
  Alta variância na linha isoelétrica pré-QRS indica atividade atrial
  desorganizada ou ruído.

Bloco 8 — FFT do segmento central [31-34]
  Calculada apenas no segmento central (±250 ms), não no sinal inteiro.
  Bandas: <5 Hz, 5–15 Hz (QRS), 15–40 Hz, >40 Hz (ruído).

Bloco 9 — Wavelet db4 level=4 [35-39]
  Energias das bandas wavelet — análise tempo-frequência do QRS.

Bloco 10 — Onda P [40-42]
  Presença (0/1), amplitude e posição relativa da onda P.
  Feature [40] é a mais discriminativa para separar classe A das demais.

Bloco 11 — Skew/Kurt por segmento [43-45]
  Assimetria do pré e do pós-QRS e curtose do segmento central.
  [43] e [44] repetem as features [18] e [23].
```

Nesta versão, RR e amplitudes são absolutos (amostras e mV). Eles carregam a frequência habitual e o ganho do eletrodo de cada paciente, o que ajuda a reconhecer o paciente quando ele está no treino e no teste. A normalização por paciente entrou na branch `split-inter-paciente`.

---

## Etapa 5 — Modelos Treinados

### 5.1 — Kolmogorov-Arnold Network (KAN)

**Por que KAN?**

As KANs diferem das MLPs tradicionais: em vez de funções de ativação fixas nos nós, as KANs aprendem funções B-spline nas arestas. Para ECG, isso traz duas vantagens práticas importantes:

1. **Interpretabilidade**: é possível visualizar exatamente como cada feature contribui para cada classe
2. **Exportabilidade**: B-splines têm coeficientes explícitos, exportáveis para C++ sem biblioteca de deep learning. E o tamanho do modelo exportado pela KAN é MUITO menor se comparado com os outros modelos testados.

![alt text](image-6.png)

**Arquitetura:**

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

**Treino:** 50 épocas, batch de 512, Adam com lr = 1e-3, `ReduceLROnPlateau` sobre a acurácia de validação e gradient clipping em 1,0. O modelo salvo é o da época com maior acurácia na validação. O `update_grid` do pykan só roda em épocas múltiplas de 50, ou seja, uma vez, no início da última época.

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

---

## Etapa 6 — Exportação para ESP32

### O problema que levou à reprojeto da exportação

Na versão 1, o modelo KAN foi exportado usando `model.auto_symbolic()`, que converte as B-splines em fórmulas matemáticas simbólicas (sin, x², tanh, etc.). Isso pareceu elegante — um único arquivo `.h` com fórmulas fechadas.

**Na prática**: a aproximação simbólica introduziu erro suficiente para reduzir a acurácia de 92% para **17%** no ESP32. O modelo no Python e o modelo no ESP32 eram matematicamente diferentes.

### Solução: forward pass numérico com algoritmo de De Boor

Em vez de converter para símbolos, os **tensores brutos das B-splines** são exportados diretamente e o forward pass é reimplementado em C++ com o mesmo algoritmo que o pykan usa internamente:

```cpp
// Algoritmo de De Boor — avaliação exata da B-spline
float bspline_eval(float x, const float* knots, const float* coef, int k) {
    // 1. Clamping ao domínio válido
    // 2. Localiza o span
    // 3. Inicializa com k+1 coeficientes locais
    // 4. Recursão De Boor
    return d[k];
}
```

**Verificação obrigatória antes de embarcar** (scripts originais):

```python
verify_export(model, X_val_t, y_val_enc, n_samples=200)
# PyTorch (referência) : 92.31%
# NumPy espelho do C++ : 91.80%   ← OK se diferença < 1%
```

### Estado da exportação nesta branch

Os headers em `ArduinoCode/` (`kan_model.h`, `rf_model.h`, `xgboost_model.h`, `cnn1d_model.h`, `lstm_model.h`, `scaler.h`, `dataset.h`) foram gerados pelos **scripts originais**, antes da reorganização do código em `src/`. Na versão modular desta branch, a exportação ficou incompleta:

- `src/export/export_kan_cpp.py` grava os tensores do KAN, mas não a função De Boor nem o `predict_from_array()`, e o `verify_export()` é só um aviso;
- `src/export/export_all_esp32.py` só define funções (a do XGBoost é um aviso) e não tem rotina principal: o `wrap_export.py` roda o arquivo, mas nada é exportado;
- `src/export/generate_dataset_h.py` grava um `dataset.h` sem dados.

A exportação completa (KAN, Random Forest, XGBoost, `scaler.h` e `dataset.h`, com verificação) foi restaurada na branch `split-inter-paciente`.

### Estratégia por modelo

| Modelo | Método de Exportação | Fidelidade |
|--------|---------------------|------------|
| **KAN** | Forward pass numérico com De Boor | Exata (diferença < 1%) |
| **Random Forest** | `micromlgen` — gera `if/else` C++ | Não garantida: o C++ vota por maioria entre as árvores, o scikit-learn faz a média das probabilidades |
| **XGBoost** | Dump das árvores → `if/else` manual | Exata |
| **CNN1D** | Pesos exportados + BN fundido na Conv | Alta (float32) |
| **LSTM** | Pesos W_ih, W_hh, b exportados | Alta (float32) |

Os headers de CNN1D e LSTM em `ArduinoCode/` vêm de arquiteturas anteriores às definidas hoje em `src/models/benchmark.py`.

**Fusão de BatchNorm na CNN**: antes de exportar, os pesos da BatchNorm são fundidos nos pesos da Conv — eliminando operações de BN em tempo de inferência sem perder precisão:

```
W_fused = W × (bn_scale / sqrt(bn_var + ε))
b_fused = (b − bn_mean) × (bn_scale / sqrt(bn_var + ε)) + bn_bias
```

### Estimativa de tamanho na flash do ESP32

| Modelo | Estimativa | ESP32 (4MB) | ESP32-S3 (8MB+) |
|--------|-----------|-------------|-----------------|
| KAN | ~140 KB | ✓ | ✓ |
| Random Forest | ~200–500 KB | ✓ | ✓ |
| XGBoost | ~300–800 KB | ✓ | ✓ |
| CNN1D | ~1–2 MB | Depende | ✓ |
| LSTM | ~2–4 MB | ✗ | ✓ |

### Por que as features são pré-computadas no ESP32 (modo validação)

As features estruturais dependem das anotações do cardiologista (posição exata dos picos). No ESP32 em campo, essas anotações não existem — seria necessário implementar um detector de picos R em tempo real.

Para **validação do modelo no hardware**, as features são pré-computadas em Python (com todas as bibliotecas exatas) e embarcadas no `dataset.h`. O ESP32 executa somente o `predict_from_array()`, sem nenhuma extração de feature. Isso elimina completamente as divergências de implementação de wavelet e FFT.

---

## 12. Resultados

![alt text](image.png)

![alt text](image-1.png)

![alt text](image-2.png)

![alt text](image-3.png)

![alt text](image-4.png)

![alt text](image-5.png)

### Benchmark no teste desta branch

`benchmark_resultados/comparacao_final.csv` (8 classes, 6.572 batimentos de teste):

| Modelo | Acurácia | F1 macro | Inferência (ms/amostra) | Tamanho do arquivo |
|--------|----------|----------|-------------------------|--------------------|
| XGBoost | 98,87% | 97,76% | 0,191 | 5.806 KB |
| Random Forest | 98,43% | 97,24% | 0,386 | 109.625 KB |
| KAN | 97,95% | 96,42% | 1,684 | 147 KB |
| CNN1D | 97,88% | 96,40% | 0,557 | 1.079 KB |
| LSTM | 97,34% | 95,53% | 1,068 | 562 KB |

**Atenção:** estes números vêm do split por batimento ([Etapa 3](#etapa-3--divisão-train--val--test)), com os mesmos pacientes no treino e no teste. Com a divisão por paciente (branch `split-inter-paciente`), o KAN cai para 73,3% de acurácia e 38,2% de F1 macro nas 8 classes. A versão final (`correcoes-consolidadas`) chega a 90,7% de acurácia e 66,9% de macro-F1 no padrão AAMI, em pacientes que o modelo nunca viu.

### Evolução da acurácia no ESP32

| Versão | Abordagem | Python | ESP32 | Divergência |
|--------|-----------|--------|-------|-------------|
| v1 | 23 features + `auto_symbolic()` | ~92% | **~17%** | −75% |
| v2 | 46 features estruturais + De Boor | ~92% | **~91%** | −1% |

A diferença de 75 pontos percentuais entre Python e ESP32 na v1 foi o maior aprendizado do trabalho. Ela foi completamente eliminada na v2 ao abandonar a conversão simbólica e embarcar features pré-computadas.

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
| ~98% de acurácia no teste | Mesmo paciente no treino e no teste; augment antes do split | Divisão por paciente (DS1/DS2), na branch `split-inter-paciente` |

---

## 14. Scripts — Referência

### Ordem de execução

```bash
# PIPELINE COMPLETO
bash scripts/run_pipeline.sh

# OU ETAPA POR ETAPA
python3 scripts/wrap_ingest.py          # baixa a MIT-BIH e gera os CSVs
python3 scripts/wrap_prepare.py         # CSV bruto → 1 CSV por batimento
python3 scripts/wrap_augment.py         # balanceia classes deficitárias
python3 scripts/wrap_split.py           # train/val/test (sorteio por classe)
python3 scripts/wrap_pipeline_kan.py    # features, scaler, .npy e modelo KAN
python3 scripts/wrap_train.py           # treina o KAN com a loss customizada
python3 -m src.models.benchmark         # compara todos os modelos
python3 scripts/wrap_export.py          # exportação (incompleta nesta branch)
```

### Descrição de todos os scripts

| Script | Nome antigo | Descrição |
|--------|-------------|-----------|
| `src/data/ingest.py` | `baixar_data_set_rotular_limpar.py` | Baixa a MIT-BIH com wfdb e gera os CSVs rotulados |
| `src/data/prepare.py` | `cortar_batimentos.py` | Corta o CSV MIT-BIH em batimentos com anotações |
| `src/data/augment.py` | `augmentation_ecg.py` | Data augmentation com combinação de técnicas |
| `src/data/split.py` | `split_dataset.py` | Split estratificado por classe (70/15/15) |
| `src/features/extract.py` | `features_estruturais.py` | 46 features estruturais clínicas |
| `src/models/pipeline_kan.py` | `kolmo_corrigido.py` | Pipeline principal: dados + modelo KAN |
| `src/models/train_custom.py` | `treino_customizado.py` | Loop PyTorch com FBeta + Focal + BCE |
| `src/models/benchmark.py` | `benchmark_modelos.py` | Compara KAN, CNN1D, LSTM, XGBoost, RF |
| `src/export/export_kan_cpp.py` | `exportar_kan_cpp.py` | KAN → C++ (incompleto nesta branch) |
| `src/export/export_all_esp32.py` | `exportar_todos_esp32.py` | Random Forest → C++ (XGBoost incompleto) |
| `src/export/generate_scaler_h.py` | `gerar_scaler_h.py` | StandardScaler → `scaler.h` (46 features) |
| `src/export/generate_dataset_h.py` | `gerar_dataset_h.py` | `dataset.h` (placeholder nesta branch) |
| `scripts/wrap_*.py` | — | Rodam cada módulo de `src/` como script |
| `scripts/run_pipeline.sh` | — | Pipeline completo, etapas 1 a 7 |

Os scripts antigos não estão no repositório (estão no `.gitignore`). O sketch do ESP32 usado nas medições desta versão (`ecg_kan_esp32.ino`) também não foi versionado.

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
  - `src/data/` — ingestão, preparação, aumento e divisão (`ingest.py`, `prepare.py`, `augment.py`, `split.py`)
  - `src/features/` — extração de features (`extract.py`)
  - `src/models/` — pipelines e treinos (`pipeline_kan.py`, `train_custom.py`, `benchmark.py`)
  - `src/export/` — geradores de headers e utilitários de exportação (`export_kan_cpp.py`, `export_all_esp32.py`, `generate_scaler_h.py`, `generate_dataset_h.py`)
- `data/raw/` — dados brutos do MIT-BIH (mitbih/, mit-bih-arrhythmia-database-1.0.0/, CSVs originais)
- `data/processed/` — dados processados gerados pelo pipeline (cut_beats, augmented, split)
- `notebooks/` — notebooks Jupyter do projeto (`TCC_KAN.ipynb`) e o notebook que o Kaggle executa (`play.ipynb`)
- `ArduinoCode/` — headers gerados pelos scripts originais (ver [Etapa 6](#etapa-6--exportação-para-esp32))
- `benchmark_resultados/` — relatórios, matrizes de confusão e `comparacao_final.csv`
- `firmware/generated_headers/` — destino dos arquivos gerados pelo pipeline modular (scaler, encoder, estado do KAN)
- `scripts/` — wrappers executáveis para os módulos (wrap_ingest.py, wrap_prepare.py, wrap_augment.py, wrap_split.py, wrap_pipeline_kan.py, wrap_train.py, wrap_export.py) e run_pipeline.sh
- `.github/workflows/run_kaggle.yml` — envia o pipeline para rodar no Kaggle a cada push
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

3. **Ou execute etapas separadas** com os wrappers individuais:

```bash
python3 scripts/wrap_ingest.py       # Ingest: baixa MIT-BIH e processa CSVs
python3 scripts/wrap_prepare.py      # Prepare: corta batimentos
python3 scripts/wrap_augment.py      # Augment: balanceia classes
python3 scripts/wrap_split.py        # Split: divide train/val/test (sorteio por classe)
python3 scripts/wrap_pipeline_kan.py # Build dataset, cria modelo KAN
python3 scripts/wrap_train.py        # Train: loop PyTorch com loss customizada
python3 -m src.models.benchmark      # Benchmark: KAN, CNN1D, LSTM, XGBoost, RF
python3 scripts/wrap_export.py       # Export: incompleto nesta branch (ver Etapa 6)
```

### Notas importantes

- Os wrappers em `scripts/` usam `runpy` para executar os arquivos em `src/` sem modificar o código-fonte.
- Se estiver trabalhando no Jupyter, importe diretamente: `from src.data.ingest import *` ou use `exec(open('src/...').read())`.
- Os dados brutos em `data/raw/` são baixados da PhysioNet pelo `wrap_ingest.py` (wfdb) na primeira execução.
- Dados aumentados **nunca** aparecem em val/test — apenas em train. Mas, como o augment roda antes do split, eles podem ter sido gerados a partir de batimentos de val/test ([Etapa 2](#etapa-2--data-augmentation)).
- O GitHub Actions (`.github/workflows/run_kaggle.yml`) envia o notebook `notebooks/play.ipynb` para o Kaggle a cada push, apontado para a branch e o commit do push. Mudanças só em arquivos `.md` ou `.png` não disparam o run.

### Próximos passos

- Implementar `verify_export()` completo com verificação De Boor numérica em `src/export/export_kan_cpp.py` (feito na branch `split-inter-paciente`).
- Dividir os dados por paciente antes do augment (feito na branch `split-inter-paciente`).
- Adicionar testes unitários para validar cada etapa do pipeline.
