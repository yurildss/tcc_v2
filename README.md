# Classificação de Arritmias Cardíacas com TinyML no ESP32

> **TCC — Trabalho de Conclusão de Curso**  
> Classificação de batimentos cardíacos em tempo real em dispositivo embarcado, usando a base MIT-BIH Arrhythmia Database, Kolmogorov-Arnold Networks e comparação com CNN1D, LSTM, XGBoost e Random Forest.

> **Sobre esta branch (`correcoes-consolidadas`):** esta é a **versão final** do trabalho. Ela junta as correções das branches anteriores (divisão por paciente, SVDB no treino, RR local, segunda derivação) e acrescenta 66 features, escolha do modelo por validação cruzada por paciente com regras escritas antes de cada run, medição da variação entre sementes, o run final com os 5 modelos e o teste inteiro rodado no ESP32. Resultado no teste inter-paciente (AAMI sem marcapasso): **KAN 90,7% de acurácia e 66,9% de macro-F1**, idêntico na placa, com 59,6 KB de flash e 4,65 ms por batimento. O histórico de cada run está no `EXPERIMENTO.md`.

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

O objetivo principal é **classificar batimentos cardíacos de pacientes que o modelo nunca viu** diretamente em um ESP32, em tempo real, e medir na própria placa o que se ganha e o que se perde em relação a modelos maiores.

O resultado principal segue o padrão **ANSI/AAMI EC57**, como os trabalhos inter-paciente da literatura: as classes N, S, V e F, sem os registros de marcapasso. A classificação em 8 classes (A, B, F, L, N, R, V, f) continua sendo o que o modelo aprende e fica como extensão.

**Objetivos específicos:**
- Processar e segmentar a base MIT-BIH de forma clinicamente correta
- Separar treino e teste por paciente, sem nenhum batimento (real ou sintético) de um paciente de teste no treino
- Aplicar data augmentation preservando as características morfológicas dos batimentos
- Extrair features que capturem as assinaturas clínicas de cada tipo de arritmia, relativas ao padrão do próprio paciente
- Escolher o modelo sem olhar o teste, com regras de decisão escritas antes de cada run
- Treinar e comparar múltiplos modelos (KAN, CNN1D, LSTM, XGBoost, Random Forest)
- Exportar o KAN e o XGBoost para C++ puro e rodar o teste inteiro no ESP32, conferindo cada previsão com o Python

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

O trabalho passou por três grandes fases antes desta versão. Depois delas, uma revisão da avaliação levou a uma sequência de branches, cada uma resolvendo um problema que a anterior expôs.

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

Esta fase chegou a 97,9% de acurácia no teste (8 classes). Esse é o estado da `main`.

### As branches de correção

Em 27 de novembro de 2026 apareceu o problema da `main`: o split sorteava batimentos sem olhar o paciente, e o augment rodava antes dele. O mesmo paciente aparecia no treino e no teste, e os 97,9% mediam o reconhecimento de pacientes já vistos. As correções vieram em branches, uma por problema:

| Branch | Problema | O que mudou | KAN (macro-F1 AAMI) |
|--------|----------|-------------|---------------------|
| `split-inter-paciente` | Mesmo paciente no treino e no teste | Divisão DS1/DS2 (de Chazal et al., 2004), augment só no treino, avaliação AAMI, features relativas ao paciente | 60,8% (8 classes: 97,9% → 75,0% de acurácia) |
| `validacao-entre-pacientes` | Época escolhida em pacientes do treino | Escolha em 4 pacientes de validação, treino final com os 24 | 55,3%, o primeiro número sem escolha pelo teste |
| `svdb-treino` | S do teste concentrado num paciente, poucos S no treino | SVDB só no treino, grade das splines ajustada, RR local | 66,3% (XGBoost 66,2%) |
| `lr-bloqueio-ramo` | L e R perto de 0% em todos os modelos | Segunda derivação (V1), diagnósticos de L/R, Huang et al. (2014), treino determinístico | 60,7% (XGBoost 72,6%) |

### Correções consolidadas (esta branch)

As correções estavam espalhadas, e a `lr-bloqueio-ramo` deixou três ganhos para aproveitar: V1, os critérios da AHA para bloqueio de ramo e os escores de Huang. Esta branch junta tudo e segue em patches, um por run. A partir do patch 5, **cada run tem a regra de decisão escrita no `EXPERIMENTO.md` antes de rodar**, sempre medida sem o teste; o teste só é registrado. Assim nenhuma decisão depende do resultado do teste.

| Patch | O que testou | Resultado | Decisão |
|-------|--------------|-----------|---------|
| 1 | RR pela média, onda P corrigida, QRS pela inclinação, critérios da AHA, escores de Huang (66 features) | KAN 60,7% → **71,4%**; S do paciente 232: 10,0% → 65,9% | fica |
| 2 | Corte das caudas das features (percentis 0,5/99,5) | 65,4%, com 3.112 alarmes falsos de F; os escores de Huang nem tinham cauda longa | desligado |
| 3 | Escores de Huang do treino fora da amostra | 70,7%; o R do XGBoost caiu de 57,6% para 1,3%, mostrando que vinha do vazamento | fica (é a versão correta) |
| 4 | Cache das features, CNN1D e LSTM só no run final | run de 140 para 72 min, números idênticos | fica |
| 5 | KAN sem os escores de Huang | as 6 configurações pioraram na validação (16-8: 78,4% → 75,7%) | os escores ficam |
| 6 | Alarmes falsos de F na escolha | a escolhida (16-8) já era a de menos falsos F | nada muda |
| 7 | Ajuste do limiar de F | validação +0,2 ponto (regra: ≥ 2) | não adotado |
| 8 | Versões fixadas e 5 sementes | números repetidos exatamente; **65,7 ± 4,0** só trocando a semente | um run isolado não mede menos de ~8 pontos |
| 9 | Escolha por validação cruzada por paciente | 16-8 com 10 épocas (antes 39); **66,8 ± 2,2** | fica |
| 10 | Destilação do XGBoost, comitê de KANs, 2 sementes por grupo | destilação +0,8 e comitê +0,9 (regra: ≥ 1) | nada adotado |

Depois dos patches, o **run final** (com CNN1D e LSTM) fixou os números da [seção 12](#12-resultados), e o **ESP32** rodou o teste inteiro pela serial, com 100% das previsões iguais às do Python ([Etapa 6](#etapa-6--exportação-para-esp32)).

**Limitações que ficaram** (discutidas na [seção 12](#12-resultados)): L e R têm 2 pacientes cada no treino e ficam perto de 0% nas 8 classes; quase todo o F do treino vem de um paciente (208), então a validação cruzada não consegue medir o F; e o modelo final usa features de duas derivações (MLII e V1). As bases CODE-15% e PTB-XL, com centenas de pacientes com bloqueio de ramo, ficam como trabalho futuro.

---

## 5. Pipeline Completo

Ordem de execução de `scripts/run_pipeline.sh` nesta branch:

```
EXPERIMENTO.md
    │  Descrição do run e regra de decisão, impressas no início e no fim do log
    ▼
src/features/cache_features.py
    │  Chave = hash do código das etapas 1-5, dos parâmetros e das versões
    │  Se o cache existe, as etapas 1-4 são puladas e as features são lidas
    ▼
src/data/ingest.py
    │  MIT-BIH (2 canais, derivação de cada um) + SVDB reamostrada para 360 Hz
    ▼
src/data/prepare.py
    │  Só símbolos de batimento viram picos; 1 CSV por batimento (2 canais)
    │  RR local (média e mediana dos 10 RR anteriores); estatísticas por paciente
    ▼
src/data/split.py
    │  Teste: DS2 + 102, 217 (só MIT-BIH) | treino: DS1 + 104, 107 + SVDB
    ▼
src/data/augment.py  (2 vezes, os 2 canais)
    │  Esticamento no tempo, jitter, escala, linha de base, suavização
    │  No máximo 50% de cada classe da SVDB
    ▼
src/models/pipeline_kan.py  ←──── src/features/extract.py + huang.py
    │  63 features do batimento + 3 escores de Huang = 66
    │  Escores do treino fora da amostra (5 grupos de pacientes)
    ▼
src/analysis/  (diagnóstico, etapa 5.5)
    │  diag_qrs, plot_qrs, diag_v1, plot_v1 (só quando a extração roda), lopo_lr
    ▼
src/models/cv_kan.py  (FASE 1)
    │  Validação cruzada nos 24 pacientes de treino, 5 grupos, 2 sementes
    │  Configuração, épocas, destilação, comitê e ajuste de S e F → kan_config.json
    ▼
src/models/train_custom.py  (FASE 2)
    │  KAN escolhido treinado com os 24 pacientes + SVDB (semente 0)
    ▼
src/models/benchmark.py
    │  KAN, XGBoost, RF (+ CNN1D e LSTM no run final) no teste inter-paciente
    │  8 classes + AAMI (sem marcapasso e com todos) + análise por paciente
    ▼
src/models/sementes_kan.py
    │  Fase 2 refeita com outras sementes; RF e XGBoost com semente variando
    ▼
src/export/export_all_esp32.py
    │  kan_model.h, xgboost_model.h, rf_model.h, scaler.h, dataset.h
    │  teste_completo.npz (features do teste inteiro, para o ESP32)
    ▼
firmware/
    medicao_esp32 (400 amostras na flash) e teste_serial_esp32 (teste inteiro)
```

Opções no topo do `run_pipeline.sh`:

| Variável | Padrão | O que faz |
|----------|--------|-----------|
| `EXTRA_DB` | `svdb` | Base extra no treino; vazio = só MIT-BIH |
| `FRAC_EXTRA` | `0.5` | Fração máxima de cada classe que pode vir da SVDB |
| `SVDB_MAX_N` | `500` | Batimentos N da SVDB guardados por registro |
| `HARMONIZAR_BANDA` | `0` | `1` = passa-baixa de 60 Hz em todos os registros das duas bases |
| `USAR_HUANG` | `1` | `0` = sem os 3 escores de Huang (63 features) |
| `SELECAO` | `cv` | Fase 1 por validação cruzada; `val` = a antiga, nos 4 pacientes de validação |
| `CV_CONFIGS`, `CV_SEMENTES`, `CV_EPOCAS` | 4 configurações 16-8, `0 1`, `40` | O que a validação cruzada compara |
| `SEMENTES` | `0 1 2 3 4 5` | Sementes refeitas na etapa 6.6; `0` desliga |
| `FINAL` / `BENCH_DL` | `0` | `1` = run final, com CNN1D e LSTM no benchmark |
| `USAR_CACHE` | `1` | `0` força a extração das features |
| `DIAGNOSTICO` | `auto` | `1` roda todos os diagnósticos (inclusive `huang_lr`) e desliga o cache; `0` nenhum |
| `SO_FIGURAS_V1` | `0` | `1` = roda só ingest, prepare e as figuras de V1 e para |
| `KAN_THREADS` | `4` | Threads do PyTorch, fixas para o treino do KAN ser reprodutível |

No GitHub Actions, `[final]` na mensagem do commit (ou a opção `final` do disparo manual) liga o run final, e a opção `rapido` reproduz só o KAN escolhido (validação cruzada só da 16-8, sem sementes extras, ~1h10).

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

Cada CSV de batimento guarda o `channel_0` e o `channel_1`. No MIT-BIH, o canal 0 é MLII na maioria dos registros, e o canal 1 é V1 em boa parte deles, mas não em todos: o `ingest.py` grava a derivação de cada canal em `data/raw/record_leads.json`, o `prepare.py` resume em `data/processed/canal1_derivacao.json`, e as features de V1 só usam o canal 1 quando ele é V1. Os escores de Huang usam o canal 1 de qualquer derivação. Os registros da SVDB não têm V1.

### RR local

Cada CSV de batimento ganha o RR local: a **média** (`rr_local_media`) e a mediana (`rr_local`) dos até 10 intervalos RR anteriores ao RR pré do batimento. Os dois usam só o passado, então dá para calcular em tempo real. As features usam a média, como o "local average RR" de de Chazal et al. (2004).

### Estatísticas por paciente

Para cada registro (MIT-BIH e SVDB), o `prepare.py` grava em `data/processed/record_stats.json`:

- `rr_ref` e `rr_media`: mediana e média dos intervalos RR entre batimentos consecutivos;
- `amp_ref` e `amp_ref_1`: mediana da amplitude pico-a-pico do QRS no canal 0 e no canal 1 (V1).

Elas não usam o rótulo de classe, só a posição dos batimentos. A [Etapa 4](#etapa-4--extração-de-features) usa essas referências para normalizar as features.

**Por que a média, e não a mediana, no RR?** Quando a arritmia domina o registro (no 232, ~80% dos batimentos são A), a mediana é o RR do próprio A, e o RR relativo dele dá ~1, "não prematuro". A média inclui as pausas, e o A volta a aparecer prematuro (~0,73). A troca foi conferida só no DS1, por validação cruzada por paciente com o XGBoost: Se de S de 48,2% para 54,8% e +P de 37,7% para 40,1%.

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
| L | 8.075 | Sim |
| R | 8.000 | Sim |
| B | 8.000 | Sim |
| V | 8.000 | Sim |
| A | 6.000 | Sim |
| f | 4.000 | Sim |
| F | 4.000 | Sim |

O F sintético sai de 421 F reais do treino, quase todos do paciente 208.

### Mistura MIT-BIH + SVDB

`FRAC_EXTRA = 0.5`: **no máximo 50% de cada classe** pode vir da SVDB. Com a mesma fração em N, A e V, a base de origem deixa de "dizer" a classe. O augmentation usa os originais do MIT-BIH quando eles existem.

### Técnicas implementadas

As técnicas foram escolhidas por não modificar as características que definem cada arritmia. Cada uma transforma os **dois canais juntos** (MLII e o canal 1):

| Técnica | Parâmetros | O que simula | O que preserva |
|---------|------------|--------------|----------------|
| **Esticamento** | fator 0,94–1,06 | Variação na frequência cardíaca e no timing | Forma do batimento |
| **Jitter** | 0.2–0.8% do std | Ruído eletrônico do eletrodo | Amplitude relativa |
| **AmplitudeScale** | ±15% | Variação de impedância entre pacientes | Razões entre amplitudes |
| **BaselineWander** | 0.05–0.5 Hz, 1–5% amp | Movimento / artefato respiratório | Frequências do QRS (>5 Hz) |
| **Smooth** | Janela 2–4 amostras | Variação no filtro do equipamento | QRS — janela pequena demais para deformar |

O esticamento substitui o antigo TimeShift, que só somava uma constante à coluna `sample #`: o sinal e os intervalos RR não mudavam, e a cópia saía idêntica ao original.

**Combinação de técnicas**: cada amostra aumentada sorteia entre 1 e 3 técnicas em sequência, com pesos 30%/50%/20%. O nome do arquivo registra as técnicas usadas e o registro de origem: `A_aug_jitter_amplitude_scale_42_src101.csv`.

**Regra crítica de qualidade dos dados**: o augment roda **depois** do split e só com originais de treino, duas vezes: uma com os pacientes de treino da fase 1 antiga (`train_orig` → `split/train`) e outra com os 24 da fase 2 (`train_full_orig` → `split/train_full`). Nenhum batimento sintético deriva de um batimento de teste. Na validação cruzada e nos escores de Huang, cada sintético acompanha o paciente de origem: sai do treino quando o paciente sai.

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
Treino : DS1 (22 registros) + 104 e 107 (marcapasso) = 24 registros + 78 da SVDB
Teste  : DS2 (22 registros) + 102 e 217 (marcapasso) = 24 registros (só MIT-BIH)
```

**Por que dividir os marcapassos 2 e 2?** As classes B (marcapasso) e f (fusão com marcapasso) só existem nesses 4 registros. Com 2 de cada lado, as duas aparecem no treino e no teste: 104 (B e f) e 107 (B) no treino; 102 e 217 (B e f) no teste.

**Por que por paciente?** Batimentos do mesmo paciente têm características muito similares — o "estilo de ECG" de cada pessoa é único (frequência cardíaca habitual, morfologia do QRS, etc.). Com o paciente nos dois lados, o modelo reconhece o paciente em vez de classificar o batimento. Separando os pacientes, o teste mede o que importa: o desempenho em uma pessoa nova.

Ressalva conhecida da divisão: os registros 201 (DS1) e 202 (DS2) são do mesmo paciente.

### Validação cruzada por paciente (escolha do KAN)

A escolha do KAN usa **validação cruzada nos 24 pacientes de treino**, em 5 grupos de pacientes ([Etapa 5](#etapa-5--modelos-treinados)). O teste nunca é usado para escolher nada.

Os 4 pacientes de validação da branch `validacao-entre-pacientes` (106, 201, 220 e 223) ainda são separados pelo split: eles servem à fase 1 antiga (`SELECAO=val`) e à escolha da época da CNN1D e da LSTM. Foram trocados na escolha do KAN porque se mostraram ruidosos demais: 196 batimentos S, 16 F e nenhum L ou R.

### Ordem e checagens

```
prepare (cut_beats) → SPLIT → augment (só treino, 2 vezes)

data/processed/train_full_orig/<classe>/  → augment → split/train_full  (24 pacientes)
data/processed/train_orig/<classe>/       → augment → split/train       (20 pacientes, SELECAO=val)
data/processed/split/val/<classe>/
data/processed/split/test/<classe>/
```

O split para o pipeline (asserts) se houver arquivo aumentado na entrada, registro desconhecido, registro compartilhado entre treino e teste ou pacientes de validação diferentes dos 4 esperados.

---

## Etapa 4 — Extração de Features

**Scripts:** `src/features/extract.py` (antigo `features_estruturais.py`), `src/features/huang.py`, `src/features/extracao.py`

### Versão 1 — Features Genéricas (23 features) — descontinuada

A primeira versão tratava o sinal como um bloco genérico:

```python
# Problemático: find_peaks falha para V, L, f
peaks, _ = find_peaks(signal, distance=int(0.4 * fs))
peak = peaks[np.argmin(np.abs(peaks - center))]
```

Além do problema de detecção, as features de wavelet e FFT eram recalculadas no ESP32 com implementações diferentes, o que contribuiu para a queda de 92% → 17% na acurácia.

### Versão 2 — Features Estruturais (66 features) — atual

A versão atual usa a posição exata da anotação:

```python
peak_indices = np.where(types != 'NC')[0]
p_prev, p_central, p_next = peak_indices
rr_pre  = samples[p_central] - samples[p_prev]   # exato, em amostras
rr_post = samples[p_next]    - samples[p_central]
```

São **63 features extraídas do batimento** e **3 escores de Huang**, calculados pelo pipeline: 66 no total.

### Normalização por paciente

Features absolutas (RR em amostras, amplitudes em mV) funcionam como uma "impressão digital" do paciente e não generalizam para pacientes novos. Com as referências da [Etapa 1](#etapa-1--preparação-do-dataset) (`rr_media`, e `amp_ref`, chamada de A abaixo):

- intervalos RR relativos são divididos pelo RR médio do paciente;
- tudo que está em mV é dividido por A (em V1, pela amplitude típica de V1), e variâncias e energias (mV²) por A².

Assim as features descrevem o batimento **relativo ao padrão do próprio paciente**. Larguras e intervalos em segundos continuam absolutos, porque tempo é fisiológico e comparável entre pessoas.

### As 66 features por bloco

```
Bloco 1 — Intervalos RR [0-4]
  [0-1] RR pré e pós relativos ao RR médio do paciente (1,0 = típico; < 1 = prematuro)
  [2]   razão RR pós / RR pré
  [3-4] RR pré e pós em segundos

Bloco 2 — Amplitudes [5-10]
  Picos anterior, central e posterior sem o nível DC (linha de base), a amplitude
  pico-a-pico do QRS e as diferenças entre o central e os vizinhos, todos / A.

Bloco 3 — Morfologia do QRS [11-14]
  Largura (s), tempo de subida, tempo de descida e fração da largura antes do pico.
  QRS delimitado pela amplitude: o pico é o maior desvio |sinal − linha de base| a até
  ±50 ms da anotação, e o QRS termina quando o desvio fica abaixo de 15% do pico por
  8 ms seguidos.

Bloco 4 — Segmento pré-QRS [15-19]
  Média, desvio, máximo, assimetria e curtose antes do QRS.

Bloco 5 — Segmento pós-QRS / Onda T e ST [20-24]
  Amplitude e forma da onda T. Alterações do segmento ST.

Bloco 6 — Áreas sob a curva [25-27]
  Integral do sinal (sem a linha de base) antes, durante e depois do QRS, / A.

Bloco 7 — Variância isoelétrica [28-30]
  Variância antes, durante e depois do QRS, / A².

Bloco 8 — FFT do segmento central [31-34]
  Segmento central (±250 ms), sem a linha de base e / A.
  Bandas: <5 Hz, 5–15 Hz (QRS), 15–40 Hz, >40 Hz (ruído).

Bloco 9 — Wavelet db4 level=4 [35-39]
  Energias das bandas wavelet do mesmo segmento normalizado.

Bloco 10 — Onda P [40-42]
  [40] intervalo do pico da P ao início do QRS (s)
  [41] amplitude da P / A (com sinal: P invertida < 0)
  [42] variância da janela da P / A²
  A P é procurada de 250 ms a 20 ms antes do início do QRS, sem voltar mais que
  metade do RR (no prematuro, a P cai sobre a T e a janela encurta). A janela antiga
  ia de 50 ms após o pico anterior até 40 ms antes do central: o máximo dela era
  quase sempre a onda T do batimento anterior, e "P presente" valia 1 em 96% dos
  batimentos.

Bloco 11 — QRS pela inclinação e S terminal [43-45]
  [43] largura do QRS pela inclinação (passa-banda de 5–25 Hz, |derivada|): pega o
       QRS inteiro, inclusive Q e S pequenos, onde a medida por amplitude [11] só pega
       a deflexão principal
  [44] duração do S terminal em MLII (critério da AHA para bloqueio de ramo direito)
  [45] curtose do segmento central
  [43] e [44] substituem duas features que eram cópias exatas de [18] e [23].

Bloco 12 — RR local [46-48]
  RR pré e pós relativos à média dos 10 RR anteriores, e essa média relativa ao RR
  médio do paciente. É o "local average RR" de de Chazal et al. (2004).

Bloco 13 — Segunda derivação, V1 [49-59]
  [49] largura do QRS em V1 (s)          [50] largura combinada MLII + V1 (s)
  [51] maior largura entre as duas (s)   [52] área do QRS em V1 (polaridade)
  [53] maior deflexão positiva / amp V1  [54] maior deflexão negativa / amp V1
  [55] nº de picos positivos no QRS (2 ou mais sugere rSR')
  [56] posição do maior pico positivo (0-1)
  [57] área dos últimos 40 ms (R' > 0, S < 0)
  [58] fração da energia na 2ª metade do QRS
  [59] fração do QRS abaixo da linha de base

Bloco 14 — Critérios da AHA (Surawicz et al., 2009) [60-62]
  [60] tempo do início do QRS ao pico do R em V1 (s): > 50 ms no bloqueio direito
  [61] largura do QRS em V1 pela inclinação (s)
  [62] largura combinada MLII + V1 pela inclinação (s): ≥ 120 ms no bloqueio

Bloco 15 — Escores de Huang et al. (2014) [63-65]
  [63] N×L: diferença das distâncias aos centroides de N e de L (> 0 = mais perto de L)
  [64] N×R: LDA com covariância ponderada sobre ICA (100 componentes por derivação)
  [65] L×R: margem de um SVM linear sobre as mesmas componentes ICA
```

**Sem V1** (alguns registros do MIT-BIH e toda a SVDB), as features de V1 e da AHA valem NaN na extração e recebem a mediana do treino no `pipeline_kan.py`, um valor neutro. O pipeline confere que elas faltam sempre juntas, porque uma única linha com NaN contaminaria todos os pesos do KAN no primeiro batch.

### Escores de Huang

A reprodução de Huang et al. (2014, BioMed Eng OnLine 13:72) na branch `lr-bloqueio-ramo` achou 88,5% dos R do teste com os mesmos 3 pacientes de R do treino, enquanto o KAN e o XGBoost com as features achavam 9% e 1%. A informação estava na forma de onda; as features feitas à mão é que não a capturavam. Aqui os três classificadores do artigo viram 3 **features contínuas** do KAN (`src/features/huang.py`):

- a entrada é `x = [janela de 200 amostras de MLII, z-score | idem do canal 1 | RR pré (s)]`, 401 valores;
- os três classificadores são **lineares** em x, então, depois de ajustados, o projetor guarda só uma matriz 3×401 e um viés: no ESP32 seriam 3 produtos escalares (~4,8 KB de pesos).

**Sem vazamento:** os escores dos batimentos de treino são calculados **fora da amostra**. Os 24 pacientes de treino são divididos em 5 grupos (os pacientes de L e R, 109, 118, 124 e 207, ficam em grupos separados), e cada grupo recebe os escores de um projetor ajustado sem ele; os sintéticos acompanham o paciente de origem. O teste usa o projetor ajustado com os 24 pacientes de treino, o mesmo que iria para o ESP32. Antes (patch 1), os escores do treino vinham de um projetor ajustado nesses mesmos batimentos: o modelo via escores confiantes demais no treino e diferentes no teste, um vazamento conhecido de empilhamento de modelos (stacking).

`USAR_HUANG=0` tira os escores (63 features). Eles ficaram pela regra do patch 5: sem eles, as 6 configurações do KAN pioraram na validação.

### Extração e cache

A extração roda uma vez só, em paralelo em todos os núcleos (`src/features/extracao.py`, ordem determinística), e grava o paciente de cada batimento para a avaliação AAMI e para os grupos da validação cruzada.

`src/features/cache_features.py` guarda as features entre runs: a chave é o hash do código das etapas 1 a 5, dos parâmetros e das versões das bibliotecas. Com a mesma chave, as features são lidas do dataset privado `tcc-v2-cache` no Kaggle e as etapas 1 a 4 são puladas. Os arrays lidos são idênticos aos que a extração produziria, e o run caiu de 140 para 72 minutos.

O corte das caudas das features (percentis 0,5/99,5 do treino, patch 2) continua no código, desligado (`CORTE_PCT=0`).

---

## Etapa 5 — Modelos Treinados

### 5.1 — Kolmogorov-Arnold Network (KAN)

**Por que KAN?**

As KANs diferem das MLPs tradicionais: em vez de funções de ativação fixas nos nós, as KANs aprendem funções B-spline nas arestas. Para ECG, isso traz duas vantagens práticas importantes:

1. **Interpretabilidade**: é possível visualizar exatamente como cada feature contribui para cada classe
2. **Exportabilidade**: B-splines têm coeficientes explícitos, exportáveis para C++ sem biblioteca de deep learning. E o tamanho do modelo exportado pela KAN é MUITO menor se comparado com os outros modelos testados.

![alt text](image-6.png)

**Arquitetura final** (escolhida pela validação cruzada, [5.2](#52--escolha-do-modelo-sem-olhar-o-teste)):

```
[66 features] → [16] → [8] → [8 classes]
  B-splines: grid=5, k=3 (cúbicas) — 17.472 parâmetros
  10 épocas
```

**Loop de treino customizado** (`src/models/kan_treino.py`):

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

É uma perda orientada à sensibilidade por construção. Batch de 512, Adam com lr = 1e-3 e gradient clipping em 1,0. O KAN roda em modo rápido (`model.speed()`), com a saída idêntica.

**Grade das B-splines:** ajustada aos dados (quantis das ativações de cada camada) no início das épocas 1 a 5 (`GRID_EPOCAS`), com cópia dos tensores depois de cada ajuste (sem ela, o checkpoint ia de 72 KB para ~188 MB).

**Treino determinístico:** `torch.use_deterministic_algorithms(True)`, 4 threads (`KAN_THREADS`) e `MKL_CBWR=COMPATIBLE`. A loss da época 1, impressa com 10 casas decimais, é a **impressão digital** de cada treino: o run final, o run das melhorias e o run rápido deram a mesma (0,8404747166 na fase 2), então treinaram exatamente o mesmo modelo. As versões de wfdb, physionet, micromlgen e pykan ficam fixadas no `requirements.txt` pelo mesmo motivo.

### 5.2 — Escolha do modelo sem olhar o teste

#### Fase 1 — validação cruzada por paciente

**Script:** `src/models/cv_kan.py` (`SELECAO=cv`, o padrão)

- Os 24 pacientes de treino são divididos em **5 grupos de pacientes**, os mesmos dos escores de Huang. Os pacientes de L e R ficam um por grupo.
- Para cada grupo, o KAN é treinado sem ele (batimentos originais e sintéticos, MIT-BIH e SVDB) e prevê os batimentos originais do MIT-BIH dele, no AAMI sem marcapasso. O scaler é reajustado sem o grupo de fora.
- A escolha usa as previsões dos 24 pacientes juntas: **macro-F1 AAMI com N, S, V e F**, média de 2 sementes, a cada 5 épocas até a 40.

**Regras, escritas antes do run:**

| Decisão | Regra |
|---------|-------|
| Configuração e épocas | A melhor; entre as que ficam a até 2 pontos dela, a de menos parâmetros |
| Destilação do XGBoost | Só concorre se superar a melhor sem destilação em pelo menos 1 ponto |
| Comitê de KANs (média dos logits de 3 sementes) | Adotado se subir pelo menos 1 ponto sobre as sementes sozinhas |
| Ajuste dos logits de S e F | Adotado se subir pelo menos 1 ponto |

O resultado do run final está no `firmware/generated_headers/kan_config.json`: **menor (16-8), 10 épocas, sem destilação, sem comitê e sem ajuste**.

**Destilação** (`src/models/professor.py`): o KAN aprende também com as probabilidades de um XGBoost que não viu o paciente daquela linha. Perda = (1 − α) × perda original + α × T² × KL(professor ‖ KAN). Ela subiu a +P de S, mas o KAN deixou de achar F: sem o grupo do paciente 208, o próprio XGBoost acha só 1,2% dos F. Não foi adotada (+0,8 ponto).

**O que a validação cruzada não mede:** 374 dos 414 F do treino são do paciente 208. Quando o grupo dele fica de fora, nenhum modelo acha F. O F continua sem medida fora do teste.

#### Fase 2 — treino final

**Script:** `src/models/train_custom.py`

A configuração escolhida é treinada do zero com os 24 pacientes de treino e a SVDB, pelas épocas escolhidas, com a semente 0. Nada é escolhido aqui, e o teste não é usado. É este modelo que vai para o ESP32.

#### Variação entre sementes

**Script:** `src/models/sementes_kan.py` (`SEMENTES="0 1 2 3 4 5"`)

A fase 2 é refeita com outras sementes (mesma configuração, mesmas épocas, mesmos dados), e cada modelo é avaliado no teste, só para registro. Para comparar, o Random Forest e um XGBoost com subamostragem (subsample e colsample de 0,8) também variam a semente. O comitê de 3 sementes seguidas (0+1+2, 3+4+5) também é registrado.

**Por que isso importa:** só trocando a semente, o KAN com 39 épocas ia de 61,7% a 70,7%. Todas as diferenças entre os runs dos patches 1 a 3 cabiam nessa faixa. Desde então, as decisões usam a validação cruzada (média de sementes), e um ganho só conta se passar da regra escrita antes.

### 5.3 — CNN 1D

Recebe as **66 features** escalonadas, tratadas como uma sequência de 66 valores (não o sinal bruto).

```
Conv(1→16, k=5) → BN → ReLU → MaxPool(2)
Conv(16→32, k=5) → BN → ReLU → MaxPool(2)
FC(32×16→64) → ReLU → FC(64→8)
```

Treinada com os 24 pacientes e a SVDB, `CrossEntropyLoss`, Adam (lr = 1e-3), 30 épocas e batch de 64; fica o estado com menor loss nos 4 pacientes de validação. Roda só no run final (`FINAL=1`), uma execução.

### 5.4 — LSTM

Recebe as mesmas 66 features como sequência temporal de 66 passos.

```
LSTM(1→64, 1 camada, unidirecional)
→ último timestep → FC(64→8)
```

Mesmo treino da CNN 1D, também só no run final.

### 5.5 — XGBoost

Recebe as 66 features dos 24 pacientes e da SVDB. Gradient boosting sobre árvores de decisão — bom desempenho em dados tabulares, treino rápido.

```
n_estimators=100, max_depth=5, tree_method='hist'   (8 classes → 800 árvores)
```

### 5.6 — Random Forest

Recebe as mesmas 66 features. Ensemble de árvores — baseline robusto e interpretável.

```
n_estimators=100, max_depth=10, random_state=42
```

### 5.7 — Avaliação no padrão AAMI

**Script:** `src/analysis/aami.py`, chamado pelo benchmark, pela validação cruzada, pelas sementes e pelo teste no ESP32

Os modelos aprendem as 8 classes, e as previsões são reagrupadas nas classes da norma ANSI/AAMI EC57 (não há novo treino):

| AAMI | Tipos do MIT-BIH |
|------|------------------|
| N | N, L, R (e, j) |
| S | A (a, J, S) |
| V | V (E) |
| F | F |
| Q | B (marcapasso), f, Q |

Dois protocolos são reportados:

1. **Sem marcapasso** (principal, padrão da literatura inter-paciente): os registros 102, 104, 107 e 217 saem da avaliação, e ficam as classes N, S, V e F (22 registros do DS2, **49.346 batimentos**).
2. **Com todos os registros**: as 5 classes, incluindo Q (24 registros, **53.737 batimentos**).

Por classe: Se (sensibilidade), +P (valor preditivo positivo), FPR e F1. O macro-F1 AAMI é a média do F1 de N, S, V e F.

**Análise por paciente:** no teste, quase todo S vem do paciente 232 e quase todo F do 213; o maior grupo de V é do 233. O benchmark separa a sensibilidade no paciente dominante e nos demais (`aami_dominante_vs_demais.csv`).

### 5.8 — Investigação de L e R

Feita na branch `lr-bloqueio-ramo` (diagnósticos em `src/analysis/`), sem usar o teste para escolher nada:

- **Poucos pacientes:** L vem de 109 e 207 no treino, e de 111 e 214 no teste. R vem de 118 e 124 no treino (mais 85 batimentos do 207), e de 212, 231 e 232 no teste.
- **O modelo decora os pacientes:** algumas features separam os 2 pacientes de L do N no treino e não no teste. Deixando um paciente de L/R de fora de cada vez (`lopo_lr.py`), um XGBoost reconhece 0 a 0,2% do L/R dele; com features só relativas ao paciente, 0%; só absolutas, 0 a 15%. A normalização por paciente não é a causa.
- **V1 e AHA:** o 118, quase todo o R do treino, tem S profundo e R cedo em V1; o critério da AHA (tempo até o pico do R em V1) o cobriria. Por isso os critérios entraram como features [60-62].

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

As bases B-spline são calculadas pela recursão de **Cox–de Boor** sobre o grid estendido inteiro, exatamente como o `kan/spline.py` do pykan: sem prender x ao domínio do grid, e fora dele a parte spline vale 0. Os pesos ficam na flash (`PROGMEM`).

### O que é exportado

**Script:** `src/export/export_all_esp32.py` (etapa 7 do pipeline):

| Arquivo | Conteúdo | Verificação no PC |
|---------|----------|-------------------|
| `kan_model.h` | KAN 16-8, 66 entradas | espelho NumPy do C++ × PyTorch |
| `xgboost_model.h` | 800 árvores em `if/else` | espelho Python das árvores × XGBoost |
| `rf_model.h` | Random Forest via `micromlgen` | voto por maioria do C++ × média do scikit-learn |
| `scaler.h` | média e desvio das 66 features | — |
| `dataset.h` | 400 batimentos do teste (50 por classe), com 9 algarismos | — |
| `teste_completo.npz` | features, rótulos, registros e previsões do Python dos 53.737 batimentos do teste | usado pelo teste pela serial |

Cuidados que vieram da compilação na placa:

- o wrapper `predict_from_array()` do `rf_model.h` usa uma instância do `RFClassifier` (o antigo não compilava);
- os literais float do XGBoost são sempre válidos em C++ (antes podia sair `3f`);
- o `dataset.h` grava os floats com 9 algarismos significativos, que voltam idênticos (com 6 casas, um valor colado num limiar de árvore mudava de lado);
- o C++ do `micromlgen` vota por maioria entre as árvores, e o scikit-learn faz a média das probabilidades. Num teste com dados reduzidos, as previsões concordaram só em 86%. O exportador agora mede essa diferença; o Random Forest não foi para a placa (o header tem ~12 MB de texto).

`python3 scripts/verificar_esp32.py --corrigir <pasta>` conserta os dois primeiros defeitos em headers gerados antes de 2/12/2026, sem mudar nenhum número.

### Medição na placa

**Placa:** ESP32-D0WD-V3 (rev 3.1), 240 MHz, flash de 4 MB, Arduino IDE 1.8.19, partição "Huge APP (3MB No OTA/1MB SPIFFS)".

**1. `firmware/medicao_esp32`** — um modelo por compilação (`MODELO` 0 = base sem modelo, 1 = KAN, 2 = XGBoost, 3 = RF), com as 400 amostras do `dataset.h` gravadas na flash. Mede a previsão de cada amostra, o tempo por batimento em ciclos de CPU, a flash, o heap e a pilha. A flash de um modelo é a diferença para o sketch base.

**2. `firmware/teste_serial_esp32`** — o **teste inteiro**. As features dos 53.737 batimentos não cabem na flash, então o PC (`scripts/teste_serial_esp32.py`) manda cada batimento pela serial (binário, 921600 baud, lotes de 16), e o ESP32 roda o modelo e devolve a classe e os ciclos de CPU. O script calcula AAMI e 8 classes com as previsões da placa, pela mesma função do pipeline, e confere cada previsão com a do Python. As previsões ficam num CSV, e o envio continua de onde parou se a conexão cair.

| | KAN | XGBoost |
|---|-----|---------|
| Acurácia / macro-F1 AAMI sem marcapasso, **medidos na placa** | 90,74% / 66,94% | 95,41% / 77,05% |
| Concordância ESP32 × Python | **100%** (53.737 de 53.737) | **100%** (53.737 de 53.737) |
| Flash do modelo (sketch − base) | **59,6 KB** | 362,6 KB |
| Tempo por batimento (média; faixa) | **4,65 ms** (4,62–4,68) | 8,11 ms (6,95–8,95) |
| RAM estática (pela queda do heap) | ~528 bytes | ~248 bytes |
| Heap durante a inferência | não usa | não usa |

- No PC, o XGBoost é 9 vezes mais rápido que o KAN. No ESP32, ele é 1,7 vez mais lento. A explicação provável é que os 363 KB de código das 800 árvores rodam da flash por um cache de 32 KB.
- Um batimento chega a cada 0,6 a 1 s, então os dois rodam em tempo real com folga.
- Nas 400 amostras do `medicao_esp32` (50 por classe), a acurácia é de 52%, porque L, R e f pesam tanto quanto o N. Essas amostras servem para conferir a fidelidade, não para medir desempenho.

### Por que as features são pré-computadas (modo validação)

As features estruturais dependem das anotações do cardiologista (posição exata dos picos) e de estatísticas do registro. No ESP32 em campo, essas anotações não existem — seria necessário implementar um detector de picos R em tempo real, que fica como trabalho futuro.

Para **validação do modelo no hardware**, as features são pré-computadas em Python e enviadas ao ESP32 (no `dataset.h` ou pela serial). O ESP32 executa somente o `predict_from_array()`. Isso isola o que se quer medir: se o modelo no C++ da placa é o mesmo do Python, e quanto ele custa.

---

## 12. Resultados

Todos os números são do **teste inter-paciente**: 24 registros do DS2 + marcapassos, só MIT-BIH, que nenhum modelo viu. KAN e XGBoost foram medidos também no ESP32, com resultado idêntico. Run final: GitHub Actions 46732109344 (commit b0fc55409).

### AAMI sem marcapasso (protocolo principal; 22 registros, 49.346 batimentos)

| Modelo | Acc | Macro-F1 | Se / +P N | Se / +P S | Se / +P V | Se / +P F |
|--------|-----|----------|-----------|-----------|-----------|-----------|
| **KAN** | 90,7 | 66,9 | 91,1 / 99,3 | 81,2 / 46,2 | 91,9 / 87,4 | 80,4 / 14,3 |
| XGBoost | 95,4 | 77,0 | 95,7 / 99,4 | 87,3 / 56,5 | 97,4 / 93,6 | 77,3 / 33,4 |
| Random Forest | 93,8 | 77,8 | 94,8 / 98,6 | 70,1 / 37,8 | 96,4 / 90,2 | 66,5 / 78,7 |
| CNN1D | 91,1 | 64,4 | — | 27,0 / 45,8 | 98,4 / 74,1 | 68,8 / 31,7 |
| LSTM | 83,1 | 51,1 | — | 21,6 / 25,7 | 87,3 / 69,6 | 42,5 / 7,6 |

CNN1D e LSTM rodam uma vez cada, só no run final. KAN, XGBoost e RF repetem exatamente a cada run com o mesmo código.

### Outras avaliações (24 registros, com 102 e 217; 53.737 batimentos)

| Modelo | AAMI com todos os registros (macro-F1) | 8 classes (Acc / macro-F1) |
|--------|----------------------------------------|----------------------------|
| KAN | 71,1 | 75,0 / 42,6 |
| XGBoost | 76,0 | 79,1 / 47,0 |
| Random Forest | 77,9 | 75,7 / 44,9 |
| CNN1D | 67,8 | 80,9 / 46,8 |
| LSTM | 50,2 | 66,7 / 34,3 |

Sensibilidade do KAN nas 8 classes: A 81%, B 41%, F 80%, L 0,1%, N 92%, R 13,7%, V 92%, f 21,2%. B e f (marcapasso) se confundem entre si; juntos, como Q no AAMI com todos os registros, o KAN reconhece 91,4% e o XGBoost 60,8%.

### Variação entre sementes (macro-F1 AAMI sem marcapasso)

| Modelo | Sementes | Média ± desvio | Faixa |
|--------|----------|----------------|-------|
| KAN 16-8, 39 épocas (patch 8) | 5 | 65,7 ± 4,0 | 61,7 – 70,7 |
| KAN 16-8, 10 épocas (validação cruzada) | 6 | 66,7 ± 2,0 | 63,8 – 69,1 |
| Random Forest | 6 | 78,2 ± 1,5 | — |
| XGBoost com subamostragem | 6 | 78,4 ± 1,5 | — |

A distância de ~10 pontos entre o KAN e as árvores é maior que o ruído das sementes.

### Validação cruzada por paciente (treino, mesmo protocolo)

| Modelo | Macro-F1 AAMI (N, S, V, F) |
|--------|----------------------------|
| KAN 16-8 (época 10, média de 2 sementes) | 58,8% |
| XGBoost | 57,7% |

Nos pacientes de treino os dois empatam; a diferença só aparece no teste. Pelo macro-F1 por classe, os ~10 pontos do teste se dividem em F 5,6, S 2,4, V 1,5 e N 0,6.

### Comparação com a literatura inter-paciente (AAMI, Se / +P em %)

| Trabalho | S | V |
|----------|---|---|
| de Chazal et al. (2004) | 75,9 / 38,5 | 77,7 / 81,9 |
| Mar et al. (2011) | 83,2 / 33,5 | 86,8 / 75,9 |
| Huang et al. (2014b) | 91,1 / 42,2 | 93,9 / 90,9 |
| KAN (média de 5 sementes) | 74,5 / 46,1 | 91,3 / 87,9 |
| XGBoost (mesmas features) | 87,3 / 56,5 | 97,4 / 93,6 |

A +P de S do KAN é maior que a dos três trabalhos, e a Se de S fica perto da de de Chazal. Em V, o KAN está no nível da literatura.

### Custo (PC × ESP32)

| Modelo | Inferência no PC | Modelo salvo | Header (texto) | ESP32 |
|--------|------------------|--------------|----------------|-------|
| KAN | 0,070 ms | 93 KB | 229 KB | 59,6 KB de flash, 4,65 ms |
| XGBoost | 0,008 ms | 1.390 KB | 1.415 KB | 362,6 KB de flash, 8,11 ms |
| Random Forest | 0,003 ms | 9.188 KB | 11.982 KB | não testado na placa |
| CNN1D | 0,014 ms | 147 KB | — | não exportado |
| LSTM | 0,156 ms | 72 KB | — | não exportado |

### Discussão

1. **De 97,9% para 90,7%:** a queda desde a `main` é o efeito de parar de avaliar pacientes já vistos (split por paciente) e de parar de escolher pelo teste. Não é perda do modelo.
2. **KAN × XGBoost:** empatam na validação cruzada por paciente; no teste, o XGBoost fica ~10 pontos acima, e mais da metade disso vem do F. Os três modelos de features acham quase os mesmos F verdadeiros (KAN 312, XGBoost 300, RF 258, de 388); a diferença está nos alarmes falsos (KAN ~1.900, XGBoost ~600, RF ~70). Duas causas: a perda do KAN é orientada à sensibilidade, e o KAN aprende funções suaves, que se estendem além dos dados, enquanto as árvores só dizem "F" na região onde viram F. Em dados tabulares, conjuntos de árvores costumam superar redes neurais; Grinsztajn, Oyallon e Varoquaux (NeurIPS 2022) atribuem isso em parte à tendência das redes a soluções suaves demais.
3. **F quase todo de um paciente:** 374 dos 414 F do treino são do 208, e o F do teste vem quase todo do 213. Qualquer ajuste no F seria feito às cegas ou olhando o teste.
4. **L e R:** no AAMI fazem parte de N e não afetam o resultado principal. Nas 8 classes, nenhum modelo reconhece L, e R fica abaixo de 17%. É uma limitação conhecida do MIT-BIH inter-paciente: 2 pacientes de cada no treino.
5. **Precisão × custo:** o KAN cabe em um sexto da flash do XGBoost e responde mais rápido no ESP32, ao custo de ~10 pontos de macro-F1.
6. **O que foi testado e não entrou:** corte das caudas, ajuste do limiar de F, destilação do XGBoost, comitê de KANs, versão sem pesos de FN e a validação em 4 pacientes.

### Trabalhos futuros

- **CODE-15%** (Telessaúde de Minas Gerais, aberta) ou **PTB-XL**, com centenas de pacientes com bloqueio de ramo, para L e R.
- Uma base externa com F anotado batimento a batimento, para validar o F.
- Comitê de KANs (registrado no teste: +1,3 ponto, abaixo da regra na validação cruzada).
- Acelerar o KAN no ESP32 sem mudar nenhuma previsão: pré-calcular as divisões das B-splines e copiar os pesos para a RAM.
- Extração das features no próprio ESP32, com detector de picos R, e aquisição das duas derivações (MLII e V1).

### Evolução da acurácia no ESP32 (fases anteriores)

| Versão | Abordagem | Python | ESP32 | Divergência |
|--------|-----------|--------|-------|-------------|
| v1 | 23 features + `auto_symbolic()` | ~92% | **~17%** | −75% |
| v2 | 46 features estruturais + De Boor | ~92% | **~91%** | −1% |
| final | 66 features, KAN 16-8, teste inteiro pela serial | 90,74% | **90,74%** | 0 (100% das previsões iguais) |

As duas primeiras linhas são da `main`, com o split por batimento. As imagens `image.png` a `image-5.png` na raiz do repositório também são da `main` e não valem para esta branch.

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
| Validação a ~99% que não refletia o teste | Validação com batimentos dos próprios pacientes de treino | Pacientes inteiros fora do treino; depois, validação cruzada por paciente |
| Grade das splines nunca atualizada | `update_grid` só em épocas múltiplas de 50 | Grade ajustada aos dados nas épocas 1 a 5 |
| Checkpoint do KAN com 188 MB | A grade nova do `update_grid` é uma fatia de tensores do tamanho do treino | Copiar parâmetros e buffers depois do `update_grid` (volta a 72 KB) |
| Mesmo run do KAN dava números diferentes | Algoritmos não determinísticos e número de threads variável | Treino determinístico; loss da época 1 como impressão digital |
| CNN1D e LSTM ficavam com a última época | `model.state_dict()` guardado sem cópia | Cópia dos tensores do melhor estado |
| S do 232 parecia "não prematuro" | RR relativo à mediana do paciente, que no 232 é o RR do próprio A | RR relativo à média do paciente e à média local |
| "P presente" em 96% dos batimentos | A janela da onda P pegava a onda T do batimento anterior | P procurada de 250 a 20 ms antes do início do QRS |
| Duas features repetidas | [43] e [44] eram cópias de [18] e [23] | Viraram largura do QRS pela inclinação e S terminal |
| TimeShift não mudava nada | Só somava uma constante à coluna `sample #` | Trocado por esticamento no tempo |
| R do XGBoost a 57,6% que não se sustentava | Escores de Huang do treino calculados dentro da amostra (stacking) | Escores fora da amostra, em 5 grupos de pacientes (R do XGBoost: 1,3%) |
| Diferenças entre runs pareciam ganhos | Só a semente movia o KAN de 61,7% a 70,7% | Validação cruzada com 2 sementes; regras escritas antes; sementes medidas |
| Runs de 140 minutos; números mudaram com uma versão nova do wfdb | Extração refeita a cada run; versões livres | Cache das features no Kaggle e versões fixadas |
| `rf_model.h` não compilava; `xgboost_model.h` com `3f` | Wrapper chamava o método sem instância; formato `.9g` | Instância do `RFClassifier`; literais float sempre válidos |
| XGBoost diferente do Python em 2 de 400 amostras na placa | `dataset.h` com 6 casas decimais | 9 algarismos significativos; teste pela serial com 100% de concordância |
| Random Forest exportado diferente do Python | `micromlgen` vota por maioria, scikit-learn faz a média | Diferença medida pelo exportador; RF fora da placa |

---

## 14. Scripts — Referência

### Ordem de execução

```bash
# PIPELINE COMPLETO (descreva o run e a regra de decisão no EXPERIMENTO.md antes)
bash scripts/run_pipeline.sh
FINAL=1 bash scripts/run_pipeline.sh                           # run final, com CNN1D e LSTM
CV_CONFIGS='menor (16-8)' SEMENTES=0 bash scripts/run_pipeline.sh   # só reproduzir o KAN

# OU ETAPA POR ETAPA (com as variáveis do run_pipeline.sh exportadas)
python3 -m src.features.cache_features  # código 0 = cache encontrado, pula as etapas 1-4
python3 scripts/wrap_ingest.py          # baixa MIT-BIH (e a SVDB); record_leads.json
python3 scripts/wrap_prepare.py         # 1 CSV por batimento (2 canais) + RR local + record_stats.json
python3 scripts/wrap_split.py           # split inter-paciente
python3 scripts/wrap_augment.py         # augment do treino da fase 1 antiga
AUG_INPUT=data/processed/train_full_orig AUG_OUTPUT=data/processed/split/train_full \
    python3 scripts/wrap_augment.py     # augment do treino final (24 pacientes)
python3 scripts/wrap_pipeline_kan.py    # 66 features (Huang fora da amostra), scalers e .npy
python3 -m src.analysis.lopo_lr         # leave-one-patient-out de L/R (sem teste)
python3 -m src.models.cv_kan            # FASE 1: validação cruzada por paciente
python3 scripts/wrap_train.py           # FASE 2: treino final com 24 pacientes
python3 -m src.models.benchmark         # compara os modelos (8 classes + AAMI)
python3 -m src.models.sementes_kan      # variação entre sementes
python3 scripts/wrap_export.py          # headers C++ e teste_completo.npz

# ESP32 (no PC, com a placa gravada; ver os README de firmware/)
python3 scripts/verificar_esp32.py --log saida_kan.txt         # fidelidade das 400 amostras
python3 scripts/teste_serial_esp32.py --porta COM7 --dados teste_completo.npz   # teste inteiro
```

### Descrição de todos os scripts

| Script | Descrição |
|--------|-----------|
| `src/data/ingest.py` | Baixa a MIT-BIH (e a SVDB, reamostrada para 360 Hz) com wfdb; derivação de cada canal |
| `src/data/prepare.py` | Corta em batimentos (2 canais); RR local; estatísticas por paciente |
| `src/data/split.py` | Split inter-paciente DS1/DS2 + marcapassos; SVDB no treino |
| `src/data/augment.py` | Augment dos originais de treino (2 canais); fração máxima da SVDB por classe |
| `src/data/check_split.py` | Confere que nenhum paciente de teste aparece em train/val |
| `src/features/extract.py` | 63 features do batimento (MLII, V1 e critérios da AHA) |
| `src/features/huang.py` | Escores N×L, N×R e L×R de Huang et al. (2014) e grupos de pacientes |
| `src/features/extracao.py` | Extração paralela de um diretório de batimentos |
| `src/features/cache_features.py` | Cache das features entre runs (chave = código + parâmetros + versões) |
| `src/models/pipeline_kan.py` | Features, escores de Huang fora da amostra, scalers, encoder e `.npy` |
| `src/models/kan_config.py` | Configuração do KAN (`kan_config.json`) e `build_kan` |
| `src/models/kan_treino.py` | Loop de treino, perda, destilação, determinismo e grade das splines |
| `src/models/cv_kan.py` | Fase 1: validação cruzada por paciente e regras de decisão |
| `src/models/selecao_kan.py` | Fase 1 antiga, nos 4 pacientes de validação (`SELECAO=val`) |
| `src/models/professor.py` | Probabilidades fora da amostra do XGBoost, para a destilação |
| `src/models/train_custom.py` | Fase 2: treino final com os 24 pacientes |
| `src/models/benchmark.py` | Compara KAN, XGBoost, RF (CNN1D e LSTM no run final) no teste |
| `src/models/sementes_kan.py` | Variação do KAN, do RF e do XGBoost entre sementes; comitês |
| `src/analysis/aami.py` | Avaliação AAMI (EC57) e análise por paciente |
| `src/analysis/diag_qrs.py`, `plot_qrs.py` | Diagnóstico e figuras das features de QRS e RR |
| `src/analysis/diag_v1.py`, `plot_v1.py` | Diagnóstico e figuras de V1 nos pacientes de L/R |
| `src/analysis/lopo_lr.py` | Leave-one-patient-out de L/R com features todas, absolutas e relativas |
| `src/analysis/huang_lr.py` | Reprodução da linha de base de Huang et al. (2014) para N/L/R |
| `src/export/export_kan_cpp.py` | KAN → C++ (Cox–de Boor) + espelho NumPy |
| `src/export/export_all_esp32.py` | Todos os headers, verificações e `teste_completo.npz` (etapa 7) |
| `src/export/generate_scaler_h.py` | StandardScaler → `scaler.h` (66 features) |
| `src/export/generate_dataset_h.py` | 400 batimentos do teste → `dataset.h` (9 algarismos) |
| `firmware/medicao_esp32/medicao_esp32.ino` | Fidelidade, tempo e memória nas 400 amostras, um modelo por compilação |
| `firmware/teste_serial_esp32/teste_serial_esp32.ino` | Recebe batimentos pela serial e devolve classe e ciclos de CPU |
| `scripts/verificar_esp32.py` | Refaz no PC as previsões das 400 amostras e compara com a saída do ESP32; `--corrigir` |
| `scripts/teste_serial_esp32.py` | Manda o teste inteiro pela serial; AAMI, 8 classes, concordância e tempo |
| `scripts/wrap_*.py` | Rodam cada módulo de `src/` como script |
| `scripts/run_pipeline.sh` | Pipeline completo, com `EXPERIMENTO.md` no log e o tempo de cada etapa |

---

## 15. Dependências

### Python

```
torch >= 2.0
pykan                  # fixado num commit: git+https://github.com/KindXiaoming/pykan@ecde4ec
numpy
pandas
scipy
PyWavelets (pywt)
scikit-learn
xgboost
micromlgen == 1.1.28   # exportação do Random Forest para C++
joblib
matplotlib
seaborn
wfdb == 5.12.0         # download da MIT-BIH e da SVDB
physionet == 0.11.0
pyyaml                 # leitura do config.yaml no benchmark
pyserial               # só no PC, para o teste pela serial (scripts/teste_serial_esp32.py)
```

As versões de pykan, wfdb, physionet e micromlgen são fixadas porque o Kaggle instala tudo a cada run: uma versão nova do wfdb mudou a chave do cache das features, e uma do pykan poderia mudar os números do KAN.

### Arduino / ESP32

- **Placa usada**: ESP32-D0WD-V3 (rev 3.1), 240 MHz, flash de 4 MB ("ESP32 Dev Module" na IDE)
- **Framework**: Arduino IDE 1.8.19, pacote **esp32 by Espressif Systems**
- **Partition Scheme**: "Huge APP (3MB No OTA/1MB SPIFFS)" — o XGBoost não cabe na partição padrão
- **Bibliotecas externas**: nenhuma — os `.h` gerados usam apenas `<cmath>` e `<pgmspace.h>` (built-in)
- **Serial**: 115200 baud no `medicao_esp32`; 921600 baud no `teste_serial_esp32`

### Configuração do Arduino IDE para ESP32

1. *File → Preferences → Additional Boards Manager URLs*:
   ```
   https://raw.githubusercontent.com/espressif/arduino-esp32/gh-pages/package_esp32_index.json
   ```
2. Instalar **esp32 by Espressif Systems** no Boards Manager
3. Selecionar **ESP32 Dev Module**, CPU a 240 MHz e a partição "Huge APP"
4. Copiar os headers do run (`kaggle-output` → `firmware/generated_headers/`) para a pasta do sketch, como explicam os README de `firmware/medicao_esp32/` e `firmware/teste_serial_esp32/`

---

## Repositório — Layout e Quickstart (reorganização modular)

### Estrutura de diretórios

- `EXPERIMENTO.md` — o run atual e o histórico de todos os runs desta branch, com a regra de decisão de cada um e o resultado
- `src/` — código-fonte modular do pipeline
  - `src/data/` — ingestão (MIT-BIH e SVDB), preparação, divisão, aumento e conferência do split
  - `src/features/` — extração das 63 features, escores de Huang, extração paralela e cache (`extract.py`, `huang.py`, `extracao.py`, `cache_features.py`)
  - `src/models/` — pipeline, treino, escolha do modelo, benchmark e sementes (`pipeline_kan.py`, `kan_config.py`, `kan_treino.py`, `cv_kan.py`, `selecao_kan.py`, `professor.py`, `train_custom.py`, `benchmark.py`, `sementes_kan.py`)
  - `src/analysis/` — avaliação AAMI e diagnósticos (`aami.py`, `diag_qrs.py`, `plot_qrs.py`, `diag_v1.py`, `plot_v1.py`, `lopo_lr.py`, `huang_lr.py`)
  - `src/export/` — geradores de headers e verificação (`export_kan_cpp.py`, `export_all_esp32.py`, `generate_scaler_h.py`, `generate_dataset_h.py`)
- `firmware/medicao_esp32/` e `firmware/teste_serial_esp32/` — sketches do ESP32, cada um com o seu README (os headers não são versionados)
- `firmware/generated_headers/` — saída do pipeline: headers, `kan_config.json`, `kan_best_state.pt` e `teste_completo.npz`
- `data/raw/` e `data/processed/` — dados brutos e processados (não versionados)
- `notebooks/` — notebooks Jupyter do projeto (`TCC_KAN.ipynb`) e o notebook que o Kaggle executa (`play.ipynb`)
- `benchmark_resultados/` — relatórios, tabelas AAMI, tabela da validação cruzada, sementes, figuras e `EXPERIMENTO.txt` de cada run
- `ArduinoCode/` — headers antigos, da `main` (split por batimento)
- `scripts/` — wrappers dos módulos, `run_pipeline.sh` e os scripts do ESP32 (`verificar_esp32.py`, `teste_serial_esp32.py`)
- `.github/workflows/run_kaggle.yml` e `.github/scripts/` — rodam o pipeline no Kaggle, anexam o cache das features, copiam o log do Kaggle para o log do job e anexam a saída como artefato `kaggle-output`
- `*.patch` (raiz) — cópia dos patches aplicados nos commits destas branches; não são usados pelo pipeline
- `requirements.txt` — dependências do projeto, com as versões fixadas
- `config.yaml` — caminhos e parâmetros globais

### Quickstart — executar o pipeline completo

1. **Instale as dependências** (recomendado em virtualenv/venv):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. **Descreva o run** na seção "Run atual" do `EXPERIMENTO.md`, com a regra de decisão, antes de rodar.

3. **Execute o pipeline completo:**

```bash
bash scripts/run_pipeline.sh
```

4. **Ou execute etapas separadas** com os wrappers individuais (ordem na [seção 14](#14-scripts--referência)).

5. **Para medir no ESP32**, siga o `README.md` de `firmware/medicao_esp32/` (400 amostras) e o de `firmware/teste_serial_esp32/` (teste inteiro pela serial).

### Notas importantes

- O teste não é usado em nenhuma escolha. A fase 1 usa a validação cruzada nos pacientes de treino, a fase 2 só treina, e os registros do teste (sementes, ajustes não adotados) ficam no `EXPERIMENTO.md` só como registro.
- A SVDB só entra no treino. Teste e avaliação são só MIT-BIH.
- O treino do KAN é determinístico: a loss da época 1, impressa com 10 casas, se repete entre runs com o mesmo código e os mesmos dados.
- O GitHub Actions envia o notebook `notebooks/play.ipynb` para o Kaggle a cada push, apontado para a branch e o commit do push. `[final]` na mensagem do commit liga o run final; no disparo manual há as opções `final` e `rapido`. Um commit com `[skip ci]`, ou que muda só arquivos `.md` ou `.png`, não dispara o run.
- Runs de referência: run final 46732109344 (com CNN1D e LSTM), melhorias do patch 10 46762601528, rápido com o `teste_completo.npz` 46987094811.

### Próximos passos

- Validar L e R numa base com mais pacientes com bloqueio de ramo (CODE-15%, PTB-XL).
- Detector de picos R e extração das features no ESP32, para o modo de campo.
- Adicionar testes unitários para validar cada etapa do pipeline.
