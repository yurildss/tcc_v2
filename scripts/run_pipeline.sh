#!/usr/bin/env bash
set -euo pipefail

# Mostra quanto tempo cada etapa levou (para achar gargalos)
INICIO_TOTAL=$SECONDS
etapa_ini=$SECONDS
tempo() { echo "   ⏱  $1: $(( (SECONDS - etapa_ini) / 60 )) min $(( (SECONDS - etapa_ini) % 60 )) s"; etapa_ini=$SECONDS; }

# ---------------------------------------------------------------- descrição
# EXPERIMENTO.md descreve o que este run testa. Vai para o início e o fim do
# log e para benchmark_resultados/, junto com branch e commit.
descrever_experimento() {
    local branch commit
    branch=$(git for-each-ref --format='%(refname:short)' refs/remotes/origin 2>/dev/null \
             | grep -v '^origin$' | grep -v HEAD | sed 's#^origin/##' | head -1 || true)
    commit=$(git log -1 --format='%h %ci — %s' 2>/dev/null || echo "?")
    echo "##################################################################"
    echo "# EXPERIMENTO"
    echo "#   branch : ${branch:-?}"
    echo "#   commit : ${commit}"
    echo "##################################################################"
    if [ -f EXPERIMENTO.md ]; then
        # sem o comentário HTML de instruções
        sed '/<!--/,/-->/d' EXPERIMENTO.md
    else
        echo "(sem EXPERIMENTO.md nesta branch)"
    fi
    echo "##################################################################"
}
descrever_experimento
mkdir -p benchmark_resultados
{ descrever_experimento; } > benchmark_resultados/EXPERIMENTO.txt


# ---------------------------------------------------------------- experimento
# Branch svdb-treino: junta a MIT-BIH Supraventricular (SVDB) SÓ NO TREINO.
# Validação e teste continuam MIT-BIH (DS2), comparáveis com os runs anteriores.
#   EXTRA_DB=""          -> só MIT-BIH (igual à branch validacao-entre-pacientes)
#   HARMONIZAR_BANDA=1   -> passa-baixa de 60 Hz em todos os registros
#   FRAC_EXTRA=0.5       -> no máximo 50% de cada classe vem da SVDB
#   SVDB_MAX_N=500       -> N da SVDB guardados por registro
export EXTRA_DB="${EXTRA_DB-svdb}"
export HARMONIZAR_BANDA="${HARMONIZAR_BANDA:-0}"
export FRAC_EXTRA="${FRAC_EXTRA:-0.5}"
export SVDB_MAX_N="${SVDB_MAX_N:-500}"
# USAR_HUANG=1 -> os 3 escores de Huang et al. (2014, BioMed Eng OnLine 13:72)
#   entram como features 63-65 (66 no total), calculados fora da amostra no
#   treino. Ficam pela regra definida antes do run 9804d628e: sem eles, a
#   melhor configuração da fase 1 deu 76,0% na validação, abaixo do limite de
#   76,4% (com eles, 78,4%), e as 6 configurações pioraram de 0,9 a 2,7 pontos.
#   USAR_HUANG=0 tira os escores (63 features). Não mexe no cache das features.
export USAR_HUANG="${USAR_HUANG:-1}"
# SO_FIGURAS_V1=1 -> roda só ingest + prepare + figuras de V1 e para (~25 min).
#   Para diagnóstico de dados, sem treinar nada. Volte para 0 no run seguinte.
export SO_FIGURAS_V1="${SO_FIGURAS_V1:-0}"
echo "Experimento: EXTRA_DB='${EXTRA_DB}' HARMONIZAR_BANDA=${HARMONIZAR_BANDA} FRAC_EXTRA=${FRAC_EXTRA} SVDB_MAX_N=${SVDB_MAX_N} USAR_HUANG=${USAR_HUANG} SO_FIGURAS_V1=${SO_FIGURAS_V1}"


# ---------------------------------------------------------------- velocidade
# Nada aqui muda o modelo nem os números: só evita refazer o que já foi feito.
#   Cache de features (src/features/cache_features.py): se o código das etapas
#     1-5 e os parâmetros acima são os mesmos de um run anterior, as features
#     são lidas do dataset privado tcc-v2-cache no Kaggle (o CI anexa e
#     atualiza) e as etapas 1-4 são puladas. USAR_CACHE=0 força a extração.
#   FINAL=1 ("[final]" na mensagem do commit): run para o texto do TCC, com
#     CNN1D e LSTM no benchmark (BENCH_DL=1). Nos runs de ajuste eles ficam
#     de fora; KAN, XGBoost e RF rodam sempre.
#   DIAGNOSTICO=auto: os diagnósticos que leem os batimentos (diag_qrs,
#     plot_qrs, diag_v1, plot_v1) rodam só quando a extração roda (com o
#     cache, sairiam iguais aos do run que gravou o cache); lopo_lr roda
#     sempre. DIAGNOSTICO=1 desliga o cache e roda todos, inclusive huang_lr.
#     DIAGNOSTICO=0 não roda nenhum.
export FINAL="${FINAL:-0}"
# SEMENTES: a fase 2 é refeita com cada semente e avaliada no teste (média e
#   desvio do KAN, e comitês de 3 sementes seguidas). A semente 0 é o modelo
#   principal, que só é lido. Cada semente a mais custa ~3 min (16-8, 10
#   épocas). SEMENTES=0 desliga.
export SEMENTES="${SEMENTES:-0 1 2 3 4 5}"
export BENCH_DL="${BENCH_DL:-$FINAL}"
DIAGNOSTICO="${DIAGNOSTICO:-auto}"
# EXTENSAO (branch calibracao-e-fan): scripts de src/extensao rodados depois da
#   extração, na ordem, como "modulo" ou "modulo:argumentos". Eles leem as
#   pastas de CSV dos batimentos (cv_orig, test, train_full), que só existem
#   quando as etapas 1-4 rodam; por isso o cache é desligado. EXTENSAO_SO=1
#   para o pipeline depois deles (a KAN, o benchmark e o export não mudam
#   nesta branch). EXTENSAO="" volta ao pipeline normal.
#   Run 1 (3b4079c): só os pacientes de treino (DS1). Run 2 (d7f69a8): o DS2
#   (--teste), uma única vez, depois da regra no EXPERIMENTO.md (e2d0adc).
#   O DS2 já foi usado: o padrão voltou a vazio para ele não rodar de novo.
EXTENSAO="${EXTENSAO-}"
EXTENSAO_SO="${EXTENSAO_SO:-1}"
if [ -n "${EXTENSAO}" ]; then
    export USAR_CACHE=0
    DIAGNOSTICO="${DIAGNOSTICO_EXTENSAO:-0}"
fi
if [ "${SO_FIGURAS_V1}" = "1" ] || [ "${DIAGNOSTICO}" = "1" ]; then
    export USAR_CACHE=0
fi
export USAR_CACHE="${USAR_CACHE:-1}"
if python3 -m src.features.cache_features; then CACHE_HIT=1; else CACHE_HIT=0; fi
echo "Velocidade: FINAL=${FINAL} BENCH_DL=${BENCH_DL} DIAGNOSTICO=${DIAGNOSTICO} USAR_CACHE=${USAR_CACHE} (cache encontrado: ${CACHE_HIT})"

if [ "${CACHE_HIT}" = "1" ]; then
echo "1-4/7 - Ingest, prepare, split e augment PULADOS: features no cache"
else
echo "1/7 - Ingest raw data"
python3 scripts/wrap_ingest.py
tempo "ingest"

echo "2/7 - Prepare: cortar batimentos"
python3 scripts/wrap_prepare.py
tempo "prepare"

if [ "${SO_FIGURAS_V1}" = "1" ]; then
    echo "2.5/7 - Figuras de V1 (SO_FIGURAS_V1=1: o pipeline para aqui)"
    python3 -m src.analysis.plot_v1
    tempo "figuras V1"
    echo "Pipeline interrompido de propósito (SO_FIGURAS_V1=1) em $(( (SECONDS - INICIO_TOTAL) / 60 )) min."
    echo
    echo "Resultados acima referem-se a:"
    descrever_experimento
    exit 0
fi

echo "3/7 - Split inter-paciente (antes do augmentation)"
python3 scripts/wrap_split.py
tempo "split"

echo "4/7 - Augment (somente treino)"
echo "  treino da fase 1 (20 pacientes)"
python3 scripts/wrap_augment.py
echo "  treino final da fase 2 (24 pacientes = treino + validação)"
AUG_INPUT=data/processed/train_full_orig AUG_OUTPUT=data/processed/split/train_full \
    python3 scripts/wrap_augment.py
tempo "augment"
fi

echo "5/7 - Extract + build pipeline"
python3 scripts/wrap_pipeline_kan.py
tempo "extração de features"

if [ -n "${EXTENSAO}" ]; then
    echo "5.1/7 - Extensão (src/extensao): ${EXTENSAO}"
    # Cada script abre 4 processos. Com KAN_THREADS=4 (o padrão) seriam 16
    # threads em 4 CPUs, e o run 52224540288 passou de 5 h sem terminar. Aqui
    # cada processo usa 1 thread. Cada script tem um limite de tempo, para o
    # pipeline sempre terminar antes do limite do job e o log voltar.
    declare -A LIMITE=([calibracao]=130 [fan]=20 [sinal]=100)
    for item in ${EXTENSAO}; do
        modulo="${item%%:*}"
        args=""
        if [ "${item}" != "${modulo}" ]; then args="${item#*:}"; args="${args//,/ }"; fi
        lim="${LIMITE[$modulo]:-60}"
        echo "=================================================================="
        echo "  $(date -u +%H:%M) UTC | python3 -m src.extensao.${modulo} ${args} | limite ${lim} min"
        echo "=================================================================="
        # shellcheck disable=SC2086
        KAN_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 \
            timeout -k 60 "${lim}m" python3 -m "src.extensao.${modulo}" ${args} \
            || echo "AVISO: src.extensao.${modulo} ${args} parou com o código $? (124 = limite de ${lim} min)"
        pkill -f "src.extensao.${modulo}" 2>/dev/null || true
        tempo "extensão ${modulo} ${args}"
    done
    if [ "${EXTENSAO_SO}" = "1" ]; then
        echo "Pipeline interrompido de propósito depois da extensão (EXTENSAO_SO=1) em $(( (SECONDS - INICIO_TOTAL) / 60 )) min."
        echo
        echo "Resultados acima referem-se a:"
        descrever_experimento
        exit 0
    fi
fi

echo "5.5/7 - Diagnóstico das features de QRS, RR e V1 (DIAGNOSTICO=${DIAGNOSTICO})"
if [ "${DIAGNOSTICO}" != "0" ] && [ "${CACHE_HIT}" = "0" ]; then
    python3 -m src.analysis.diag_qrs
    python3 -m src.analysis.plot_qrs
    python3 -m src.analysis.diag_v1
    python3 -m src.analysis.plot_v1
elif [ "${DIAGNOSTICO}" != "0" ]; then
    echo "  diag_qrs, plot_qrs, diag_v1 e plot_v1 pulados (iguais aos do run que gravou o cache)"
fi
if [ "${DIAGNOSTICO}" != "0" ]; then
    python3 -m src.analysis.lopo_lr
fi
if [ "${DIAGNOSTICO}" = "1" ]; then
    python3 -m src.analysis.huang_lr
fi
tempo "diagnóstico"

# Reprodutibilidade do KAN (ver configurar_determinismo em src/models/kan_treino.py)
export KAN_THREADS="${KAN_THREADS:-4}"
export OMP_NUM_THREADS="${KAN_THREADS}" MKL_NUM_THREADS="${KAN_THREADS}" MKL_CBWR="${MKL_CBWR:-COMPATIBLE}"
# SELECAO=cv (padrão): fase 1 por validação cruzada nos 24 pacientes de treino
#   (src/models/cv_kan.py; escolhe configuração, épocas e o ajuste dos logits
#   de S e F). SELECAO=val: a fase 1 antiga, nos 4 pacientes de validação.
SELECAO="${SELECAO:-cv}"
rm -f firmware/generated_headers/kan_config.json
if [ "${SELECAO}" = "cv" ]; then
    echo "6a/7 - FASE 1: escolha do KAN por validação cruzada (5 grupos de pacientes)"
    python3 -m src.models.cv_kan
else
    echo "6a/7 - FASE 1: escolha da configuração do KAN (validação em 4 pacientes)"
    python3 -m src.models.selecao_kan
fi
tempo "fase 1 (seleção)"

echo "6b/7 - FASE 2: treino final do KAN com os 24 pacientes"
python3 scripts/wrap_train.py
tempo "fase 2 (treino final)"

echo "=================================================="
echo "6.5/7 - Treinar e Avaliar Benchmark (RF, XGBoost; CNN1D e LSTM com BENCH_DL=1)"
echo "=================================================="
python3 -m src.models.benchmark
tempo "benchmark"

echo "6.6/7 - Variação do KAN entre sementes (SEMENTES=${SEMENTES})"
python3 -m src.models.sementes_kan
tempo "sementes"

echo "7/7 - Export headers"
python3 scripts/wrap_export.py
tempo "export"

echo "Pipeline finalizado em $(( (SECONDS - INICIO_TOTAL) / 60 )) min."
echo
echo "Resultados acima referem-se a:"
descrever_experimento
