#!/usr/bin/env bash
set -euo pipefail

# Mostra quanto tempo cada etapa levou (para achar gargalos)
INICIO_TOTAL=$SECONDS
etapa_ini=$SECONDS
tempo() { echo "   ⏱  $1: $(( (SECONDS - etapa_ini) / 60 )) min $(( (SECONDS - etapa_ini) % 60 )) s"; etapa_ini=$SECONDS; }


echo "1/7 - Ingest raw data"
python3 scripts/wrap_ingest.py
tempo "ingest"

echo "2/7 - Prepare: cortar batimentos"
python3 scripts/wrap_prepare.py
tempo "prepare"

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

echo "5/7 - Extract + build pipeline"
python3 scripts/wrap_pipeline_kan.py
tempo "extração de features"

echo "5.5/7 - Diagnóstico das features de QRS e RR"
python3 -m src.analysis.diag_qrs
python3 -m src.analysis.plot_qrs
tempo "diagnóstico"

echo "6a/7 - FASE 1: escolha da configuração do KAN (validação em 4 pacientes)"
rm -f firmware/generated_headers/kan_config.json
python3 -m src.models.selecao_kan
tempo "fase 1 (seleção)"

echo "6b/7 - FASE 2: treino final do KAN com os 24 pacientes"
python3 scripts/wrap_train.py
tempo "fase 2 (treino final)"

echo "=================================================="
echo "6.5/7 - Treinar e Avaliar Benchmark (CNN1D, LSTM, RF, XGBoost)"
echo "=================================================="
python3 -m src.models.benchmark
tempo "benchmark"

echo "7/7 - Export headers"
python3 scripts/wrap_export.py
tempo "export"

echo "Pipeline finalizado em $(( (SECONDS - INICIO_TOTAL) / 60 )) min."
