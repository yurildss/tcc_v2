# =============================================================================
# src/features/extracao.py — extração das features de um diretório de batimentos
# =============================================================================
# Saiu de src/models/pipeline_kan.py sem mudança de lógica, para que o hash do
# cache de features (src/features/cache_features.py) dependa só do código que
# GERA as features: mudar o pós-processamento (escores de Huang, scaler,
# corte) no pipeline_kan.py não invalida o cache.
# =============================================================================
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from src.features.extract import (
    extract_from_file_com_janela,
    record_from_filename,
    FS,
    IDX_V1,
)


N_PROCESSOS = os.cpu_count() or 1


def build_dataset(root_dir, fs=FS):
    """Extrai as features de todos os batimentos de root_dir/<classe>/*.csv.

    Usa todos os núcleos da CPU (ProcessPoolExecutor). A ordem é determinística
    (classes e arquivos ordenados), então o resultado é igual ao sequencial.
    """
    X, y, recs, J = [], [], [], []
    skipped = 0
    erros = []

    with ProcessPoolExecutor(max_workers=N_PROCESSOS) as pool:
        for class_name in sorted(os.listdir(root_dir)):
            class_path = os.path.join(root_dir, class_name)
            if not os.path.isdir(class_path):
                continue
            arquivos = sorted(f for f in os.listdir(class_path) if f.endswith(".csv"))
            tarefas  = [(os.path.join(class_path, f), fs) for f in arquivos]

            loaded = 0
            resultados = pool.map(extract_from_file_com_janela, tarefas, chunksize=64)
            for nome, (feat, erro, jan) in zip(arquivos, resultados):
                if feat is None:
                    skipped += 1
                    if len(erros) < 5:
                        erros.append(erro)
                    continue
                X.append(feat)
                J.append(jan)
                y.append(class_name)
                # paciente de origem; "aug" marca batimentos sintéticos
                recs.append(record_from_filename(nome) + ("_aug" if "_aug_" in nome else ""))
                loaded += 1
            print(f"  {class_name}: {loaded} amostras")

    if skipped > 0:
        print(f"  (ignorados: {skipped} arquivos)")
        for e in erros:
            print(f"    ex.: {e}")

    X = np.array(X, dtype=np.float32)
    # Uma única linha com NaN/inf contamina todos os pesos do KAN no 1º batch.
    # Só as features de V1 podem ser NaN (registro sem V1), e sempre todas juntas.
    assert np.isfinite(X[:, :IDX_V1]).all(), (
        f"{(~np.isfinite(X[:, :IDX_V1])).any(axis=1).sum()} amostras com features não finitas em {root_dir}"
    )
    sem_v1 = ~np.isfinite(X[:, IDX_V1:])
    assert (sem_v1.all(axis=1) == sem_v1.any(axis=1)).all(), "features de V1 parcialmente NaN"
    return X, np.array(y), np.array(recs), np.array(J, dtype=np.float32)
