# =============================================================================
# src/models/professor.py — XGBoost como professor do KAN (destilação)
# =============================================================================
# Na destilação o KAN aprende com os rótulos e também com as probabilidades de
# um professor: o XGBoost do benchmark (mesmos hiperparâmetros, mesmas
# features). O KAN continua sendo o único modelo exportado; o professor só
# existe no treino.
#
# Sem vazamento: a probabilidade que o professor dá a uma linha de treino vem
# de um XGBoost que NÃO viu o paciente dessa linha (nem os batimentos
# sintéticos dele). Os grupos são os 5 da validação cruzada e dos escores de
# Huang (src/features/huang.grupos_de_pacientes).
#   - fase 2 e sementes: para cada grupo j, XGBoost treinado nos outros 4 e
#     aplicado ao grupo j (5 ajustes).
#   - validação cruzada, grupo de fora k: o mesmo, só com os 4 grupos que
#     ficam no treino (para cada j != k, XGBoost treinado nos 3 restantes): o
#     grupo k não entra em nenhuma probabilidade usada para treinar o KAN que
#     vai avaliá-lo (5 x 4 = 20 ajustes).
# O teste nunca é usado. As probabilidades ficam em PROFESSOR_NPZ para a fase 2
# e as sementes não refazerem os ajustes.
# =============================================================================
import os
import time

import numpy as np

SPLIT_DIR     = os.environ.get("SPLIT_DIR", "data/processed/split")
PROFESSOR_NPZ = os.path.join(SPLIT_DIR, "professor_xgb.npz")
PARAMS_XGB    = dict(n_estimators=100, max_depth=5, tree_method="hist")   # = benchmark.py
P_MIN         = 1e-4      # piso das probabilidades (a destilação usa log)
N_GRUPOS      = 5         # = cv_kan.N_GRUPOS = pipeline_kan.N_GRUPOS_HUANG


def _ajustar_prever(X_tr, y_tr, X_ap, n_classes):
    """XGBoost nas linhas de treino; probabilidades das n_classes nas linhas a
    prever. Classes que faltam no treino (ex.: B e f quando os dois grupos com
    marcapasso saem) ficam com probabilidade 0 antes do piso."""
    from xgboost import XGBClassifier
    presentes = np.unique(y_tr)
    mapa = {c: i for i, c in enumerate(presentes)}
    m = XGBClassifier(**PARAMS_XGB, device="cpu", n_jobs=os.cpu_count())
    m.fit(X_tr, np.array([mapa[c] for c in y_tr]))
    P = np.zeros((len(X_ap), n_classes), dtype=np.float32)
    P[:, presentes] = m.predict_proba(X_ap)
    P = np.maximum(P, P_MIN)
    return P / P.sum(1, keepdims=True)


def fora_da_amostra(X, y, g, grupos, n_classes):
    """Probabilidades de cada linha dos grupos dados, por um XGBoost treinado
    nos OUTROS grupos da lista. Linhas fora da lista ficam NaN."""
    P = np.full((len(X), n_classes), np.nan, dtype=np.float32)
    for j in grupos:
        tr = np.isin(g, [k for k in grupos if k != j])
        ap = g == j
        P[ap] = _ajustar_prever(X[tr], y[tr], X[ap], n_classes)
    return P


def calcular(X, y, g, n_grupos, n_classes, com_cv=True):
    """Devolve {"fase2": P, "cv": [P_k para k = 0..n_grupos-1]} e grava em
    PROFESSOR_NPZ. com_cv=False pula os 20 ajustes da validação cruzada."""
    t0 = time.time()
    todos = list(range(n_grupos))
    res = {"fase2": fora_da_amostra(X, y, g, todos, n_classes)}
    if com_cv:
        res["cv"] = [fora_da_amostra(X, y, g, [j for j in todos if j != k], n_classes) for k in todos]
    np.savez_compressed(PROFESSOR_NPZ, fase2=res["fase2"],
                        **({"cv": np.stack(res["cv"])} if com_cv else {}))
    n_aj = n_grupos * (1 + (n_grupos - 1 if com_cv else 0))
    print(f"Professor (XGBoost, {PARAMS_XGB}): {n_aj} ajustes fora da amostra por grupo de pacientes "
          f"em {(time.time() - t0) / 60:.1f} min -> {PROFESSOR_NPZ}", flush=True)
    return res


def probs_fase2(X, y, y_nomes, r, n_grupos, n_classes):
    """Probabilidades do professor para o treino final (fase 2 e sementes):
    lidas de PROFESSOR_NPZ (gravado na fase 1) ou calculadas aqui.
    y: rótulos codificados; y_nomes: os mesmos em texto (para os grupos)."""
    if os.path.exists(PROFESSOR_NPZ):
        P = np.load(PROFESSOR_NPZ)["fase2"]
        if len(P) == len(X):
            print(f"Professor: probabilidades lidas de {PROFESSOR_NPZ}")
            return P
    from src.features.huang import grupos_de_pacientes
    _, g, _, _, _ = grupos_de_pacientes(np.asarray(y_nomes), r, n_grupos)
    return calcular(X, y, g, n_grupos, n_classes, com_cv=False)["fase2"]
