# =============================================================================
# src/models/sementes_kan.py — variação do KAN entre sementes
# =============================================================================
# Quanto do resultado do KAN é o método e quanto é sorte? A fase 2 é refeita
# com SEMENTES diferentes (mesma configuração, mesmas épocas, mesmos dados) e
# cada modelo é avaliado no teste. A semente muda a inicialização do pykan e a
# ordem dos lotes. Nada é escolhido aqui: o modelo principal (exportado para o
# ESP32) continua sendo o da semente 0, que é o kan_best_state.pt da fase 2 e
# só é lido, não retreinado.
#
# Uso (run_pipeline.sh, depois do benchmark):  SEMENTES="0 1 2 3 4"
# Saída: tabela por semente + média e desvio padrão, e
#        benchmark_resultados/sementes_kan.csv
#
# O XGBoost não entra: sem subamostragem, ele dá o mesmo modelo com qualquer
# semente. O "KAN F-aj" (logit de F + b da fase 1) entra só como registro.
# =============================================================================
import os
import time

import joblib
import numpy as np
import pandas as pd
import torch

from src.analysis.aami import avaliar_aami
from src.models.kan_config import build_kan, carregar_config
from src.models.kan_treino import configurar_determinismo, treinar_kan

SPLIT_DIR  = "data/processed/split"
STATE_PATH = "firmware/generated_headers/kan_best_state.pt"
SAIDA_CSV  = "benchmark_resultados/sementes_kan.csv"


def metricas(nomes, y_test, logits, r_test):
    pred = nomes[logits.argmax(1)]
    res = avaliar_aami(nomes[y_test], pred, r_test)["sem_marcapasso"]
    c = res["classes"]
    acertos = {k: float(np.mean(pred[nomes[y_test] == k] == k)) * 100 for k in ("L", "R")}
    return {"acc": res["acc"], "macro_f1": res["macro_f1"],
            "Se_S": c["S"]["Se"], "+P_S": c["S"]["+P"], "Se_V": c["V"]["Se"], "+P_V": c["V"]["+P"],
            "Se_F": c["F"]["Se"], "+P_F": c["F"]["+P"],
            "falsos_F": int(res["cm"][:, 3].sum() - res["cm"][3, 3]),
            "Se_L": acertos["L"], "Se_R": acertos["R"]}


def main():
    sementes = [int(s) for s in os.environ.get("SEMENTES", "0").split()]
    if sementes == [0]:
        print("SEMENTES=0: só o modelo principal (nada a fazer aqui).")
        return
    configurar_determinismo()
    nomes = np.array(joblib.load("firmware/generated_headers/encoder.pkl").classes_).astype(str)
    X = torch.tensor(np.load(os.path.join(SPLIT_DIR, "X_train.npy")), dtype=torch.float32)
    y = torch.tensor(np.load(os.path.join(SPLIT_DIR, "y_train.npy")), dtype=torch.long)
    X_test = torch.tensor(np.load(os.path.join(SPLIT_DIR, "X_test.npy")), dtype=torch.float32)
    y_test = np.load(os.path.join(SPLIT_DIR, "y_test.npy"))
    r_test = np.load(os.path.join(SPLIT_DIR, "r_test.npy"))
    cfg = carregar_config()
    b_F = float(cfg.get("ajuste_logit_F", 0.0))
    iF = int(np.where(nomes == "F")[0][0])
    print(f"Sementes {sementes} | configuração '{cfg['nome']}' | {cfg['epocas']} épocas | "
          f"ajuste do logit de F (registro): {b_F:+.1f}")

    linhas = []
    for s in sementes:
        t0 = time.time()
        if s == 0:
            model = build_kan(X.shape[1], len(nomes), cfg)
            model.load_state_dict(torch.load(STATE_PATH, map_location="cpu"))
            origem = "kan_best_state.pt"
        else:
            print(f"\n[semente {s}] treino da fase 2")
            model = treinar_kan(X, y, cfg, list(nomes), cfg["epocas"], seed=s,
                                imprimir_cada=cfg["epocas"], prefixo="   ")["model"]
            origem = "retreinado"
        model.eval()
        with torch.no_grad():
            logits = model(X_test).numpy()
        m = metricas(nomes, y_test, logits, r_test)
        lg = logits.copy()
        lg[:, iF] += b_F
        m_aj = metricas(nomes, y_test, lg, r_test)
        linhas.append({"semente": s, "origem": origem, **m,
                       "macro_f1_Faj": m_aj["macro_f1"], "+P_F_Faj": m_aj["+P_F"],
                       "falsos_F_Faj": m_aj["falsos_F"], "min": (time.time() - t0) / 60})
        print(f"[semente {s}] AAMI {m['acc']:.1f}% / {m['macro_f1']:.1f}% | F-aj {m_aj['macro_f1']:.1f}% "
              f"| {(time.time() - t0) / 60:.1f} min")

    tab = pd.DataFrame(linhas)
    os.makedirs(os.path.dirname(SAIDA_CSV), exist_ok=True)
    tab.to_csv(SAIDA_CSV, index=False)

    col = [("acc", "Acc"), ("macro_f1", "F1-mac"), ("Se_S", "Se S"), ("+P_S", "+P S"),
           ("Se_V", "Se V"), ("+P_V", "+P V"), ("Se_F", "Se F"), ("+P_F", "+P F"),
           ("falsos_F", "falsos F"), ("Se_L", "Se L"), ("Se_R", "Se R"), ("macro_f1_Faj", "F1 F-aj")]
    print("\n" + "=" * 118)
    print(f"KAN — VARIAÇÃO ENTRE SEMENTES ({len(sementes)} sementes) — teste, AAMI sem marcapasso "
          "(Se L e Se R: 8 classes)")
    print("=" * 118)
    print(f"{'semente':<10}" + "".join(f"{t:>9}" for _, t in col))
    for _, l in tab.iterrows():
        print(f"{int(l['semente']):<10}" + "".join(
            f"{l[c]:>9d}" if c == "falsos_F" else f"{l[c]:>9.1f}" for c, _ in col))
    print("-" * 118)
    print(f"{'média':<10}" + "".join(f"{tab[c].mean():>9.1f}" for c, _ in col))
    print(f"{'desvio':<10}" + "".join(f"{tab[c].std(ddof=1):>9.1f}" for c, _ in col))
    print(f"{'mín-máx':<10}" + "".join(f"{tab[c].min():>4.0f}-{tab[c].max():<4.0f}" for c, _ in col))
    print(f"\nA semente 0 é o modelo principal (exportado). Tabela salva em {SAIDA_CSV}")


if __name__ == "__main__":
    main()
