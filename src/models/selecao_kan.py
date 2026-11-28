# =============================================================================
# src/models/selecao_kan.py — FASE 1: escolha da configuração do KAN
# =============================================================================
# Treina cada configuração candidata nos 20 pacientes de treino e mede o
# macro-F1 AAMI nos 4 pacientes de validação (201, 220, 223, 106), que ficam
# fora do treino. A melhor configuração e a melhor época são salvas em
# firmware/generated_headers/kan_config.json e usadas na FASE 2
# (train_custom.py), que retreina com os 24 pacientes.
#
# O conjunto de teste NÃO é usado aqui.
# =============================================================================
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.models.kan_config import CONFIG_PADRAO, salvar_config
from src.models.kan_treino import treinar_kan

SPLIT_DIR   = "data/processed/split"
SAIDA       = "benchmark_resultados"
EPOCAS_SEL  = int(os.environ.get("SELECAO_EPOCAS", 40))   # a validação estabiliza por volta da época 20

CANDIDATAS = [
    {"nome": "base"},
    {"nome": "menor (16-8)",          "hidden": [16, 8]},
    {"nome": "grid 3",                "grid": 3},
    {"nome": "regularização forte",   "lambda_l1": 1e-3, "lambda_l2": 1e-3},
    {"nome": "sem termo de entropia", "lambda_ent": 0.0},
    {"nome": "sem pesos de FN",       "pesos_fn": False},
]


def carregar(nome):
    X = torch.tensor(np.load(os.path.join(SPLIT_DIR, f"X_{nome}.npy")), dtype=torch.float32)
    y = torch.tensor(np.load(os.path.join(SPLIT_DIR, f"y_{nome}.npy")), dtype=torch.long)
    return X, y


def main():
    torch.set_num_threads(os.cpu_count() or 1)
    os.makedirs(SAIDA, exist_ok=True)
    class_names = list(joblib.load("firmware/generated_headers/encoder.pkl").classes_)
    X_tr, y_tr   = carregar("train_sel")
    X_val, y_val = carregar("val_sel")
    print(f"Fase 1 — treino: {tuple(X_tr.shape)} (20 pacientes) | validação: {tuple(X_val.shape)}"
          f" (4 pacientes) | {len(CANDIDATAS)} configurações x {EPOCAS_SEL} épocas")

    linhas, curvas = [], {}
    for i, extra in enumerate(CANDIDATAS, 1):
        cfg = {**CONFIG_PADRAO, **extra}
        print(f"\n[{i}/{len(CANDIDATAS)}] {cfg['nome']}: hidden={cfg['hidden']} grid={cfg['grid']} "
              f"L1={cfg['lambda_l1']} L2={cfg['lambda_l2']} ent={cfg['lambda_ent']} pesos_fn={cfg['pesos_fn']}")
        r = treinar_kan(X_tr, y_tr, cfg, class_names, EPOCAS_SEL, X_val, y_val, prefixo="   ")
        h = r["history"]
        k = r["best_epoch"] - 1
        linhas.append({"config": cfg["nome"], "melhor_epoca": r["best_epoch"],
                       "macro_f1_aami_val": r["best_f1"], "se_S_val": h["val_se_S"][k],
                       "se_V_val": h["val_se_V"][k], "acc_val": 100 * h["val_acc"][k],
                       "acc_treino": 100 * h["train_acc"][k], "cfg": cfg})
        curvas[cfg["nome"]] = h["val_f1_aami"]

    tab = pd.DataFrame(linhas).sort_values("macro_f1_aami_val", ascending=False)
    print("\n" + "=" * 86)
    print("FASE 1 — CONFIGURAÇÕES NOS PACIENTES DE VALIDAÇÃO (teste não usado)")
    print("=" * 86)
    print(f"{'Configuração':<24}{'época':>7}{'F1-AAMI':>10}{'Se S':>8}{'Se V':>8}{'Acc val':>9}{'Acc treino':>12}")
    for _, l in tab.iterrows():
        print(f"{l['config']:<24}{l['melhor_epoca']:>7}{l['macro_f1_aami_val']:>9.1f}%{l['se_S_val']:>7.1f}%"
              f"{l['se_V_val']:>7.1f}%{l['acc_val']:>8.1f}%{l['acc_treino']:>11.1f}%")
    tab.drop(columns="cfg").round(2).to_csv(os.path.join(SAIDA, "selecao_kan.csv"), index=False)

    escolhida = dict(tab.iloc[0]["cfg"])
    escolhida["epocas"] = int(tab.iloc[0]["melhor_epoca"])
    escolhida["macro_f1_aami_val"] = round(float(tab.iloc[0]["macro_f1_aami_val"]), 2)
    salvar_config(escolhida)
    print(f"\nEscolhida: '{escolhida['nome']}' com {escolhida['epocas']} épocas "
          f"(macro-F1 AAMI na validação = {escolhida['macro_f1_aami_val']:.1f}%)")
    print("Salva em firmware/generated_headers/kan_config.json — a fase 2 retreina com os 24 pacientes.")

    plt.figure(figsize=(10, 5))
    for nome, c in curvas.items():
        plt.plot(range(1, len(c) + 1), c, label=nome)
    plt.xlabel("época"); plt.ylabel("macro-F1 AAMI na validação (%)")
    plt.title("Fase 1 — escolha da configuração (pacientes de validação)")
    plt.grid(alpha=0.3); plt.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(SAIDA, "selecao_kan.png"), dpi=120)


if __name__ == "__main__":
    main()
