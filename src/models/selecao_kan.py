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
from src.models.kan_config import build_kan
from src.models.kan_treino import configurar_determinismo, treinar_kan, n_parametros

SPLIT_DIR   = "data/processed/split"
SAIDA       = "benchmark_resultados"
EPOCAS_SEL  = int(os.environ.get("SELECAO_EPOCAS", 40))   # a validação estabiliza por volta da época 20
# Com 4 pacientes de validação, diferenças de ~2 pontos são ruído. Entre as
# configurações a até TOLERANCIA pontos da melhor, fica a de menos parâmetros
# (mais simples e menor no ESP32).
TOLERANCIA  = 2.0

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
    configurar_determinismo()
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
        linhas.append({"config": cfg["nome"], "parametros": n_parametros(build_kan(X_tr.shape[1], len(class_names), cfg)),
                       "melhor_epoca": r["best_epoch"],
                       "macro_f1_aami_val": r["best_f1"], "se_S_val": h["val_se_S"][k],
                       "se_V_val": h["val_se_V"][k], "acc_val": 100 * h["val_acc"][k],
                       "acc_treino": 100 * h["train_acc"][k], "falsos_F_val": h["val_falsos_F"][k],
                       "cfg": cfg})
        curvas[cfg["nome"]] = (h["val_f1_aami"], h["val_f1_suave"])

    tab = pd.DataFrame(linhas).sort_values("macro_f1_aami_val", ascending=False)
    print("\n" + "=" * 86)
    print("FASE 1 — CONFIGURAÇÕES NOS PACIENTES DE VALIDAÇÃO (teste não usado)")
    print("=" * 86)
    print("macro-F1 AAMI (N, S, V) suavizado em 5 épocas; época mínima 10")
    print(f"{'Configuração':<24}{'parâm.':>8}{'época':>7}{'F1-AAMI':>10}{'Se S':>8}{'Se V':>8}{'Acc val':>9}"
          f"{'Acc treino':>12}{'falsos F':>10}")
    for _, l in tab.iterrows():
        print(f"{l['config']:<24}{l['parametros']:>8}{l['melhor_epoca']:>7}{l['macro_f1_aami_val']:>9.1f}%"
              f"{l['se_S_val']:>7.1f}%{l['se_V_val']:>7.1f}%{l['acc_val']:>8.1f}%{l['acc_treino']:>11.1f}%"
              f"{l['falsos_F_val']:>10d}")
    print("falsos F = batimentos N, S ou V da validação previstos como F (só registro; não entra na escolha)")
    tab.drop(columns="cfg").round(2).to_csv(os.path.join(SAIDA, "selecao_kan.csv"), index=False)

    # Regra de desempate: dentro da tolerância, a menor configuração
    melhor_f1 = tab["macro_f1_aami_val"].max()
    empatadas = tab[tab["macro_f1_aami_val"] >= melhor_f1 - TOLERANCIA]
    vencedora = empatadas.sort_values(["parametros", "macro_f1_aami_val"], ascending=[True, False]).iloc[0]
    print(f"\nDentro de {TOLERANCIA:.0f} pontos da melhor ({melhor_f1:.1f}%): "
          + ", ".join(f"{c} ({p} parâm.)" for c, p in zip(empatadas["config"], empatadas["parametros"])))

    escolhida = dict(vencedora["cfg"])
    escolhida["epocas"] = int(vencedora["melhor_epoca"])
    escolhida["macro_f1_aami_val"] = round(float(vencedora["macro_f1_aami_val"]), 2)
    salvar_config(escolhida)
    print(f"Escolhida (a menor entre as empatadas): '{escolhida['nome']}' com {escolhida['epocas']} épocas "
          f"(macro-F1 AAMI na validação = {escolhida['macro_f1_aami_val']:.1f}%)")
    print("Salva em firmware/generated_headers/kan_config.json — a fase 2 retreina com os 24 pacientes.")

    plt.figure(figsize=(10, 5))
    for nome, (bruta, suave) in curvas.items():
        linha, = plt.plot(range(1, len(suave) + 1), suave, label=nome)
        plt.plot(range(1, len(bruta) + 1), bruta, color=linha.get_color(), alpha=0.25, lw=0.8)
    plt.xlabel("época"); plt.ylabel("macro-F1 AAMI (N, S, V) na validação (%)")
    plt.title("Fase 1 — escolha da configuração (pacientes de validação)")
    plt.grid(alpha=0.3); plt.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(SAIDA, "selecao_kan.png"), dpi=120)


if __name__ == "__main__":
    main()
