# =============================================================================
# src/models/train_custom.py — FASE 2: treino final do KAN
# =============================================================================
# Retreina do zero a configuração escolhida na fase 1 (selecao_kan.py) com os
# 24 pacientes de treino (os 20 de treino + os 4 de validação), pelo número
# de épocas escolhido na fase 1. Nada é escolhido aqui: os 4 pacientes de
# validação voltam só como dados de treino. O teste não é usado.
#
# Saída: firmware/generated_headers/kan_best_state.pt (lido pelo benchmark e
# pela exportação para o ESP32).
# =============================================================================
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.models.kan_config import CONFIG_PATH, carregar_config
from src.models.kan_treino import configurar_determinismo, treinar_kan

SPLIT_DIR  = "data/processed/split"
STATE_PATH = "firmware/generated_headers/kan_best_state.pt"


def main():
    configurar_determinismo()
    class_names = list(joblib.load("firmware/generated_headers/encoder.pkl").classes_)
    X = torch.tensor(np.load(os.path.join(SPLIT_DIR, "X_train.npy")), dtype=torch.float32)
    y = torch.tensor(np.load(os.path.join(SPLIT_DIR, "y_train.npy")), dtype=torch.long)
    pacientes = sorted({str(r).split("_")[0] for r in np.load(os.path.join(SPLIT_DIR, "r_train.npy"))})

    cfg = carregar_config()
    origem = "fase 1" if os.path.exists(CONFIG_PATH) else "padrão (fase 1 não rodou)"
    print(f"Fase 2 — configuração '{cfg['nome']}' ({origem}): hidden={cfg['hidden']} grid={cfg['grid']} "
          f"| {cfg['epocas']} épocas")
    print(f"Treino final: {tuple(X.shape)} | {len(pacientes)} pacientes: {pacientes}")

    r = treinar_kan(X, y, cfg, class_names, cfg["epocas"], prefixo="   ")
    os.makedirs(os.path.dirname(STATE_PATH), exist_ok=True)
    torch.save(r["model"].state_dict(), STATE_PATH)
    print(f"Modelo final salvo em {STATE_PATH}")

    h = r["history"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(h["epoch"], h["train_loss"]); axes[0].set_title("Loss de treino (24 pacientes)")
    axes[1].plot(h["epoch"], np.array(h["train_acc"]) * 100); axes[1].set_title("Acurácia de treino (%)")
    for ax in axes:
        ax.set_xlabel("época"); ax.grid(alpha=0.3)
    fig.suptitle(f"Fase 2 — treino final do KAN ('{cfg['nome']}', {cfg['epocas']} épocas)")
    plt.tight_layout()
    plt.savefig("firmware/generated_headers/treino_customizado.png", dpi=120)
    print("Gráfico salvo em firmware/generated_headers/treino_customizado.png")


if __name__ == "__main__":
    main()
