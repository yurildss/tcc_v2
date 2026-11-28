# =============================================================================
# src/analysis/plot_qrs.py — imagens da delimitação do QRS em batimentos reais
# =============================================================================
# Para cada caso (paciente, classe) sorteia alguns batimentos originais e
# desenha exatamente o que src/features/extract.py calcula:
#   - sinal (mV) em torno do batimento central
#   - linha de base e faixa do limiar (baseline ± 15% do desvio do pico)
#   - janela de busca (±150 ms) e janela do pico principal (±50 ms)
#   - pico principal, início e fim do QRS e a largura medida
#
# Casos escolhidos a partir do diagnóstico (etapa 5.5):
#   suspeitos : N do 112 (169 ms), R do 124 (56 ms), B do 104 (28 ms), L
#   referência: N do 100 e do 205, R do 118, B do 107
#
# Saída: benchmark_resultados/diag_qrs/*.png (vai para a saída do Kaggle)
# Uso  : python3 -m src.analysis.plot_qrs
# =============================================================================
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.features.extract import (FS, QRS_BUSCA_S, QRS_PICO_S,
                                  delimitar_qrs, linha_de_base,
                                  load_signal_with_structure)

BEATS_DIR = "data/processed/cut_beats"
SAIDA     = "benchmark_resultados/diag_qrs"
POR_CASO  = 6
SEED      = 0

CASOS = [
    ("112", "N", "suspeito: N medido com 169 ms"),
    ("124", "R", "suspeito: R (bloqueio) medido com 56 ms"),
    ("104", "B", "suspeito: marcapasso medido com 28 ms"),
    ("109", "L", "L do treino (72 ms)"),
    ("111", "L", "L do teste (83 ms)"),
    ("214", "L", "L do teste (83 ms)"),
    ("118", "R", "referência: R medido com 117 ms"),
    ("107", "B", "referência: marcapasso medido com 67 ms"),
    ("100", "N", "referência: N do teste"),
    ("205", "N", "referência: N mais estreito (31 ms)"),
]


def desenhar(ax, path):
    d = load_signal_with_structure(path)
    if d is None:
        ax.set_visible(False)
        return None
    sig = np.asarray(d["signal"], dtype=np.float64)
    pp, pc, pn = d["p_prev"], d["p_central"], d["p_next"]
    base = linha_de_base(sig, pp, pc, pn, FS)
    ini, fim, pk, (lo_i, incl, limiar) = delimitar_qrs(sig, base, pp, pc, pn, FS,
                                                       retornar_inclinacao=True)

    lo, hi = max(0, pc - int(0.40 * FS)), min(len(sig) - 1, pc + int(0.40 * FS))
    t = (np.arange(lo, hi + 1) - pc) / FS * 1000          # ms em relação à anotação
    ms = lambda i: (i - pc) / FS * 1000

    b = QRS_BUSCA_S * 1000
    w = QRS_PICO_S * 1000
    ax.axvspan(-b, b, color="0.93", zorder=0)                       # janela de busca
    ax.axvspan(-w, w, color="0.85", zorder=0)                       # janela do pico
    ax.axvspan(ms(ini), ms(fim), color="tab:green", alpha=0.20, zorder=1)
    ax.axhline(base, color="tab:orange", lw=1)
    ax.plot(t, sig[lo:hi + 1], color="k", lw=1, zorder=3)
    ax.axvline(ms(ini), color="tab:green", lw=1.2)
    ax.axvline(ms(fim), color="tab:green", lw=1.2)
    ax.plot(ms(pk), sig[pk], "rv", ms=6, zorder=4)
    ax.axvline(0, color="tab:blue", lw=0.8, ls=":")                 # anotação do MIT-BIH

    # inclinação |dx/dt| (eixo da direita) e o limiar usado
    ax2 = ax.twinx()
    ti = (np.arange(lo_i, lo_i + len(incl)) - pc) / FS * 1000
    ax2.plot(ti, incl, color="tab:purple", lw=0.8, alpha=0.6)
    ax2.axhline(limiar, color="tab:purple", lw=0.8, ls="--", alpha=0.8)
    ax2.set_ylim(0, max(incl.max(), limiar) * 3)                    # deixa a curva na parte de baixo
    ax2.tick_params(labelsize=6, colors="tab:purple")
    largura = (fim - ini + 1) / FS * 1000
    ax.set_title(f"{os.path.basename(path)[:-4]}\nlargura medida = {largura:.0f} ms", fontsize=8)
    ax.tick_params(labelsize=7)
    return largura


def main():
    os.makedirs(SAIDA, exist_ok=True)
    rng = np.random.default_rng(SEED)
    for rec, cls, descr in CASOS:
        arquivos = sorted(glob.glob(os.path.join(BEATS_DIR, cls, f"{cls}_beat_*_{rec}_labeled.csv")))
        if not arquivos:
            print(f"  {rec} {cls}: nenhum batimento encontrado")
            continue
        escolha = rng.choice(arquivos, size=min(POR_CASO, len(arquivos)), replace=False)
        fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharex=True)
        larguras = [desenhar(ax, p) for ax, p in zip(axes.flat, sorted(escolha))]
        for ax in axes[-1]:
            ax.set_xlabel("tempo em relação à anotação (ms)", fontsize=8)
        for ax in axes[:, 0]:
            ax.set_ylabel("mV", fontsize=8)
        fig.suptitle(
            f"Paciente {rec} — classe {cls} — {descr}\n"
            "preto: sinal | laranja: linha de base | verde: QRS medido | ▼ pico principal | pontilhado azul: anotação\n"
            "roxo (eixo direito): inclinação |dx/dt| e limiar (20% da máxima) | cinza: janelas de busca (±150 ms) e do pico (±50 ms)",
            fontsize=9)
        fig.tight_layout()
        nome = os.path.join(SAIDA, f"qrs_{rec}_{cls}.png")
        fig.savefig(nome, dpi=110)
        plt.close(fig)
        validas = [x for x in larguras if x is not None]
        print(f"  {nome}: larguras {', '.join(f'{x:.0f}' for x in validas)} ms")


if __name__ == "__main__":
    main()
