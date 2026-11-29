# =============================================================================
# src/analysis/plot_v1.py — como é o QRS em V1 nos pacientes de L e R?
# =============================================================================
# Pergunta: o 118 (quase todo o R do treino) tem o padrão de bloqueio de ramo
# direito em V1 (rSR', R' terminal positivo)? No diag_v1 ele deu área
# terminal negativa e QRS 75% negativo, ao contrário do 207 (R do treino).
# Isso é morfologia do paciente ou erro de medição (delimitação/polaridade)?
#
# Três saídas, em benchmark_resultados/diag_v1/:
#   1) v1_modelos_R.png e v1_modelos_L.png — batimento MEDIANO de cada
#      paciente em MLII e V1, alinhado na anotação (até 300 batimentos)
#   2) v1_<pac>_<classe>.png — 4 batimentos individuais, MLII em cima e V1
#      embaixo, com o QRS medido em cada derivação e a janela terminal
#   3) tabela no log: amplitudes em V1, ordem das ondas e correlação do
#      batimento mediano com o de referência do TREINO (207), direto e
#      invertido (se o invertido correlaciona melhor, suspeita de polaridade)
#
# Só usa os batimentos cortados (data/processed/cut_beats) e o
# record_stats.json: pode rodar logo depois do prepare.
# Uso: python3 -m src.analysis.plot_v1
# =============================================================================
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.features.extract import (FS, V1_SUSTENT_S, V1_TERMINAL_S,
                                  delimitar_qrs, linha_de_base,
                                  load_signal_with_structure)

BEATS_DIR = "data/processed/cut_beats"
STATS     = "data/processed/record_stats.json"
SAIDA     = "benchmark_resultados/diag_v1"
SEED      = 0
N_MODELO  = 300                       # batimentos por batimento mediano
JANELA    = (-0.20, 0.30)             # s em relação à anotação
QRS_JAN   = (-0.10, 0.12)             # s, onde medir amplitudes do QRS (antes da T)

# (paciente, classe, papel). A referência de forma é do TREINO (207).
GRUPOS = {
    "R": [("118", "R", "treino"), ("207", "R", "treino (ref.)"), ("212", "R", "teste"),
          ("231", "R", "teste"), ("232", "R", "teste"), ("212", "N", "teste N"),
          ("231", "N", "teste N")],
    "L": [("109", "L", "treino"), ("207", "L", "treino (ref.)"), ("111", "L", "teste"),
          ("214", "L", "teste"), ("101", "N", "treino N"), ("106", "N", "val N")],
}
INDIVIDUAIS = [("118", "R"), ("207", "R"), ("212", "R"), ("231", "R"),
               ("109", "L"), ("207", "L"), ("111", "L")]


def arquivos(rec, cls):
    return sorted(glob.glob(os.path.join(BEATS_DIR, cls, f"{cls}_beat_*_{rec}_labeled.csv")))


def janela_alinhada(sig, base, pc):
    """Trecho [JANELA] em torno da anotação, sem a linha de base (NaN fora)."""
    a, b = int(JANELA[0] * FS), int(JANELA[1] * FS)
    out = np.full(b - a + 1, np.nan)
    ini, fim = max(0, pc + a), min(len(sig) - 1, pc + b)
    out[ini - (pc + a):fim - (pc + a) + 1] = sig[ini:fim + 1] - base
    return out


def modelo(rec, cls, rng):
    """Batimento mediano em MLII e V1 (mV, sem linha de base)."""
    arqs = arquivos(rec, cls)
    if not arqs:
        return None
    if len(arqs) > N_MODELO:
        arqs = list(rng.choice(arqs, N_MODELO, replace=False))
    m0, m1 = [], []
    for p in arqs:
        d = load_signal_with_structure(p)
        if d is None or d.get("v1") is None:
            continue
        pp, pc, pn = d["p_prev"], d["p_central"], d["p_next"]
        s0 = np.asarray(d["signal"], dtype=np.float64)
        s1 = np.asarray(d["v1"], dtype=np.float64)
        m0.append(janela_alinhada(s0, linha_de_base(s0, pp, pc, pn, FS), pc))
        m1.append(janela_alinhada(s1, linha_de_base(s1, pp, pc, pn, FS), pc))
    if not m1:
        return None
    return np.nanmedian(m0, axis=0), np.nanmedian(m1, axis=0), len(m1)


def medidas(v1_modelo):
    """Amplitudes e ordem das ondas no QRS do batimento mediano de V1."""
    t = np.arange(len(v1_modelo)) / FS + JANELA[0]
    sel = (t >= QRS_JAN[0]) & (t <= QRS_JAN[1])
    q, tq = v1_modelo[sel], t[sel]
    i_max, i_min = int(np.nanargmax(q)), int(np.nanargmin(q))
    return {
        "R_mV": float(q[i_max]), "t_R": float(tq[i_max]) * 1000,
        "S_mV": float(q[i_min]), "t_S": float(tq[i_min]) * 1000,
        "ordem": "R depois de S" if tq[i_max] > tq[i_min] else "S depois de R",
    }


def corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 10 else float("nan")


def figura_modelos(nome, grupo, modelos):
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    t = (np.arange(int(JANELA[1] * FS) - int(JANELA[0] * FS) + 1) + int(JANELA[0] * FS)) / FS * 1000
    for (rec, cls, papel), m in zip(grupo, modelos):
        if m is None:
            continue
        estilo = dict(ls="--", lw=1.2) if cls == "N" else dict(ls="-", lw=1.8)
        rot = f"{rec} {cls} ({papel}, n={m[2]})"
        ax0.plot(t, m[0], label=rot, **estilo)
        ax1.plot(t, m[1], label=rot, **estilo)
    for ax, der in ((ax0, "MLII"), (ax1, "V1")):
        ax.axhline(0, color="0.6", lw=0.8)
        ax.axvline(0, color="0.6", lw=0.8, ls=":")
        ax.set_ylabel(f"{der} (mV, sem linha de base)", fontsize=9)
        ax.tick_params(labelsize=8)
    ax1.set_xlabel("tempo em relação à anotação (ms)", fontsize=9)
    ax0.legend(fontsize=7, ncol=2)
    fig.suptitle(f"Batimento mediano por paciente — classe {nome} — MLII (em cima) e V1 (embaixo)\n"
                 "contínuo: bloqueio de ramo | tracejado: N", fontsize=10)
    fig.tight_layout()
    caminho = os.path.join(SAIDA, f"v1_modelos_{nome}.png")
    fig.savefig(caminho, dpi=110)
    plt.close(fig)
    return caminho


def desenhar(ax, sig, pp, pc, pn, sustent, terminal, cor):
    base = linha_de_base(sig, pp, pc, pn, FS)
    ini, fim, pk = delimitar_qrs(sig, base, pp, pc, pn, FS, sustent_s=sustent)
    lo, hi = max(0, pc + int(JANELA[0] * FS)), min(len(sig) - 1, pc + int(JANELA[1] * FS))
    t = (np.arange(lo, hi + 1) - pc) / FS * 1000
    ms = lambda i: (i - pc) / FS * 1000
    ax.axvspan(ms(ini), ms(fim), color=cor, alpha=0.18)
    if terminal:
        t0 = max(ini, fim - int(V1_TERMINAL_S * FS) + 1)
        ax.axvspan(ms(t0), ms(fim), color="tab:red", alpha=0.15)
    ax.axhline(base, color="tab:orange", lw=0.8)
    ax.plot(t, sig[lo:hi + 1], color="k", lw=1)
    ax.plot(ms(pk), sig[pk], "rv", ms=5)
    ax.axvline(0, color="tab:blue", lw=0.7, ls=":")
    ax.tick_params(labelsize=7)
    return (fim - ini + 1) / FS * 1000


def figura_individual(rec, cls, rng):
    arqs = arquivos(rec, cls)
    if not arqs:
        return None
    escolha = sorted(rng.choice(arqs, min(4, len(arqs)), replace=False))
    fig, axes = plt.subplots(2, len(escolha), figsize=(3.4 * len(escolha), 6), sharex=True, squeeze=False)
    for j, p in enumerate(escolha):
        d = load_signal_with_structure(p)
        if d is None or d.get("v1") is None:
            axes[0, j].set_visible(False); axes[1, j].set_visible(False)
            continue
        pp, pc, pn = d["p_prev"], d["p_central"], d["p_next"]
        s0 = np.asarray(d["signal"], dtype=np.float64)
        s1 = np.asarray(d["v1"], dtype=np.float64)
        w0 = desenhar(axes[0, j], s0, pp, pc, pn, 0.008, False, "tab:green")
        w1 = desenhar(axes[1, j], s1, pp, pc, pn, V1_SUSTENT_S, True, "tab:purple")
        axes[0, j].set_title(f"{os.path.basename(p)[:-4]}\nMLII: {w0:.0f} ms", fontsize=8)
        axes[1, j].set_title(f"V1: {w1:.0f} ms", fontsize=8)
        axes[1, j].set_xlabel("ms em relação à anotação", fontsize=8)
    axes[0, 0].set_ylabel("MLII (mV)", fontsize=8)
    axes[1, 0].set_ylabel("V1 (mV)", fontsize=8)
    fig.suptitle(f"Paciente {rec} — classe {cls} — QRS medido (verde: MLII, roxo: V1) | "
                 "vermelho: últimos 40 ms do QRS em V1 (área terminal) | ▼ pico usado", fontsize=9)
    fig.tight_layout()
    caminho = os.path.join(SAIDA, f"v1_{rec}_{cls}.png")
    fig.savefig(caminho, dpi=110)
    plt.close(fig)
    return caminho


def main():
    os.makedirs(SAIDA, exist_ok=True)
    rng = np.random.default_rng(SEED)
    stats = json.load(open(STATS)) if os.path.exists(STATS) else {}

    print("=" * 96)
    print("V1 — BATIMENTO MEDIANO POR PACIENTE (QRS entre -100 e +120 ms da anotação)")
    print("corr ref = correlação do V1 mediano com o do 207 do treino (mesma classe);")
    print("se 'invertido' for bem maior que 'direto', suspeita de polaridade trocada")
    print("=" * 96)
    print(f"{'pac':<5}{'cl':<3}{'papel':<15}{'n':>5}{'amp_ref_1':>10}{'R mV':>7}{'t R':>6}"
          f"{'S mV':>7}{'t S':>6}  {'ordem':<14}{'corr ref':>9}{'invertido':>10}")
    for nome, grupo in GRUPOS.items():
        modelos = [modelo(rec, cls, rng) for rec, cls, _ in grupo]
        ref = next((m for (rec, cls, _), m in zip(grupo, modelos)
                    if rec == "207" and m is not None), None)
        for (rec, cls, papel), m in zip(grupo, modelos):
            if m is None:
                print(f"{rec:<5}{cls:<3}{papel:<15}  sem batimentos com V1")
                continue
            md = medidas(m[1])
            c = corr(m[1], ref[1]) if ref is not None else float("nan")
            ci = corr(-m[1], ref[1]) if ref is not None else float("nan")
            a1 = stats.get(rec, {}).get("amp_ref_1", float("nan"))
            print(f"{rec:<5}{cls:<3}{papel:<15}{m[2]:>5}{a1:>10.2f}{md['R_mV']:>7.2f}{md['t_R']:>6.0f}"
                  f"{md['S_mV']:>7.2f}{md['t_S']:>6.0f}  {md['ordem']:<14}{c:>9.2f}{ci:>10.2f}")
        print(f"  figura: {figura_modelos(nome, grupo, modelos)}")
        print()

    for rec, cls in INDIVIDUAIS:
        caminho = figura_individual(rec, cls, rng)
        print(f"  figura: {caminho}" if caminho else f"  {rec} {cls}: nenhum batimento")


if __name__ == "__main__":
    main()
