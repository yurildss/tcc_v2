# =============================================================================
# src/analysis/diag_qrs.py — diagnóstico das features de QRS e RR
# =============================================================================
# Pergunta: a largura do QRS (e o RR) separam as classes nos dados REAIS,
# e essa separação vale tanto nos pacientes do treino quanto nos do teste?
#
#   - Se L/R têm QRS bem mais largo que N e mesmo assim o modelo erra,
#     o problema é de treino/generalização (poucos pacientes por classe).
#   - Se a largura não separa, a medição ainda falha nos sinais reais.
#
# Usa os arrays salvos pela etapa 5 (X_*.npy escalonados, y_*.npy, r_*.npy)
# e desfaz o StandardScaler para trabalhar em unidades reais (ms, s).
# Só o treino ORIGINAL é usado (batimentos aumentados ficam de fora).
#
# Uso: python3 -m src.analysis.diag_qrs
# =============================================================================
import os

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score

SPLIT_DIR   = "data/processed/split"
HEADERS_DIR = "firmware/generated_headers"

F_RR_REL, F_RR_S, F_LARG, F_SUB, F_DESC = 0, 3, 11, 12, 13
LIMIAR_LARGO_MS = 110   # a medição dá ~90% da duração real: 110 ms ≈ 120 ms clínicos


def carregar(split, scaler, classes):
    X = scaler.inverse_transform(np.load(os.path.join(SPLIT_DIR, f"X_{split}.npy")))
    y = classes[np.load(os.path.join(SPLIT_DIR, f"y_{split}.npy"))]
    r = np.load(os.path.join(SPLIT_DIR, f"r_{split}.npy"))
    orig = np.array([not s.endswith("_aug") for s in r])
    return X[orig], y[orig], r[orig]


def resumo(v):
    if len(v) == 0:
        return f"{'—':>8}{'':>16}{'':>8}"
    p25, p50, p75 = np.percentile(v, [25, 50, 75])
    return f"{p50:>8.0f}{f'({p25:.0f}–{p75:.0f})':>16}{100 * np.mean(v > LIMIAR_LARGO_MS):>7.0f}%"


def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    s = np.concatenate([pos, neg])
    lab = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    return roc_auc_score(lab, s)


def main():
    scaler  = joblib.load(os.path.join(HEADERS_DIR, "scaler.pkl"))
    classes = np.array(joblib.load(os.path.join(HEADERS_DIR, "encoder.pkl")).classes_).astype(str)
    dados = {s: carregar(s, scaler, classes) for s in ("train", "test")}

    # ------------------------------------------------------------------ 1
    print("=" * 72)
    print("1) LARGURA DO QRS POR CLASSE (ms) — mediana (p25–p75) e % acima de "
          f"{LIMIAR_LARGO_MS} ms")
    print("=" * 72)
    print(f"{'Classe':<7}{'TREINO':>8}{'':>16}{'largos':>8}   {'TESTE':>8}{'':>16}{'largos':>8}")
    for c in classes:
        lin = f"{c:<7}"
        for s in ("train", "test"):
            X, y, _ = dados[s]
            lin += resumo(X[y == c, F_LARG] * 1000) + "   "
        print(lin)

    # ------------------------------------------------------------------ 2
    print("\n" + "=" * 72)
    print("2) A LARGURA SEPARA DE N?  AUC (0,5 = não separa; 1,0 = separa perfeitamente)")
    print("=" * 72)
    print(f"{'Comparação':<28}{'treino':>10}{'teste':>10}")
    for c in ("L", "R", "V", "B", "f", "F", "A"):
        vals = []
        for s in ("train", "test"):
            X, y, _ = dados[s]
            vals.append(auc(X[y == c, F_LARG], X[y == "N", F_LARG]))
        print(f"{'largura: ' + c + ' mais largo que N':<28}{vals[0]:>10.3f}{vals[1]:>10.3f}")
    for f_idx, nome in [(F_RR_REL, "RR_pre relativo"), (F_RR_S, "RR_pre em segundos")]:
        vals = []
        for s in ("train", "test"):
            X, y, _ = dados[s]
            # A é prematuro: RR menor que N -> AUC de "N maior que A"
            vals.append(auc(X[y == "N", f_idx], X[y == "A", f_idx]))
        print(f"{nome + ': A < N':<28}{vals[0]:>10.3f}{vals[1]:>10.3f}")

    # ------------------------------------------------------------------ 3
    print("\n" + "=" * 72)
    print("3) POR PACIENTE — largura mediana (ms) dos batimentos de cada classe")
    print("   (N do mesmo paciente ao lado, quando houver ≥ 20 batimentos)")
    print("=" * 72)
    for c in ("L", "R", "A", "B", "f"):
        print(f"\nClasse {c}:")
        print(f"  {'split':<6}{'paciente':<10}{'n':>6}{'largura ' + c:>12}{'% largos':>10}"
              f"{'N mesmo pac.':>14}{'RR_pre rel':>12}{'RR_pre s':>10}")
        for s in ("train", "test"):
            X, y, r = dados[s]
            pacs = sorted(set(r[y == c]), key=lambda p: -np.sum((r == p) & (y == c)))
            for p in pacs:
                m = (r == p) & (y == c)
                if m.sum() < 20:
                    continue
                mn = (r == p) & (y == "N")
                n_larg = (f"{np.median(X[mn, F_LARG]) * 1000:>14.0f}" if mn.sum() >= 20
                          else f"{'—':>14}")
                print(f"  {s:<6}{p:<10}{m.sum():>6}{np.median(X[m, F_LARG]) * 1000:>12.0f}"
                      f"{100 * np.mean(X[m, F_LARG] * 1000 > LIMIAR_LARGO_MS):>9.0f}%"
                      f"{n_larg}{np.median(X[m, F_RR_REL]):>12.2f}{np.median(X[m, F_RR_S]):>10.2f}")

    # ------------------------------------------------------------------ 4
    print("\n" + "=" * 72)
    print("4) N POR PACIENTE — a largura do N normal varia muito entre pacientes?")
    print("=" * 72)
    for s in ("train", "test"):
        X, y, r = dados[s]
        med = []
        for p in sorted(set(r)):
            m = (r == p) & (y == "N")
            if m.sum() >= 50:
                med.append((np.median(X[m, F_LARG]) * 1000, p))
        med.sort()
        if med:
            print(f"  {s:<6} {len(med)} pacientes | mediana do N: mín {med[0][0]:.0f} ms ({med[0][1]})"
                  f", máx {med[-1][0]:.0f} ms ({med[-1][1]})")
    print()


if __name__ == "__main__":
    main()
