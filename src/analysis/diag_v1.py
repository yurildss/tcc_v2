# =============================================================================
# src/analysis/diag_v1.py — as features de V1 separam L e R de N?
# =============================================================================
# Mesma lógica do diag_qrs.py, para as features da 2ª derivação [49-59].
# Só entram batimentos ORIGINAIS com V1 real (v1_*.npy = 1); os preenchidos
# com a mediana do treino ficam de fora.
#
# Uso: python3 -m src.analysis.diag_v1
# =============================================================================
import os

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score

SPLIT_DIR   = "data/processed/split"
HEADERS_DIR = "firmware/generated_headers"

F_LARG0 = 11
F_W1, F_WC, F_WMAX, F_AREA, F_RMAX, F_SMAX, F_NPICOS, F_POSR, F_TERM, F_FRAC2, F_NEG = range(49, 60)

# (índice, nome, escala para impressão, casas decimais); colunas de 13 caracteres
COLUNAS = [
    (F_LARG0,  "larg MLII ms", 1000, 0),
    (F_W1,     "larg V1 ms",   1000, 0),
    (F_WC,     "larg comb ms", 1000, 0),
    (F_NPICOS, "picos+ V1",    1,    1),
    (F_POSR,   "pos R V1",     1,    2),
    (F_TERM,   "área term*1e3", 1000, 1),
    (F_NEG,    "frac neg V1",  1,    2),
]
LARG = 14


def cabecalho():
    return "".join(f"{n:>{LARG}}" for _, n, _, _ in COLUNAS)


def valores(X, sel):
    return "".join(f"{np.median(X[sel, i]) * esc:>{LARG}.{d}f}" for i, _, esc, d in COLUNAS)

# AUC "classe > N" (para as que caem em L/R, o sentido esperado vem ao lado)
COMPARACOES = [
    (F_LARG0, "largura MLII"),
    (F_W1,    "largura V1"),
    (F_WC,    "largura combinada"),
    (F_WMAX,  "maior largura"),
    (F_NPICOS, "nº picos positivos V1"),
    (F_TERM,  "área terminal V1"),
    (F_NEG,   "fração negativa V1"),
]


def carregar(split, scaler, classes):
    X = scaler.inverse_transform(np.load(os.path.join(SPLIT_DIR, f"X_{split}.npy")))
    y = classes[np.load(os.path.join(SPLIT_DIR, f"y_{split}.npy"))]
    r = np.load(os.path.join(SPLIT_DIR, f"r_{split}.npy"))
    v = np.load(os.path.join(SPLIT_DIR, f"v1_{split}.npy")).astype(bool)
    ok = v & np.array([not s.endswith("_aug") for s in r])
    return X[ok], y[ok], r[ok]


def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    lab = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    return roc_auc_score(lab, np.r_[pos, neg])


def main():
    scaler  = joblib.load(os.path.join(HEADERS_DIR, "scaler.pkl"))
    classes = np.array(joblib.load(os.path.join(HEADERS_DIR, "encoder.pkl")).classes_).astype(str)
    dados = {s: carregar(s, scaler, classes) for s in ("train", "test")}

    print("=" * 78)
    print("1) V1 — MEDIANAS POR CLASSE (só batimentos originais com V1)")
    print("=" * 78)
    print(f"{'split':<6} {'classe':<6} {'n':>6}" + cabecalho())
    for split, (X, y, _) in dados.items():
        for c in ("N", "L", "R", "V"):
            sel = y == c
            if sel.any():
                print(f"{split:<6} {c:<6} {sel.sum():>6}" + valores(X, sel))

    print()
    print("=" * 78)
    print("2) AUC contra N (0,5 = não separa; perto de 0 ou 1 = separa)")
    print("=" * 78)
    print(f"{'feature':<24}{'L tr':>8}{'L te':>8}{'R tr':>8}{'R te':>8}{'L×R tr':>9}{'L×R te':>9}")
    for idx, nome in COMPARACOES:
        lin = f"{nome:<24}"
        for c in ("L", "R"):
            for split in ("train", "test"):
                X, y, _ = dados[split]
                lin += f"{auc(X[y == c, idx], X[y == 'N', idx]):>8.3f}"
        for split in ("train", "test"):
            X, y, _ = dados[split]
            lin += f"{auc(X[y == 'R', idx], X[y == 'L', idx]):>9.3f}"
        print(lin)

    print()
    print("=" * 78)
    print("3) POR PACIENTE — L e R (e N do mesmo paciente, se houver ≥ 20)")
    print("=" * 78)
    for c in ("L", "R"):
        print(f"\nClasse {c}:")
        print(f"{'split':<6} {'pac':<6} {'n':>6}" + cabecalho())
        for split, (X, y, r) in dados.items():
            for pac in sorted(set(r[y == c])):
                sel = (y == c) & (r == pac)
                print(f"{split:<6} {pac:<6} {sel.sum():>6}" + valores(X, sel))
                seln = (y == "N") & (r == pac)
                if seln.sum() >= 20:
                    print(f"{'':<6} {'  N':<6} {seln.sum():>6}" + valores(X, seln))


if __name__ == "__main__":
    main()
