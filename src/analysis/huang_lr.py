# =============================================================================
# src/analysis/huang_lr.py — linha de base de Huang et al. (2014) para N/L/R
# =============================================================================
# Huang H, Liu J, Zhu Q, Wang R, Hu G. "Detection of inter-patient left and
# right bundle branch block heartbeats in ECG using ensemble classifiers".
# BioMedical Engineering OnLine 13:72, 2014. É o único trabalho revisado que
# acerta L e R no mesmo split DS1/DS2 (L: Se 91,4% / +P 37,3%; R: Se 92,8% /
# +P 88,8%). Reproduzi-lo diz se o nosso pipeline de dados (alinhamento,
# canais, rótulos) permite o resultado publicado. Nada aqui é usado pelo KAN.
#
# Método (seções 2–3 do artigo):
#   - janela de 0,278 s antes e depois da anotação = 100 + 100 amostras por
#     derivação, sem filtro, z-score por batimento e por derivação;
#   - N × L: classificador de distância mínima (centroide) na forma de onda
#     bruta (A+B: 400 amostras + RR = 401-D), centroides de todo o DS1;
#   - N × R: 100 componentes FastICA por derivação (aprendidas em 10 N de
#     cada registro do DS1 com N, 100 L de cada registro com L e 80 R de cada
#     registro com R) + RR, LDA com covariância ponderada
#     Σ = w1·S_N + w2·S_R e priors iguais; (w1, w2) do artigo:
#     derivação A (0,01; 0,4), A+B (0,03; 0,6);
#   - L × R: SVM linear (liblinear) nas features ICA + RR; C do artigo:
#     A = 100, A+B = 0,1;
#   - voto da maioria entre os três; se os três discordam, N.
#   - DS1/DS2 de de Chazal sem os 4 registros de marcapasso.
# Lacunas do artigo (decisões minhas, documentadas): o RR não é definido
# (uso o RR anterior em segundos); a métrica do centroide não é dita (uso a
# euclidiana); não diz se a ICA é por derivação ou conjunta (uso por
# derivação, "100 componentes por derivação"). Os parâmetros (w1, w2, C) são
# os escolhidos no artigo — nada é ajustado aqui, e o teste não é usado para
# escolher nada.
#
# Configurações: "A" (só channel_0 = MLII) e "A+B" (MLII + 2ª derivação do
# MIT-BIH como ela é: V1 na maioria, V4 no 124, V5/V2 em 100/103/117/123).
# A+B só roda se todos os batimentos tiverem channel_1.
#
# Uso: python3 -m src.analysis.huang_lr
#      HUANG_CUT_DIR=<pasta com N/, L/, R/> para usar outros cortes.
# =============================================================================
import glob
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.decomposition import FastICA
from sklearn.svm import LinearSVC

CUT_DIR = os.environ.get("HUANG_CUT_DIR", "data/processed/cut_beats")
SAIDA   = "benchmark_resultados/huang_lr.txt"
FS      = 360
MEIA    = 100                      # 0,278 s × 360 Hz
SEED    = 0
# Unidade do RR anexado às features. O artigo não define; só o centroide
# (N×L) e, um pouco, o SVM são sensíveis à escala. Em segundos o RR pesa pouco
# perto das 200–400 amostras z-score; em amostras (~300) ele domina o centroide.
# Rodam as duas; a principal é "s".
RR_UNIDADES = [u for u in os.environ.get("HUANG_RR", "s").split(",") if u]
# Derivações avaliadas (o run de 30/11 já registrou A e A+B com RR em s e em
# amostras; por padrão fica só A+B em segundos, ~3 min em vez de ~14)
CONFIGS = [c for c in os.environ.get("HUANG_CONFIGS", "A+B").split(",") if c]

DS1 = ["101", "106", "108", "109", "112", "114", "115", "116", "118", "119", "122",
       "124", "201", "203", "205", "207", "208", "209", "215", "220", "223", "230"]
DS2 = ["100", "103", "105", "111", "113", "117", "121", "123", "200", "202", "210",
       "212", "213", "214", "219", "221", "222", "228", "231", "232", "233", "234"]

PARAMS = {"A": {"w1": 0.01, "w2": 0.4, "C": 100.0},
          "A+B": {"w1": 0.03, "w2": 0.6, "C": 0.1}}

# Valores publicados (Tabelas 3, 4, 6 e 7 do artigo), para comparação.
ARTIGO = {
    "A": {"NxL": "L Se 32,4", "NxR": "R Se 48,1 / +P 43,8; N 94,1",
          "LxR": "L Se 50,3; R Se 99,9"},
    "A+B": {"NxL": "L Se 91,4 / +P 36,8; N 82,3", "NxR": "R Se 92,9 / +P 88,4; N 98,8",
            "LxR": "L Se 99,9; R Se 99,9",
            "ens": "L Se 91,4 / +P 37,3; R Se 92,8 / +P 88,8; N 81,5 | "
                   "111: 83,4  214: 99,9  212: 97,6  231: 99,9  232: 48,6"},
}


def _janela(sig, pc):
    ini, fim = pc - MEIA, pc + MEIA
    w = sig[max(0, ini):min(len(sig), fim)].astype(np.float64)
    w = np.pad(w, (max(0, -ini), max(0, fim - len(sig))), mode="edge")
    return (w - w.mean()) / (w.std() + 1e-9)


def ler(path):
    df = pd.read_csv(path)
    pk = np.where(df["type"].values != "NC")[0]
    if len(pk) != 3:
        return None
    pp, pc = pk[0], pk[1]
    s = df["sample #"].values
    a = _janela(df["channel_0"].values, pc)
    b = None
    if "channel_1" in df.columns:
        c1 = df["channel_1"].values
        if np.isfinite(c1).all():
            b = _janela(c1, pc)
    rr = (s[pc] - s[pp]) / FS                      # segundos
    rec = os.path.basename(path).rsplit("_", 2)[-2]
    return rec, a, b, rr


def carregar():
    arqs, cls = [], []
    for c in ("N", "L", "R"):
        for p in sorted(glob.glob(os.path.join(CUT_DIR, c, f"{c}_beat_*_labeled.csv"))):
            if os.path.basename(p).rsplit("_", 2)[-2] in DS1 + DS2:
                arqs.append(p); cls.append(c)
    with ProcessPoolExecutor(os.cpu_count() or 1) as ex:
        res = list(ex.map(ler, arqs, chunksize=256))
    ok = [i for i, r in enumerate(res) if r is not None]
    rec = np.array([res[i][0] for i in ok])
    A = np.array([res[i][1] for i in ok], dtype=np.float32)
    tem_b = all(res[i][2] is not None for i in ok)
    B = np.array([res[i][2] for i in ok], dtype=np.float32) if tem_b else None
    rr = np.array([res[i][3] for i in ok], dtype=np.float32)
    y = np.array([cls[i] for i in ok])
    return rec, y, A, B, rr


def amostra_ica(rec, y, tr, rng):
    """10 N por registro do DS1 com N, 100 L por registro com L, 80 R por registro com R."""
    idx = []
    for c, k in (("N", 10), ("L", 100), ("R", 80)):
        for r in sorted(set(rec[tr & (y == c)])):
            cand = np.where(tr & (y == c) & (rec == r))[0]
            idx += list(rng.choice(cand, min(k, len(cand)), replace=False))
    return np.array(sorted(idx))


def lda_ponderado(Xn, Xr, w1, w2):
    mn, mr = Xn.mean(0), Xr.mean(0)
    S = w1 * (Xn - mn).T @ (Xn - mn) + w2 * (Xr - mr).T @ (Xr - mr)
    S += np.eye(len(S)) * 1e-6 * np.trace(S) / len(S)
    Si = np.linalg.inv(S)
    # g_R(x) - g_N(x) com priors iguais (o log P se cancela)
    w = Si @ (mr - mn)
    b = -0.5 * (mr @ Si @ mr - mn @ Si @ mn)
    return lambda X: np.where(X @ w + b > 0, "R", "N")


def metr(y, p, c):
    tp = np.sum((y == c) & (p == c))
    se = 100 * tp / max(1, np.sum(y == c))
    pp = 100 * tp / np.sum(p == c) if np.sum(p == c) else float("nan")
    return se, pp


def rodar(config, rec, y, A, B, rr, out, unidade="s"):
    tr, te = np.isin(rec, DS1), np.isin(rec, DS2)
    par = PARAMS[config]
    leads = [A] if config == "A" else [A, B]
    bruto = np.hstack(leads + [rr[:, None]])

    # N × L: centroide (distância euclidiana) na forma de onda bruta
    cN, cL = bruto[tr & (y == "N")].mean(0), bruto[tr & (y == "L")].mean(0)
    p_nl = np.where(((bruto - cL) ** 2).sum(1) < ((bruto - cN) ** 2).sum(1), "L", "N")

    # ICA por derivação, aprendida na amostra equilibrada por paciente
    rng = np.random.default_rng(SEED)
    ia = amostra_ica(rec, y, tr, rng)
    feats = []
    for X in leads:
        ica = FastICA(n_components=100, whiten="unit-variance", random_state=SEED, max_iter=2000)
        ica.fit(X[ia].astype(np.float64))
        feats.append(ica.transform(X.astype(np.float64)))
    F = np.hstack(feats + [rr[:, None]])

    # N × R: LDA com covariância ponderada
    lda = lda_ponderado(F[tr & (y == "N")], F[tr & (y == "R")], par["w1"], par["w2"])
    p_nr = lda(F)

    # L × R: SVM linear
    svm = LinearSVC(C=par["C"], max_iter=50000, random_state=SEED)
    m_lr = tr & np.isin(y, ["L", "R"])
    svm.fit(F[m_lr], y[m_lr])
    p_lr = svm.predict(F)

    # voto: maioria; três rótulos diferentes -> N
    votos = np.stack([p_nl, p_nr, p_lr], 1)
    ens = np.full(len(y), "N", dtype=object)
    for c in ("N", "L", "R"):
        ens[(votos == c).sum(1) >= 2] = c
    ens = ens.astype(str)

    def linha(txt=""):
        print(txt); out.append(txt)

    art = ARTIGO[config]
    linha(f"\n--- Derivação {config} | RR em {unidade}  (w1={par['w1']}, w2={par['w2']}, "
          f"C={par['C']}; ICA em {len(ia)} batimentos) ---")
    m = te & np.isin(y, ["N", "L"])
    se, pp = metr(y[m], p_nl[m], "L"); n_, _ = metr(y[m], p_nl[m], "N")
    linha(f"N×L (centroide)   : L Se {se:5.1f} / +P {pp:5.1f}; N {n_:5.1f}   | artigo: {art['NxL']}")
    m = te & np.isin(y, ["N", "R"])
    se, pp = metr(y[m], p_nr[m], "R"); n_, _ = metr(y[m], p_nr[m], "N")
    linha(f"N×R (ICA + LDA)   : R Se {se:5.1f} / +P {pp:5.1f}; N {n_:5.1f}   | artigo: {art['NxR']}")
    m = te & np.isin(y, ["L", "R"])
    sl, _ = metr(y[m], p_lr[m], "L"); sr, _ = metr(y[m], p_lr[m], "R")
    linha(f"L×R (SVM linear)  : L Se {sl:5.1f}; R Se {sr:5.1f}                | artigo: {art['LxR']}")

    yt, pt = y[te], ens[te]
    sl, pl = metr(yt, pt, "L"); sr, pr = metr(yt, pt, "R"); sn, pn = metr(yt, pt, "N")
    linha(f"COMITÊ (teste DS2): L Se {sl:5.1f} / +P {pl:5.1f}; R Se {sr:5.1f} / +P {pr:5.1f}; "
          f"N {sn:5.1f} / +P {pn:5.1f}")
    if "ens" in art:
        linha(f"                    artigo: {art['ens']}")
    linha("Matriz de confusão (linhas = verdadeiro; colunas = N L R):")
    for c in ("N", "L", "R"):
        linha(f"  {c}  " + "".join(f"{np.sum((yt == c) & (pt == d)):>8}" for d in ("N", "L", "R"))
              + f"   (total {np.sum(yt == c)})")
    rt = rec[te]
    por = []
    for r, c in (("111", "L"), ("214", "L"), ("212", "R"), ("231", "R"), ("232", "R")):
        s = (rt == r) & (yt == c)
        if s.any():
            por.append(f"{r} {c}: {100 * np.mean(pt[s] == c):5.1f}")
    linha("Por paciente (Se): " + " | ".join(por))
    for c in ("L", "R"):
        fp = (pt == c) & (yt != c)
        if fp.any():
            vals, cont = np.unique(rt[fp], return_counts=True)
            top = sorted(zip(cont, vals), reverse=True)[:5]
            linha(f"Falsos {c} ({fp.sum()}): " + ", ".join(f"{v} ({k})" for k, v in top))


def main():
    print("=" * 96)
    print("LINHA DE BASE — Huang et al. (2014), N/L/R, DS1 -> DS2 sem marcapasso")
    print(f"cortes: {CUT_DIR}")
    print("=" * 96)
    rec, y, A, B, rr = carregar()
    tr, te = np.isin(rec, DS1), np.isin(rec, DS2)
    print("batimentos:", " | ".join(f"{n} " + " ".join(f"{c} {np.sum(m & (y == c))}" for c in "NLR")
                                     for n, m in (("DS1", tr), ("DS2", te))))
    out = []
    for unidade in RR_UNIDADES:
        rr_u = rr if unidade == "s" else rr * FS
        if "A" in CONFIGS or B is None:
            rodar("A", rec, y, A, B, rr_u, out, unidade)
        if B is not None and "A+B" in CONFIGS:
            rodar("A+B", rec, y, A, B, rr_u, out, unidade)
    if B is None:
        print("\n(sem channel_1 em todos os batimentos: só a derivação A)")
    os.makedirs(os.path.dirname(SAIDA), exist_ok=True)
    with open(SAIDA, "w") as f:
        f.write("\n".join(out) + "\n")
    print(f"\nSalvo em {SAIDA}")


if __name__ == "__main__":
    main()
