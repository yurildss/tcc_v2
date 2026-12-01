# =============================================================================
# src/features/huang.py — escores N×L, N×R e L×R de Huang et al. (2014)
# =============================================================================
# A linha de base de Huang et al. (2014, BioMed Eng OnLine 13:72), rodada no
# nosso DS1 -> DS2 (src/analysis/huang_lr.py, run de 30/11/2026), acha 88,5%
# dos R do teste (+P 95,9%) com os mesmos 3 pacientes de R do treino, enquanto
# o KAN e o XGBoost com features achavam 9% e 1%. A informação está na forma
# de onda de MLII + canal 1; as features à mão é que não a capturam.
#
# Aqui os três classificadores do artigo viram 3 FEATURES contínuas do KAN:
#   N×L : ||x - c_N||² - ||x - c_L||²   (centroides; > 0 = mais perto de L)
#   N×R : LDA com covariância ponderada sobre ICA (100 componentes/derivação)
#   L×R : margem do SVM linear sobre as mesmas componentes ICA
# x = [janela z-score de 200 amostras de MLII | idem do canal 1 | RR_pre (s)].
#
# Os três são LINEARES em x (no centroide, o termo ||x||² se cancela; ICA,
# LDA e SVM são lineares). Depois de ajustar, o projetor guarda só uma matriz
# 3×401 e um viés: no ESP32 são 3 produtos escalares (~4,8 KB de pesos).
#
# Sem vazamento: o pipeline ajusta um projetor com os pacientes de treino da
# fase 1 (20) e outro com os 24 da fase 2, só com batimentos ORIGINAIS que
# têm canal 1; validação e teste só recebem a projeção.
# =============================================================================
import numpy as np
from sklearn.decomposition import FastICA
from sklearn.svm import LinearSVC

SEED = 42
N_JANELA = 200                      # amostras por derivação
DIM = 2 * N_JANELA + 1              # MLII + canal 1 + RR
W1, W2, C_SVM = 0.03, 0.6, 0.1      # parâmetros do artigo para 2 derivações
NOMES = ["Huang N x L (centroide)", "Huang N x R (ICA + LDA)", "Huang L x R (SVM linear)"]


def grupos_de_pacientes(y, r, n_grupos):
    """Grupos de pacientes usados nos escores fora da amostra (pipeline_kan) e
    na validação cruzada da fase 1 (cv_kan), para que os dois usem a MESMA
    divisão. Pacientes de L/R primeiro, um por grupo, para que o complemento de
    cada grupo ainda tenha L e R; os demais em rodízio, em ordem.
    y: rótulo de cada linha (texto); r: registro ('<paciente>_...'; os
    batimentos sintéticos terminam em '_aug' e vão com o paciente de origem).
    Devolve (grupo por paciente, grupo de cada linha, linha original?, paciente
    de cada linha, pacientes de L/R)."""
    orig = np.array([not str(x).endswith("_aug") for x in r])
    pac = np.array([str(x).split("_")[0] for x in r])
    lr = sorted(set(pac[orig & np.isin(y, ["L", "R"])]))
    resto = sorted(set(pac) - set(lr))
    grupo = {p: i % n_grupos for i, p in enumerate(lr + resto)}
    return grupo, np.array([grupo[p] for p in pac]), orig, pac, lr


def _amostra_ica(rec, y, rng):
    """10 N por registro com N, 100 L por registro com L, 80 R por registro com R."""
    idx = []
    for c, k in (("N", 10), ("L", 100), ("R", 80)):
        for r in sorted(set(rec[y == c])):
            cand = np.flatnonzero((y == c) & (rec == r))
            idx += list(rng.choice(cand, min(k, len(cand)), replace=False))
    return np.array(sorted(idx))


class ProjetorHuang:
    def fit(self, J, y, rec):
        """J: (n, 401) janelas de batimentos ORIGINAIS com canal 1; y: classes;
        rec: paciente. Só N, L e R entram."""
        ok = np.isfinite(J).all(axis=1) & np.isin(y, ["N", "L", "R"])
        J, y, rec = J[ok].astype(np.float64), y[ok], rec[ok]
        faltam = [c for c in "NLR" if not np.any(y == c)]
        assert not faltam, f"projetor de Huang sem batimentos de {faltam}"

        # N × L: centroides; ||x-cN||² - ||x-cL||² = 2x·(cL-cN) + ||cN||² - ||cL||²
        cN, cL = J[y == "N"].mean(0), J[y == "L"].mean(0)
        w_nl, b_nl = 2 * (cL - cN), float(cN @ cN - cL @ cL)

        # ICA por derivação na amostra equilibrada por paciente
        rng = np.random.default_rng(SEED)
        ia = _amostra_ica(rec, y, rng)
        partes = []                      # (fatia de x, média, matriz de separação)
        for ini in (0, N_JANELA):
            sl = slice(ini, ini + N_JANELA)
            ica = FastICA(n_components=100, whiten="unit-variance",
                          random_state=SEED, max_iter=2000)
            ica.fit(J[ia, sl])
            partes.append((sl, ica.mean_, ica.components_))      # transform = (x-mean) @ comp.T

        def feats(X):
            return np.hstack([(X[:, sl] - mu) @ comp.T for sl, mu, comp in partes]
                             + [X[:, -1:]])

        F = feats(J)

        # N × R: LDA com covariância ponderada e priors iguais
        Fn, Fr = F[y == "N"], F[y == "R"]
        mn, mr = Fn.mean(0), Fr.mean(0)
        S = W1 * (Fn - mn).T @ (Fn - mn) + W2 * (Fr - mr).T @ (Fr - mr)
        S += np.eye(len(S)) * 1e-6 * np.trace(S) / len(S)
        Si = np.linalg.inv(S)
        w_lda = Si @ (mr - mn)
        b_lda = float(-0.5 * (mr @ Si @ mr - mn @ Si @ mn))

        # L × R: SVM linear (positivo = R)
        lr = np.isin(y, ["L", "R"])
        svm = LinearSVC(C=C_SVM, max_iter=50000, random_state=SEED)
        svm.fit(F[lr], (y[lr] == "R").astype(int))
        w_svm, b_svm = svm.coef_[0], float(svm.intercept_[0])

        # Composição linear: F = x @ M + m0  ->  escore = x @ (M @ w) + (m0 @ w + b)
        M = np.zeros((DIM, F.shape[1]))
        m0 = np.zeros(F.shape[1])
        col = 0
        for sl, mu, comp in partes:
            k = comp.shape[0]
            M[sl, col:col + k] = comp.T
            m0[col:col + k] = -mu @ comp.T
            col += k
        M[-1, col] = 1.0

        self.W = np.stack([w_nl, M @ w_lda, M @ w_svm]).astype(np.float64)       # (3, 401)
        self.b = np.array([b_nl, m0 @ w_lda + b_lda, m0 @ w_svm + b_svm])
        # conferência: a forma linear reproduz os classificadores originais
        ref = np.c_[J @ w_nl + b_nl, F @ w_lda + b_lda, svm.decision_function(F)]
        dif = np.abs(self.escores(J) - ref).max(axis=0) / (np.abs(ref).max(axis=0) + 1e-9)
        assert (dif < 1e-6).all(), f"forma linear de Huang diverge: {dif}"
        self.n_fit = {c: int(np.sum(y == c)) for c in "NLR"}
        return self

    def escores(self, J):
        """(n, 3); NaN onde a janela não tem canal 1."""
        J = np.asarray(J, dtype=np.float64)
        out = np.full((len(J), 3), np.nan)
        ok = np.isfinite(J).all(axis=1)
        out[ok] = J[ok] @ self.W.T + self.b
        return out
