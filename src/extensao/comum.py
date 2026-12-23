"""Dados, métricas e intervalo de confiança usados por fan.py e calibracao.py.

Lê os arquivos que o pipeline da branch correcoes-consolidadas já grava em data/processed/split.
"""
import os

import numpy as np

from src.analysis.aami import para_aami
from src.features.huang import grupos_de_pacientes

SPLIT = "data/processed/split"
NOMES = np.array(["A", "B", "F", "L", "N", "R", "V", "f"])   # ordem do LabelEncoder do pipeline
AAMI = "NSVFQ"
PARA_AAMI = np.array([AAMI.index(c) for c in para_aami(NOMES)])
MARCAPASSO = {"102", "104", "107", "217"}
FS = 360


def ler(nome):
    return np.load(os.path.join(SPLIT, nome + ".npy"), allow_pickle=True)


def pacientes(r):
    return np.array([str(x).split("_")[0] for x in r])


def treino():
    return ler("X_train").astype(np.float32), ler("y_train").astype(int)


def avaliacao(conjunto):
    """conjunto = 'cvorig' (batimentos originais do DS1) ou 'test' (DS2)."""
    return ler(f"X_{conjunto}").astype(np.float32), ler(f"y_{conjunto}").astype(int), pacientes(ler(f"r_{conjunto}"))


def grupos():
    """Os mesmos 5 grupos de pacientes da validação cruzada do pipeline."""
    grupo, g, *_ = grupos_de_pacientes(NOMES[ler("y_train").astype(int)], ler("r_train"), 5)
    _, _, r = avaliacao("cvorig")
    return g, np.array([grupo[p] for p in r])


def instantes(conjunto):
    """Amostra do pico central de cada batimento, na ordem das linhas de X. Confere classe e paciente."""
    destino = os.path.join(SPLIT, f"T_{conjunto}.npy")
    if os.path.exists(destino):
        return np.load(destino)
    pasta = os.path.join(SPLIT, "cv_orig" if conjunto == "cvorig" else conjunto)
    T, classes, pac = [], [], []
    for c in sorted(os.listdir(pasta)):
        for f in sorted(x for x in os.listdir(os.path.join(pasta, c)) if x.endswith(".csv")):
            with open(os.path.join(pasta, c, f)) as h:
                linhas = [x.split(",") for x in h.read().splitlines()[1:]]
            T.append([int(x[2]) for x in linhas if x[3] != "NC"][1])
            classes.append(c)
            pac.append(f.split("_")[3])
    _, y, r = avaliacao(conjunto)
    assert (NOMES[y] == np.array(classes)).all(), "ordem das classes diferente da de X"
    assert (r == np.array(pac)).all(), "ordem dos pacientes diferente da de X"
    np.save(destino, np.array(T))
    return np.array(T)


class Avaliador:
    """F1 AAMI sem marcapasso, com reamostragem de pacientes (5.000 vezes)."""

    def __init__(self, y, r, n=5000):
        ok = ~np.isin(r, list(MARCAPASSO))
        self.ok, self.t, self.r = ok, PARA_AAMI[y[ok]], r[ok]
        self.pac = sorted(set(self.r))
        k = len(self.pac)
        self.pesos = np.vstack([np.ones(k, int), np.random.default_rng(0).multinomial(k, [1 / k] * k, n)])

    def f1(self, pred):
        """Matriz (1 + n) x 4: F1 de N, S, V e F. A linha 0 usa os pacientes como são."""
        p = PARA_AAMI[pred[self.ok]]
        M = np.array([np.bincount(self.t[self.r == q] * 5 + p[self.r == q], minlength=25).reshape(5, 5)
                      for q in self.pac])
        cm = np.einsum("bp,pij->bij", self.pesos, M)
        tp, d = np.einsum("bii->bi", cm), cm.sum(1) + cm.sum(2)
        return (100 * np.where(d > 0, 2 * tp / np.maximum(d, 1), 0))[:, :4]


def ic(d):
    return f"{d[0]:+.1f} [{np.percentile(d[1:], 2.5):+.1f}; {np.percentile(d[1:], 97.5):+.1f}]"
