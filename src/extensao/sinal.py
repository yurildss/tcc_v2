"""Teste da FAN sobre o SINAL (a versão ligada à ideia de Fourier), contra a CNN1D do TCC.

Uso:  python -m src.extensao.sinal             -> validação cruzada nos pacientes de treino (DS1)
      python -m src.extensao.sinal --teste     -> uma execução no DS2, com a configuração fixada abaixo

Entrada: segmento R anterior -> R posterior (canal 0), interpolado em 400 amostras, como descreve a
seção 4.4 do TCC. Hoje o benchmark.py entrega as 66 features à CNN1D, e não o sinal.
CNN: a CNN1D do benchmark.py. FAN: mesmas larguras; em cada camada, cos, sen e GELU no lugar da ReLU.
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torch.nn as nn

from src.extensao.comum import NOMES, SPLIT, Avaliador, avaliacao, grupos, ic, ler, pacientes
from src.features.extract import record_from_filename

N, EPOCAS, SEMENTES = 400, 3, (0, 1, 2)
PASTAS = {"train": "train_full", "cvorig": "cv_orig", "test": "test"}


def _segmento(caminho):
    with open(caminho) as h:
        linhas = [x.split(",") for x in h.read().splitlines()[1:]]
    a, _, b = [i for i, x in enumerate(linhas) if x[3] != "NC"][:3]
    s = np.array([float(x[0]) for x in linhas[a:b + 1]])
    s = np.interp(np.linspace(0, len(s) - 1, N), np.arange(len(s)), s)
    return ((s - s.mean()) / max(s.std(), 1e-6)).astype(np.float32)


def sinais(conjunto):
    destino = os.path.join(SPLIT, f"S_{conjunto}.npy")
    if not os.path.exists(destino):
        pasta = os.path.join(SPLIT, PASTAS[conjunto])
        fs = [(c, f) for c in sorted(os.listdir(pasta)) for f in sorted(os.listdir(os.path.join(pasta, c)))
              if f.endswith(".csv")]
        assert ([c for c, _ in fs] == NOMES[ler(f"y_{conjunto}").astype(int)]).all(), "ordem diferente da de X"
        r = pacientes(ler(f"r_{conjunto}"))
        assert all(record_from_filename(f) == q for (_, f), q in zip(fs, r)), "pacientes em ordem diferente da de X"
        with ProcessPoolExecutor(min(4, os.cpu_count())) as ex:
            S = np.array(list(ex.map(_segmento, [os.path.join(pasta, c, f) for c, f in fs], chunksize=256)))
        np.save(destino, S)
    return np.load(destino)


class CNN(nn.Module):
    """A CNN1D do benchmark.py."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 16, 5, padding=2), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Flatten(), nn.Linear(32 * (N // 4), 64), nn.ReLU(), nn.Linear(64, 8))

    def forward(self, x):
        return self.net(x[:, None])


class ConvFAN(nn.Module):
    def __init__(self, a, b, proporcao=0.25):
        super().__init__()
        n = int(b * proporcao)
        self.periodica = nn.Conv1d(a, n, 5, padding=2)
        self.comum = nn.Sequential(nn.Conv1d(a, b - 2 * n, 5, padding=2), nn.BatchNorm1d(b - 2 * n), nn.GELU())

    def forward(self, x):
        p = self.periodica(x)
        return torch.cat([torch.cos(p), torch.sin(p), self.comum(x)], dim=1)


class CNNFAN(nn.Module):
    def __init__(self):
        super().__init__()
        from src.extensao.fan import CamadaFAN
        self.net = nn.Sequential(ConvFAN(1, 16), nn.MaxPool1d(2), ConvFAN(16, 32), nn.MaxPool1d(2),
                                 nn.Flatten(), CamadaFAN(32 * (N // 4), 64), nn.Linear(64, 8))

    def forward(self, x):
        return self.net(x[:, None])


TIPOS = {"CNN": CNN, "CNN-FAN": CNNFAN}


def treinar_e_prever(tipo, X, y, Xo, semente, epocas=(EPOCAS,)):
    """Previsões ao fim de cada época pedida."""
    torch.manual_seed(semente)
    m, g = TIPOS[tipo](), torch.Generator().manual_seed(semente)
    otim = torch.optim.Adam(m.parameters(), lr=1e-3)
    X, y, Xo, saida = torch.tensor(X), torch.tensor(y), torch.tensor(Xo), {}
    for ep in range(1, max(epocas) + 1):
        m.train()
        ordem = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), 128):
            j = ordem[i:i + 128]
            otim.zero_grad()
            nn.functional.cross_entropy(m(X[j]), y[j]).backward()
            otim.step()
        if ep in epocas:
            m.eval()
            with torch.no_grad():
                saida[ep] = torch.cat([m(b).argmax(1) for b in Xo.split(1024)]).numpy()
    return saida


def tarefa(args):
    tipo, conjunto, k, s, epocas = args
    torch.set_num_threads(1)
    X, y, Xo = sinais("train"), ler("y_train").astype(int), sinais(conjunto)
    if conjunto == "cvorig":
        g, go = grupos()
        X, y, Xo = X[g != k], y[g != k], Xo[go == k]
    return tipo, k, s, treinar_e_prever(tipo, X, y, Xo, s, epocas)


def main():
    conjunto = "test" if "--teste" in sys.argv else "cvorig"
    epocas = (1, 3, 5) if "--curva" in sys.argv and conjunto == "cvorig" else (EPOCAS,)
    sinais("train"), sinais(conjunto)
    _, yo, ro = avaliacao(conjunto)
    go = grupos()[1] if conjunto == "cvorig" else np.zeros(len(yo), int)
    tarefas = [(t, conjunto, k, s, epocas) for s in SEMENTES for k in sorted(set(go)) for t in TIPOS]
    P = {(t, e): np.zeros((len(SEMENTES), len(yo)), int) for t in TIPOS for e in epocas}
    with ProcessPoolExecutor(min(4, os.cpu_count())) as ex:
        for t, k, s, saida in ex.map(tarefa, tarefas):
            for e, p in saida.items():
                P[t, e][s, go == k] = p
            print("pronto", t, "grupo", k, "semente", s, file=sys.stderr, flush=True)
    os.makedirs("resultados_extensao", exist_ok=True)
    np.savez_compressed(f"resultados_extensao/sinal_{conjunto}.npz", **{f"{t}_e{e}": p for (t, e), p in P.items()})
    av = Avaliador(yo, ro)
    print("DS2 (teste)" if conjunto == "test" else "DS1 (validação cruzada)", "| sinal | AAMI sem marcapasso | 3 sementes")
    for t, C in TIPOS.items():
        print(f"{t}: {sum(p.numel() for p in C().parameters())} parâmetros")
    for e in epocas:
        F = {}
        for t in TIPOS:
            F[t] = np.mean([av.f1(p) for p in P[t, e]], 0)
            print(f"{e} épocas {t:8} macro-F1 {F[t][0].mean():.1f} | N, S e V {F[t][0, :3].mean():.1f} | "
                  + " ".join(f"{c} {x:.1f}" for c, x in zip("NSVF", F[t][0])))
        d = F["CNN-FAN"] - F["CNN"]
        print("   CNN-FAN - CNN: macro-F1", ic(d.mean(1)), "| N, S e V", ic(d[:, :3].mean(1)), flush=True)


if __name__ == "__main__":
    main()
