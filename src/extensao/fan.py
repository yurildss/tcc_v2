"""Teste da FAN (Dong et al., 2025, 10.52202/085713-2225) contra uma MLP com as mesmas larguras.

Uso:  python -m src.extensao.fan             -> validação cruzada nos pacientes de treino (DS1)
      python -m src.extensao.fan --teste     -> uma execução no DS2, com a configuração fixada abaixo

Configuração fixada pela validação cruzada da MLP e da FAN no DS1; o DS2 não foi usado para escolher.
"""
import sys

import numpy as np
import torch
import torch.nn as nn

from src.extensao.comum import Avaliador, avaliacao, grupos, ic, treino

LARGURAS, EPOCAS, SEMENTES = (64, 32), 3, (0, 1, 2)


class CamadaFAN(nn.Module):
    """Saída = [cos(Wp x), sen(Wp x), GELU(Wg x)]; 1/4 da largura para cos e 1/4 para sen."""

    def __init__(self, n_in, n_out, proporcao=0.25):
        super().__init__()
        n = int(n_out * proporcao)
        self.periodica = nn.Linear(n_in, n)
        self.comum = nn.Linear(n_in, n_out - 2 * n)

    def forward(self, x):
        p = self.periodica(x)
        return torch.cat([torch.cos(p), torch.sin(p), nn.functional.gelu(self.comum(x))], dim=1)


def treinar(tipo, X, y, semente):
    torch.manual_seed(semente)
    camadas, a = [], X.shape[1]
    for b in LARGURAS:
        camadas += [CamadaFAN(a, b)] if tipo == "FAN" else [nn.Linear(a, b), nn.GELU()]
        a = b
    m = nn.Sequential(*camadas, nn.Linear(a, 8))
    otim = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.1)
    g = torch.Generator().manual_seed(semente)
    X, y = torch.tensor(X), torch.tensor(y)
    for _ in range(EPOCAS):
        ordem = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), 512):
            j = ordem[i:i + 512]
            otim.zero_grad()
            nn.functional.cross_entropy(m(X[j]), y[j]).backward()
            otim.step()
    return m.eval()


def prever(m, X):
    with torch.no_grad():
        return m(torch.tensor(X)).argmax(1).numpy()


def main():
    torch.set_num_threads(4)
    teste = "--teste" in sys.argv
    X, y = treino()
    Xo, yo, ro = avaliacao("test" if teste else "cvorig")
    if not teste:
        g, go = grupos()
    av, F = Avaliador(yo, ro), {}
    print("DS2 (teste)" if teste else "DS1 (validação cruzada)", "| AAMI sem marcapasso | média de 3 sementes")
    for tipo in ("MLP", "FAN"):
        fs = []
        for s in SEMENTES:
            if teste:
                p = prever(treinar(tipo, X, y, s), Xo)
            else:
                p = np.zeros(len(yo), int)
                for k in range(5):
                    p[go == k] = prever(treinar(tipo, X[g != k], y[g != k], s), Xo[go == k])
            fs.append(av.f1(p))
        F[tipo] = np.mean(fs, 0)
        n, sv, v, f = F[tipo][0]
        print(f"{tipo}: macro-F1 {F[tipo][0].mean():.1f} | N, S e V {F[tipo][0, :3].mean():.1f} "
              f"| N {n:.1f} S {sv:.1f} V {v:.1f} F {f:.1f}", flush=True)
    d = F["FAN"] - F["MLP"]
    print("FAN - MLP: macro-F1", ic(d.mean(1)), "| N, S e V", ic(d[:, :3].mean(1)))


if __name__ == "__main__":
    main()
