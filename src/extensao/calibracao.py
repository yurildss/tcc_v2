"""Calibração por paciente da KAN de referência, feita no computador.

Uso:  python -m src.extensao.calibracao             -> pacientes de treino (DS1), validação cruzada
      python -m src.extensao.calibracao --teste     -> uma execução no DS2, com as opções abaixo

Para cada paciente: os batimentos anotados dos 5 primeiros minutos ajustam uma cópia da KAN, e a
avaliação usa só o restante do registro. Os modelos sem calibração são avaliados nos mesmos batimentos.
"memória" = 240 batimentos fixos de pacientes de treino (até 30 por classe), usados junto no ajuste.

As KANs treinadas ficam em resultados_extensao/, então repetir a execução é rápido.
"""
import copy
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torch.nn as nn

from src.extensao.comum import (AAMI, FS, NOMES, PARA_AAMI, Avaliador, avaliacao, grupos, ic, instantes, treino)
from src.models.kan_config import CONFIG_PADRAO, build_kan
from src.models.kan_treino import configurar_determinismo, treinar_kan

SAIDA = "resultados_extensao"
CFG, EPOCAS = {**CONFIG_PADRAO, "nome": "menor (16-8)", "hidden": [16, 8]}, 10   # KAN de referência do TCC
SEMENTES = (0, 1, 2)
MINUTOS, PASSOS, POR_CLASSE = 5, 50, 30
# nome: (taxa de aprendizado, só a última camada?, com memória?)
OPCOES = {
    "última camada": (1e-2, True, False),
    "última camada + memória": (1e-2, True, True),
    "todas as camadas": (1e-3, False, False),
    "todas as camadas + memória": (1e-3, False, True),
}


def obter_kan(arquivo, X, y, semente):
    caminho = os.path.join(SAIDA, arquivo)
    if not os.path.exists(caminho):
        configurar_determinismo()
        m = treinar_kan(torch.tensor(X), torch.tensor(y), CFG, list(NOMES), EPOCAS, seed=semente, imprimir_cada=0)["model"]
        torch.save(m.state_dict(), caminho)
    m = build_kan(X.shape[1], len(NOMES), CFG, seed=semente)
    m.load_state_dict(torch.load(caminho))
    return m.eval()


def calibrar(modelo, X, y, X_mem, y_mem, taxa, so_ultima, memoria):
    m = copy.deepcopy(modelo)
    alvo = m.act_fun[-1] if so_ultima else m
    otim = torch.optim.Adam([p for p in alvo.parameters() if p.requires_grad], taxa)
    X, y, X_mem, y_mem = (torch.tensor(v) for v in (X, y, X_mem, y_mem))
    for _ in range(PASSOS):
        m.zero_grad()
        perda = nn.functional.cross_entropy(m(X), y)
        if memoria:
            perda = perda + nn.functional.cross_entropy(m(X_mem), y_mem)
        perda.backward()
        otim.step()
    return m


def prever(m, X):
    with torch.no_grad():
        return m(torch.tensor(X)).argmax(1).numpy()


def separar(r, T):
    """Verdadeiro nos batimentos dos primeiros 5 minutos, contados do primeiro batimento de cada registro."""
    cal = np.zeros(len(r), bool)
    for q in set(r):
        i = r == q
        cal[i] = T[i] < T[i].min() + MINUTOS * 60 * FS
    return cal


def tarefa(args):
    """Treina (ou lê) uma KAN e calibra uma cópia para cada paciente que ela não viu."""
    conjunto, k, s = args
    torch.set_num_threads(1)
    X, y = treino()
    Xo, yo, r = avaliacao(conjunto)
    cal = separar(r, instantes(conjunto))
    alvo = np.ones(len(r), bool)
    if conjunto == "cvorig":
        g, go = grupos()
        X, y, alvo = X[g != k], y[g != k], go == k
    m = obter_kan(f"kan_{conjunto}_g{k}_s{s}.pt", X, y, s)
    rng = np.random.default_rng(s)
    mem = np.concatenate([rng.choice(np.where(y == c)[0], min(POR_CLASSE, (y == c).sum()), replace=False)
                          for c in np.unique(y)])
    saida = {n: np.full(len(r), -1) for n in ("sem calibração", *OPCOES)}
    for q in sorted(set(r[alvo])):
        c, e = (r == q) & cal, (r == q) & ~cal
        saida["sem calibração"][e] = prever(m, Xo[e])
        for nome, (taxa, ultima, memoria) in OPCOES.items():
            saida[nome][e] = prever(calibrar(m, Xo[c], yo[c], X[mem], y[mem], taxa, ultima, memoria), Xo[e])
    return s, saida


def main():
    conjunto = "test" if "--teste" in sys.argv else "cvorig"
    os.makedirs(SAIDA, exist_ok=True)
    _, yo, r = avaliacao(conjunto)
    cal = separar(r, instantes(conjunto))
    tarefas = [(conjunto, k, s) for s in SEMENTES for k in (range(5) if conjunto == "cvorig" else [0])]
    pred = {n: np.full((len(SEMENTES), len(r)), -1) for n in ("sem calibração", *OPCOES)}
    with ProcessPoolExecutor(min(4, os.cpu_count())) as ex:
        for s, saida in ex.map(tarefa, tarefas):
            for n, p in saida.items():
                pred[n][s] = np.where(p >= 0, p, pred[n][s])
    e = ~cal
    assert all((p[:, e] >= 0).all() for p in pred.values()), "há batimento sem previsão"
    np.savez_compressed(os.path.join(SAIDA, f"previsoes_{conjunto}.npz"), y=yo, r=r, cal=cal,
                        **{n.replace(" ", "_"): p for n, p in pred.items()})
    relatorio(conjunto, yo, r, cal, pred)


def relatorio(conjunto, yo, r, cal, pred):
    e, t = ~cal, PARA_AAMI[yo]
    av = Avaliador(yo[e], r[e])
    print(f"{'DS2 (teste)' if conjunto == 'test' else 'DS1 (validação cruzada)'} | {len(av.pac)} pacientes "
          f"| {av.ok.sum()} batimentos após os 5 minutos | média de {len(SEMENTES)} sementes")
    F = {n: np.mean([av.f1(p[e]) for p in ps], 0) for n, ps in pred.items()}
    print(f"{'':28}{'macro-F1':>9}{'N,S,V':>7}{'N':>6}{'S':>6}{'V':>6}{'F':>6}   ganho em N,S,V [IC95 por paciente]")
    for n, f in F.items():
        print(f"{n:28}{f[0].mean():9.1f}{f[0, :3].mean():7.1f}" + "".join(f"{x:6.1f}" for x in f[0])
              + f"   {ic((f - F['sem calibração'])[:, :3].mean(1))}")
    print("\nSensibilidade (%) após os 5 minutos, conforme a arritmia apareceu ou não na calibração")
    for c in "SV":
        i = AAMI.index(c)
        com = {q for q in av.pac if (t[(r == q) & cal] == i).any()}
        for nome, grupo in (("presente", com), ("ausente", set(av.pac) - com)):
            m = e & (t == i) & np.isin(r, list(grupo))
            if m.any():
                print(f"{c} {nome}: {len(set(r[m]))} pacientes, {m.sum()} batimentos")
                for n, ps in pred.items():
                    print(f"    {n:28}{100 * np.mean(PARA_AAMI[ps[:, m]] == i):5.0f}")


if __name__ == "__main__":
    main()
