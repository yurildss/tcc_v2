# =============================================================================
# src/analysis/e2_simbolico.py — E2 do plano do orientador
# =============================================================================
# A versão 1 do trabalho exportou o KAN com model.auto_symbolic() (e prune())
# e, no ESP32, a acurácia caiu para ~17%. Naquela versão as features também
# eram recalculadas na placa (wavelet e FFT), então a queda tinha duas causas
# possíveis misturadas. Aqui só a conversão simbólica muda: a KAN final da
# correcoes-consolidadas (16-8, 10 épocas), as MESMAS 66 features do teste,
# tudo no computador. Nada vai para a placa.
#
# Variantes (todas sem retreinar depois da conversão, como na v1):
#   numérica             a KAN como está (deve dar 90,7 / 66,9)
#   simbólica            auto_symbolic() do pykan com a biblioteca padrão
#   podada               prune() do pykan, ainda numérica
#   podada + simbólica   prune() e depois auto_symbolic()
# A conversão copia a lógica de MultKAN.auto_symbolic (r2_threshold = 0,
# weight_simple = 0,8, a e b em [-10, 10]), só guardando o R² de cada aresta.
# As ativações usadas no ajuste vêm de E2_AMOSTRA batimentos de treino
# sorteados (padrão 500; o pykan ajusta numa grade de 101 x 101 por amostra, e
# cada aresta testa as 29 funções da biblioteca, ~2 s por aresta).
# A escolha da função de cada aresta só depende das ativações guardadas (o
# pykan não refaz o forward entre uma aresta e outra), então ela roda em
# E2_PROCESSOS processos (spawn, 1 thread cada) e o resultado é o mesmo do
# laço do pykan; depois cada aresta é fixada no processo principal.
#
# Medidas no teste (AAMI sem marcapasso, a principal do TCC; e 8 classes):
# acurácia, macro-F1, Se/+P de S, V e F, concordância com as previsões da KAN
# numérica e quantos batimentos dão logit não finito (NaN ou infinito, que as
# funções como sqrt, log e 1/x podem gerar fora da faixa do ajuste).
# =============================================================================
import collections
import copy
import multiprocessing as mp
import os
import time

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score

from src.analysis.aami import avaliar_aami
from src.models.kan_config import build_kan, carregar_config
from src.models.kan_treino import configurar_determinismo

SPLIT_DIR = os.environ.get("SPLIT_DIR", "data/processed/split")
HEADERS = "firmware/generated_headers"
STATE = os.path.join(HEADERS, "kan_best_state.pt")
SAIDA = "benchmark_resultados"
N_AMOSTRA = int(os.environ.get("E2_AMOSTRA", 500))
N_PROC = int(os.environ.get("E2_PROCESSOS", min(4, os.cpu_count() or 1)))


def preparar(model, X):
    """Liga o ramo simbólico e guarda as ativações de X (o pykan ajusta nelas)."""
    model.symbolic_enabled = True
    model.save_act = True
    model.auto_save = False
    model.eval()
    with torch.no_grad():
        model(X)


_M = None


def montar(n_in, n_out, cfg, X_amostra, podada):
    """A KAN final (e, se podada, o mesmo prune() do processo principal).
    O modelo do pykan guarda funções lambda e não passa por pickle, então
    cada processo o monta de novo a partir do kan_best_state.pt."""
    m = build_kan(n_in, n_out, cfg)
    m.load_state_dict(torch.load(STATE, map_location="cpu"))
    m.eval()
    if podada:
        preparar(m, X_amostra)
        m = m.prune()
    return m


def _iniciar(n_in, n_out, cfg, x_np, podada):
    global _M
    torch.set_num_threads(1)
    X = torch.tensor(x_np, dtype=torch.float32)
    _M = montar(n_in, n_out, cfg, X, podada)
    preparar(_M, X)


def _sugerir(lista):
    return [(l, i, j) + tuple(_M.suggest_symbolic(l, i, j, verbose=False)[::2]) for (l, i, j) in lista]


def converter(model, X_amostra, nome, montagem):
    """Mesma lógica de MultKAN.auto_symbolic(), guardando nome e R² por aresta."""
    preparar(model, X_amostra)
    t0 = time.time()
    pendentes = [(l, i, j) for l in range(len(model.width_in) - 1) for i in range(model.width_in[l])
                 for j in range(model.width_out[l + 1])
                 if model.act_fun[l].mask[i][j] != 0.]
    blocos = [pendentes[k::N_PROC * 8] for k in range(N_PROC * 8)]
    with mp.get_context("spawn").Pool(N_PROC, initializer=_iniciar, initargs=montagem) as pool:
        sugestao = {(l, i, j): (fn, r2) for bloco in pool.map(_sugerir, blocos) for (l, i, j, fn, r2) in bloco}
    print(f"   [{nome}] {len(pendentes)} arestas sugeridas em {N_PROC} processos "
          f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    arestas = []
    for l in range(len(model.width_in) - 1):
        for i in range(model.width_in[l]):
            for j in range(model.width_out[l + 1]):
                if model.symbolic_fun[l].mask[j, i] > 0. and model.act_fun[l].mask[i][j] == 0.:
                    continue
                if model.symbolic_fun[l].mask[j, i] == 0. and model.act_fun[l].mask[i][j] == 0.:
                    model.fix_symbolic(l, i, j, '0', verbose=False, log_history=False)
                    arestas.append((l, i, j, '0 (podada)', np.nan))
                    continue
                fn, r2 = sugestao[(l, i, j)]
                if r2 >= 0.0:
                    model.fix_symbolic(l, i, j, fn, verbose=False, log_history=False)
                    arestas.append((l, i, j, fn, float(r2)))
                else:
                    arestas.append((l, i, j, f'(numérica, r2<0: {fn})', float(r2)))
    print(f"   [{nome}] arestas fixadas ({(time.time() - t0) / 60:.1f} min)", flush=True)
    return arestas


def prever(model, X):
    model.save_act = False
    model.eval()
    with torch.no_grad():
        out = model(X).numpy().astype(np.float64)
    finito = np.isfinite(out)
    nao_finitos = int((~finito.all(axis=1)).sum())
    pred = np.where(finito, out, -np.inf).argmax(axis=1)   # linha toda não finita -> classe 0
    return pred, nao_finitos


def main():
    configurar_determinismo()
    os.makedirs(SAIDA, exist_ok=True)
    nomes = np.array(joblib.load(f"{HEADERS}/encoder.pkl").classes_).astype(str)
    cfg = carregar_config()
    X_tr = np.load(os.path.join(SPLIT_DIR, "X_train.npy"))
    X_te = torch.tensor(np.load(os.path.join(SPLIT_DIR, "X_test.npy")), dtype=torch.float32)
    y_te = np.load(os.path.join(SPLIT_DIR, "y_test.npy"))
    r_te = np.load(os.path.join(SPLIT_DIR, "r_test.npy"))
    rng = np.random.default_rng(0)
    X_am = torch.tensor(X_tr[rng.choice(len(X_tr), min(N_AMOSTRA, len(X_tr)), replace=False)],
                        dtype=torch.float32)

    x_am_np = X_am.numpy()
    base = montar(X_tr.shape[1], len(nomes), cfg, X_am, podada=False)
    print(f"E2 — KAN '{cfg.get('nome')}' {cfg['hidden']} ({cfg['epocas']} épocas) | {X_tr.shape[1]} entradas | "
          f"ajuste simbólico em {len(X_am)} batimentos de treino | teste: {len(y_te)} batimentos", flush=True)

    pred_num, _ = prever(copy.deepcopy(base), X_te)
    variantes = {"numérica": (pred_num, 0, None)}

    m = copy.deepcopy(base)
    t0 = time.time()
    arestas = converter(m, X_am, "simbólica", (X_tr.shape[1], len(nomes), cfg, x_am_np, False))
    pred, nf = prever(m, X_te)
    variantes["simbólica"] = (pred, nf, arestas)
    print(f"   simbólica: {(time.time() - t0) / 60:.1f} min", flush=True)

    t0 = time.time()
    try:
        p = montar(X_tr.shape[1], len(nomes), cfg, X_am, podada=True)
        n_arestas = sum(int(p.act_fun[l].mask.sum().item()) for l in range(len(p.width_in) - 1))
        print(f"   prune(): larguras {[int(w) for w in p.width_in]}, {n_arestas} arestas vivas "
              f"(antes: {sum(int(base.act_fun[l].mask.sum().item()) for l in range(len(base.width_in) - 1))})",
              flush=True)
        pred, nf = prever(p, X_te)   # o modelo podado do pykan não aceita deepcopy
        variantes["podada"] = (pred, nf, None)
        arestas_p = converter(p, X_am, "podada + simbólica", (X_tr.shape[1], len(nomes), cfg, x_am_np, True))
        pred, nf = prever(p, X_te)
        variantes["podada + simbólica"] = (pred, nf, arestas_p)
        print(f"   podada + simbólica: {(time.time() - t0) / 60:.1f} min", flush=True)
    except Exception as e:  # noqa: BLE001 — o prune é só complemento; a simbólica já foi medida
        print(f"   [aviso] prune() falhou ({type(e).__name__}: {e}); variantes podadas fora")

    linhas = []
    print("\n" + "=" * 118)
    print("E2 — CONVERSÃO SIMBÓLICA DA KAN FINAL, NO COMPUTADOR (mesmas 66 features; sem retreino)")
    print("=" * 118)
    print(f"{'variante':<22}{'Acc':>7}{'F1-mac':>8}" + "".join(f"{'Se ' + c:>7}{'+P ' + c:>7}" for c in "SVF")
          + f"{'Acc 8':>7}{'F1 8':>7}{'concord.':>10}{'não finitos':>13}")
    for nome, (pred, nf, _) in variantes.items():
        r = avaliar_aami(nomes[y_te], nomes[pred], r_te)["sem_marcapasso"]
        acc8, f18 = accuracy_score(y_te, pred) * 100, f1_score(y_te, pred, average="macro") * 100
        conc = float(np.mean(pred == pred_num) * 100)
        print(f"{nome:<22}{r['acc']:>7.1f}{r['macro_f1']:>8.1f}"
              + "".join(f"{r['classes'][c]['Se']:>7.1f}{r['classes'][c]['+P']:>7.1f}" for c in "SVF")
              + f"{acc8:>7.1f}{f18:>7.1f}{conc:>9.1f}%{nf:>13d}")
        linhas.append({"variante": nome, "acc_aami_sem_mp": r["acc"], "macro_f1_aami_sem_mp": r["macro_f1"],
                       **{f"{k}_{c}": r["classes"][c][k] for c in "NSVF" for k in ("Se", "+P", "F1")},
                       "acc_8": acc8, "macro_f1_8": f18, "concordancia_numerica": conc, "nao_finitos": nf})
    print("(AAMI sem marcapasso; 'Acc 8' e 'F1 8' = 8 classes; concordância = previsões iguais às da KAN numérica)")

    for nome, (_, _, ar) in variantes.items():
        if not ar:
            continue
        r2 = np.array([a[4] for a in ar if np.isfinite(a[4])])
        cont = collections.Counter(a[3] for a in ar)
        print(f"\n[{nome}] {len(ar)} arestas | R² mediana {np.median(r2):.3f}, p10 {np.percentile(r2, 10):.3f}, "
              f"mínimo {r2.min():.3f} | R² < 0,9: {np.mean(r2 < 0.9) * 100:.1f}% | R² < 0,5: {np.mean(r2 < 0.5) * 100:.1f}%")
        for l in sorted({a[0] for a in ar}):
            r2l = np.array([a[4] for a in ar if a[0] == l and np.isfinite(a[4])])
            if len(r2l):
                print(f"   camada {l}: {len(r2l)} arestas, R² mediana {np.median(r2l):.3f}, < 0,9: {np.mean(r2l < 0.9) * 100:.1f}%")
        print("   funções: " + ", ".join(f"{k} {v}" for k, v in cont.most_common(12)))
        pd.DataFrame(ar, columns=["camada", "entrada", "saida", "funcao", "r2"]).to_csv(
            os.path.join(SAIDA, f"e2_arestas_{nome.replace(' + ', '_').replace(' ', '_')}.csv"), index=False)

    pd.DataFrame(linhas).round(3).to_csv(os.path.join(SAIDA, "e2_simbolico.csv"), index=False)
    print(f"\nTabelas em {SAIDA}/e2_simbolico.csv e {SAIDA}/e2_arestas_*.csv")


if __name__ == "__main__":
    main()
