#!/usr/bin/env python3
# =============================================================================
# scripts/verificar_esp32.py — fidelidade ESP32 x Python, amostra por amostra
# =============================================================================
# Lê a saída serial do firmware/medicao_esp32 (linhas "P,amostra,rótulo,
# previsão" e a linha RESUMO) e recalcula no PC, a partir dos MESMOS headers
# que foram gravados no ESP32, a previsão de referência de cada amostra:
#
#   KAN     : forward pass das B-splines em NumPy (float64), lendo os pesos do
#             kan_model.h. É o mesmo espelho que o export confere contra o
#             PyTorch (concordância de 100% no log do pipeline).
#   XGBoost : as árvores do xgboost_model.h, com comparações e soma em
#             float32 como no C++ (o export confere o espelho contra o
#             xgboost.predict). Mostra também quantas amostras mudariam com a
#             soma em float64.
#   RF/base : sem referência por amostra; só a acurácia. (O C++ do
#             micromlgen vota por maioria e o scikit-learn faz a média das
#             probabilidades: o export mede essa diferença no log.)
#
# Uso:
#   python3 scripts/verificar_esp32.py --log saida_kan.txt --headers firmware/medicao_esp32
#   python3 scripts/verificar_esp32.py --corrigir firmware/medicao_esp32
#       corrige, nos headers gerados antes de 2/12/2026, o wrapper do
#       rf_model.h e literais como "3f" no xgboost_model.h (que não compilam).
# Só precisa de NumPy.
# =============================================================================
import argparse
import os
import re
import sys

import numpy as np

FLOAT = r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?"


# ----------------------------------------------------------------------------
# dataset.h
# ----------------------------------------------------------------------------
def ler_dataset(caminho):
    txt = open(caminho, encoding="utf-8").read()
    n_feat = int(re.search(r"#define NUM_FEATURES\s+(\d+)", txt).group(1))
    n_amostras = int(re.search(r"#define NUM_SAMPLES\s+(\d+)", txt).group(1))
    classes = re.findall(r'^\s*"([^"]*)",\s*$', txt.split("CLASS_NAMES_DS")[1].split("};")[0], re.M)
    linhas = re.findall(r"/\*\s*\[\s*(\d+)\]\s*cls=(\d+)\s*\*/\s*\{([^}]*)\}", txt)
    X = np.array([[float(v.strip().rstrip("f")) for v in corpo.split(",") if v.strip()] for _, _, corpo in linhas],
                 dtype=np.float32)
    bloco = txt.split("labels[NUM_SAMPLES]")[1].split("};")[0].split("{", 1)[1]
    y = np.array([int(v) for v in re.findall(r"-?\d+", bloco)], dtype=np.int64)
    assert X.shape == (n_amostras, n_feat) and len(y) == n_amostras, "dataset.h com formato inesperado"
    return X, y, classes


# ----------------------------------------------------------------------------
# KAN: lê os arrays do kan_model.h e refaz o forward pass
# ----------------------------------------------------------------------------
def ler_kan(caminho):
    txt = open(caminho, encoding="utf-8").read()
    k = int(re.search(r"#define KAN_K\s+(\d+)", txt).group(1))
    camadas = {}
    for m in re.finditer(r"const float (?:PROGMEM )?L(\d+)_([A-Z_]+)((?:\[\d+\])+) = \{", txt):
        l, nome, dims = int(m.group(1)), m.group(2), [int(d) for d in re.findall(r"\d+", m.group(3))]
        fim = txt.index("};", m.end())
        corpo = re.sub(r"/\*.*?\*/", " ", txt[m.end():fim])
        vals = np.array([float(v) for v in re.findall(FLOAT + r"(?=f)", corpo)], dtype=np.float64)
        assert vals.size == int(np.prod(dims)), f"L{l}_{nome}: {vals.size} valores, esperado {dims}"
        camadas.setdefault(l, {})[nome] = vals.reshape(dims)
    return k, [camadas[l] for l in sorted(camadas)]


def _bases(x, g, k):
    """Bases B-spline como o pykan (Cox–de Boor no grid estendido, sem clamp)."""
    n = len(g)
    N = np.array([1.0 if g[i] <= x < g[i + 1] else 0.0 for i in range(n - 1)])
    for p in range(1, k + 1):
        novo = np.zeros(n - 1 - p)
        for i in range(n - 1 - p):
            d1, d2 = g[i + p] - g[i], g[i + p + 1] - g[i + 1]
            t1 = (x - g[i]) / d1 * N[i] if d1 != 0 else 0.0
            t2 = (g[i + p + 1] - x) / d2 * N[i + 1] if d2 != 0 else 0.0
            novo[i] = t1 + t2
        N = novo
    return N


def prever_kan(modelo, x):
    k, camadas = modelo
    a = x.astype(np.float64)
    for c in camadas:
        b = c["BIAS"].copy()
        for i in range(c["GRID"].shape[0]):
            sp = c["COEF"][i] @ _bases(a[i], c["GRID"][i], k)
            b += c["MASK"][i] * (c["SCALE_BASE"][i] * (a[i] / (1.0 + np.exp(-a[i]))) + c["SCALE_SP"][i] * sp)
        a = b
    return int(np.argmax(a))


# ----------------------------------------------------------------------------
# XGBoost: lê as árvores em if/else do xgboost_model.h
# ----------------------------------------------------------------------------
_IF = re.compile(r"if \(input\[(\d+)\] < (" + FLOAT + r")f\) \{")
_RET = re.compile(r"return (" + FLOAT + r")f;")


def _arvore(linhas, i):
    s = linhas[i].strip()
    m = _RET.fullmatch(s)
    if m:
        return ("folha", float(m.group(1))), i + 1
    m = _IF.fullmatch(s)
    assert m, f"linha inesperada no xgboost_model.h: {s!r}"
    sim, i = _arvore(linhas, i + 1)
    assert linhas[i].strip() == "} else {", f"esperado '}} else {{': {linhas[i]!r}"
    nao, i = _arvore(linhas, i + 1)
    assert linhas[i].strip() == "}", f"esperado '}}': {linhas[i]!r}"
    return ("no", int(m.group(1)), np.float32(float(m.group(2))), sim, nao), i + 1


def ler_xgboost(caminho):
    linhas = open(caminho, encoding="utf-8").read().split("\n")
    arvores, classe_de = {}, {}
    for i, s in enumerate(linhas):
        m = re.match(r"static float xgb_tree_(\d+)\(const float\* input\) \{", s.strip())
        if m:
            arvores[int(m.group(1))] = _arvore(linhas, i + 1)[0]
        m = re.match(r"scores\[(\d+)\] \+= xgb_tree_(\d+)\(input\);", s.strip())
        if m:
            classe_de[int(m.group(2))] = int(m.group(1))
    base = re.search(r"float scores\[\d+\] = \{([^}]*)\};", "\n".join(linhas)).group(1)
    base = np.array([float(v.strip().rstrip("f")) for v in base.split(",")], dtype=np.float64)
    return base, [(classe_de[t], arvores[t]) for t in sorted(arvores)]


def prever_xgboost(modelo, x, tipo=np.float32):
    """tipo=float32 reproduz o C++ (scores em float, somados na ordem das
    árvores); tipo=float64 mostra o que muda se a soma fosse em dupla precisão."""
    base, arvores = modelo
    s = base.astype(tipo)
    for classe, n in arvores:
        while n[0] == "no":
            n = n[3] if np.float32(x[n[1]]) < n[2] else n[4]
        s[classe] = tipo(s[classe] + tipo(n[1]))
    best = 0
    for i in range(1, len(s)):        # argmax como no C++ (o primeiro maior)
        if s[i] > s[best]:
            best = i
    return best


# ----------------------------------------------------------------------------
# Correção de headers antigos
# ----------------------------------------------------------------------------
def corrigir(pasta):
    xgb = os.path.join(pasta, "xgboost_model.h")
    if os.path.exists(xgb):
        txt = open(xgb, encoding="utf-8").read()
        novo, n = re.subn(r"(?<![\w.+-])(-?\d+)f(?=[;),\s])", r"\1.0f", txt)
        if n:
            open(xgb, "w", encoding="utf-8").write(novo)
        print(f"xgboost_model.h: {n} literal(is) inteiro(s) corrigido(s) (ex.: 3f -> 3.0f)")
    rf = os.path.join(pasta, "rf_model.h")
    if os.path.exists(rf):
        txt = open(rf, encoding="utf-8").read()
        velho = "    return RFClassifier::predict(input);\n"
        if velho in txt:
            txt = txt.replace("int predict_from_array(const float* input) {\n" + velho,
                              "static Eloquent::ML::Port::RFClassifier _rf_modelo;\n"
                              "int predict_from_array(const float* input) {\n"
                              "    return _rf_modelo.predict(const_cast<float*>(input));\n")
            open(rf, "w", encoding="utf-8").write(txt)
            print("rf_model.h: wrapper predict_from_array corrigido")
        else:
            print("rf_model.h: wrapper já está correto")


# ----------------------------------------------------------------------------
def ler_log(caminho):
    texto = open(caminho, encoding="utf-8", errors="replace").read()
    modelo = re.search(r"MODELO:\s*(\S+)", texto)
    prev = {int(a): (int(r), int(p)) for a, r, p in re.findall(r"^P,(\d+),(-?\d+),(-?\d+)\s*$", texto, re.M)}
    resumo = re.search(r"^RESUMO,.*$", texto, re.M)
    return (modelo.group(1) if modelo else None), prev, (resumo.group(0) if resumo else None)


def main():
    ap = argparse.ArgumentParser(description="Fidelidade ESP32 x Python, amostra por amostra")
    ap.add_argument("--log", help="saída serial do ESP32 salva em um arquivo de texto")
    ap.add_argument("--headers", default=os.path.join("firmware", "medicao_esp32"),
                    help="pasta com dataset.h e o header do modelo (padrão: firmware/medicao_esp32)")
    ap.add_argument("--corrigir", metavar="PASTA", help="corrige rf_model.h e xgboost_model.h nessa pasta")
    a = ap.parse_args()
    if a.corrigir:
        corrigir(a.corrigir)
        return 0
    if not a.log:
        ap.error("informe --log (ou --corrigir)")

    nome, prev, resumo = ler_log(a.log)
    X, y, classes = ler_dataset(os.path.join(a.headers, "dataset.h"))
    print(f"Log: {a.log} | modelo: {nome} | {len(prev)} previsões | dataset.h: {len(y)} amostras")
    if len(prev) != len(y):
        print(f"AVISO: o log tem {len(prev)} previsões e o dataset.h {len(y)} amostras "
              "(log cortado ou dataset.h de outro run?)")
    idx = sorted(i for i in prev if i < len(y))
    esp = np.array([prev[i][1] for i in idx])
    rot_log = np.array([prev[i][0] for i in idx])
    if not np.array_equal(rot_log, y[idx]):
        print("AVISO: os rótulos do log não batem com o dataset.h — headers de outro run?")
    acc_esp = 100.0 * np.mean(esp == y[idx])
    print(f"Acurácia no ESP32: {acc_esp:.2f}%")

    if nome == "KAN":
        modelo, prever = ler_kan(os.path.join(a.headers, "kan_model.h")), prever_kan
    elif nome == "XGBoost":
        modelo, prever = ler_xgboost(os.path.join(a.headers, "xgboost_model.h")), prever_xgboost
    elif nome == "XGBoost-pequeno":   # E3
        modelo, prever = ler_xgboost(os.path.join(a.headers, "xgboost_pequeno_model.h")), prever_xgboost
    else:
        print("Sem referência por amostra para este modelo (só a acurácia).")
        if resumo:
            print(resumo)
        return 0

    ref = np.array([prever(modelo, X[i]) for i in idx])
    acc_ref = 100.0 * np.mean(ref == y[idx])
    conc = 100.0 * np.mean(ref == esp)
    print(f"Acurácia da referência no PC (Python): {acc_ref:.2f}%")
    if nome in ("XGBoost", "XGBoost-pequeno"):
        ref64 = np.array([prever_xgboost(modelo, X[i], np.float64) for i in idx])
        print(f"  (com a soma das árvores em float64: {100.0 * np.mean(ref64 == y[idx]):.2f}%; "
              f"{int(np.sum(ref64 != ref))} amostra(s) mudam só pela precisão da soma)")
    print(f"Concordância ESP32 x Python, amostra por amostra: {conc:.2f}% "
          f"({int(np.sum(ref == esp))} de {len(idx)})")
    for j in np.flatnonzero(ref != esp)[:20]:
        i = idx[j]
        print(f"  amostra {i}: rótulo {classes[y[i]]}, Python {classes[ref[j]]}, ESP32 {classes[esp[j]]}")
    if resumo:
        print(resumo)
    return 0 if conc == 100.0 else 1


if __name__ == "__main__":
    sys.exit(main())
