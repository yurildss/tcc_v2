# =============================================================================
# src/export/export_all_esp32.py — etapa 7/7 do pipeline
# =============================================================================
# Gera os headers C++ para o ESP32 a partir dos artefatos salvos em disco
# pelas etapas anteriores (não depende de variáveis de notebook):
#
#   firmware/generated_headers/kan_best_state.pt  -> kan_model.h   (+ verificação)
#   firmware/generated_headers/scaler.pkl         -> scaler.h
#   data/processed/split/X_test.npy, y_test.npy   -> dataset.h     (amostras do TESTE)
#   benchmark_resultados/random_forest.pkl        -> rf_model.h    (+ verificação)
#   benchmark_resultados/xgboost.pkl              -> xgboost_model.h (+ verificação)
#
# CNN1D e LSTM: os exportadores originais foram escritos para arquiteturas
# diferentes das definidas hoje em src/models/benchmark.py, então não são
# exportados (ver aviso no log).
#
# Exportadores de RF e XGBoost restaurados da versão original
# (exportar_todos_esp32.py, commit 123a194).
# =============================================================================
import json
import os
import re
import sys

import joblib
import numpy as np
import torch
from sklearn.metrics import accuracy_score

from src.export.export_kan_cpp import export_kan_to_cpp, verify_export
from src.export.generate_dataset_h import generate_dataset_h
from src.export.generate_scaler_h import generate_scaler_h

HEADERS_DIR    = "firmware/generated_headers"
SPLIT_DIR      = "data/processed/split"
BENCH_DIR      = "benchmark_resultados"
KAN_STATE_PATH = os.path.join(HEADERS_DIR, "kan_best_state.pt")
AMOSTRAS_POR_CLASSE = 50          # dataset.h: 8 classes x 50 = 400 amostras


def titulo(txt):
    print("\n" + "=" * 60 + f"\n{txt}\n" + "=" * 60)


def verificar(nome, y_true, y_python, y_espelho):
    acc_py = accuracy_score(y_true, y_python) * 100
    acc_es = accuracy_score(y_true, y_espelho) * 100
    conc   = float(np.mean(np.asarray(y_python) == np.asarray(y_espelho))) * 100
    ok = conc >= 99.0
    print(f"  [{'OK' if ok else 'AVISO'}] {nome}: Python={acc_py:.2f}%  espelho C++={acc_es:.2f}%"
          f"  concordância={conc:.2f}%")
    return ok


# =============================================================================
# RANDOM FOREST (micromlgen — gera if/else exatos)
# =============================================================================
def exportar_random_forest(rf_model, encoder, output_path, X_amostras, y_amostras):
    titulo("Exportando Random Forest via micromlgen")
    from micromlgen import port
    cpp_code = port(rf_model, classname="RFClassifier",
                    classmap={i: c for i, c in enumerate(encoder.classes_)})
    # O micromlgen gera Eloquent::ML::Port::RFClassifier com predict(float*)
    # NÃO estático; o wrapper usa uma instância (o predict não altera x).
    cpp_code += (
        "\n// ── Wrapper predict_from_array ──────────────────────────\n"
        "static Eloquent::ML::Port::RFClassifier _rf_modelo;\n"
        "int predict_from_array(const float* input) {\n"
        "    return _rf_modelo.predict(const_cast<float*>(input));\n"
        "}\n"
    )
    with open(output_path, "w") as f:
        f.write(cpp_code)
    print(f"  Salvo em {output_path} ({os.path.getsize(output_path) / 1024:.1f} KB)")
    # O C++ do micromlgen vota por maioria (cada árvore dá um voto à classe de
    # maior contagem na folha); o scikit-learn faz a MÉDIA das probabilidades
    # das árvores. As duas regras podem discordar: o espelho abaixo reproduz o
    # C++ e mede quantas previsões mudam em relação ao Python.
    y_py = rf_model.predict(X_amostras)
    votos = np.zeros((len(X_amostras), len(rf_model.classes_)), dtype=np.int64)
    for arvore in rf_model.estimators_:
        votos[np.arange(len(X_amostras)), arvore.predict(X_amostras).astype(np.int64)] += 1
    y_es = rf_model.classes_[np.argmax(votos, axis=1)]
    verificar("RandomForest (C++ vota por maioria; Python faz a média)", y_amostras, y_py, y_es)


# =============================================================================
# XGBOOST (árvores convertidas em if/else C++)
# =============================================================================
_LEAF  = re.compile(r"(\d+):leaf=([+-]?\d*\.?\d+(?:e[+-]?\d+)?)")
_SPLIT = re.compile(r"(\d+):\[f(\d+)<([+-]?\d*\.?\d+(?:e[+-]?\d+)?)\]\s+yes=(\d+),no=(\d+)")


def _parse_arvore(tree_str):
    nodes = {}
    for line in tree_str.strip().split("\n"):
        line = line.strip()
        m = _LEAF.match(line)
        if m:
            nodes[int(m.group(1))] = ("leaf", float(m.group(2)))
            continue
        m = _SPLIT.match(line)
        if m:
            nodes[int(m.group(1))] = ("split", int(m.group(2)), float(m.group(3)),
                                      int(m.group(4)), int(m.group(5)))
    return nodes


def _avaliar_arvore(nodes, x):
    nid = 0
    while True:
        n = nodes[nid]
        if n[0] == "leaf":
            return n[1]
        _, feat, thr, yes, no = n
        nid = yes if np.float32(x[feat]) < np.float32(thr) else no


def _base_scores(booster, n_cls):
    """base_score do XGBoost (escalar nas versões antigas, vetor por classe nas novas)."""
    try:
        cfg = json.loads(booster.save_config())
        raw = str(cfg["learner"]["learner_model_param"]["base_score"])
        vals = [float(v) for v in raw.strip("[]").split(",") if v.strip()]
        if len(vals) == 1:
            vals = vals * n_cls
        if len(vals) == n_cls:
            return np.array(vals, dtype=np.float64)
    except Exception as e:
        print(f"  (base_score não lido: {e}; usando 0)")
    return np.zeros(n_cls)


def _cf(v):
    """Literal float de C++: '%.9g' pode sair '3' ou '0', e '3f' não compila."""
    t = f"{v:.9g}"
    if not any(c in t for c in ".eEn"):
        t += ".0"
    return t + "f"


def texto_header_xgboost(booster, n_cls, n_feat, guarda="XGBOOST_MODEL_H", nome="xgboost_model.h"):
    """Texto do header C++ (árvores em if/else) e as árvores lidas, para o
    espelho em Python. Usado pelo export e pelo E3 (src/models/xgb_pequeno.py)."""
    trees  = booster.get_dump(dump_format="text")
    parsed = [_parse_arvore(t) for t in trees]
    base   = _base_scores(booster, n_cls)

    def emitir(nodes, nid=0, ind=4):
        n = nodes.get(nid)
        sp = " " * ind
        if n is None:
            return f"{sp}return 0.0f;\n"
        if n[0] == "leaf":
            return f"{sp}return {_cf(n[1])};\n"
        _, feat, thr, yes, no = n
        return (f"{sp}if (input[{feat}] < {_cf(thr)}) {{\n" + emitir(nodes, yes, ind + 2)
                + f"{sp}}} else {{\n" + emitir(nodes, no, ind + 2) + f"{sp}}}\n")

    L = [f"// {nome} — gerado por src/export/export_all_esp32.py",
         f"#ifndef {guarda}", f"#define {guarda}", "",
         f"#define XGB_N_CLASSES  {n_cls}", f"#define XGB_N_FEATURES {n_feat}", ""]
    for t, nodes in enumerate(parsed):
        L += [f"static float xgb_tree_{t}(const float* input) {{", emitir(nodes).rstrip("\n"), "}", ""]
    base_c = ", ".join(_cf(b) for b in base)
    L += ["int predict_from_array(const float* input) {",
          f"    float scores[{n_cls}] = {{ {base_c} }};"]
    for t in range(len(parsed)):
        L.append(f"    scores[{t % n_cls}] += xgb_tree_{t}(input);")
    L += ["    int best = 0;",
          f"    for (int i = 1; i < {n_cls}; i++) if (scores[i] > scores[best]) best = i;",
          "    return best;   // argmax dos scores = argmax do softmax", "}", "",
          f"#endif // {guarda}", ""]
    return "\n".join(L), parsed, base


def exportar_xgboost(xgb_model, output_path, X_amostras, y_amostras, guarda="XGBOOST_MODEL_H",
                     rotulo="XGBoost"):
    titulo(f"Exportando {rotulo} (árvores em if/else)")
    booster = xgb_model.get_booster()
    n_cls   = int(xgb_model.n_classes_)
    n_feat  = int(xgb_model.n_features_in_)
    texto, parsed, base = texto_header_xgboost(booster, n_cls, n_feat, guarda, os.path.basename(output_path))
    print(f"  {len(parsed)} árvores | {n_cls} classes | {len(parsed) // n_cls} rounds")
    with open(output_path, "w") as f:
        f.write(texto)
    print(f"  Salvo em {output_path} ({os.path.getsize(output_path) / 1024:.1f} KB)")

    # Espelho do C++ em Python: mesma soma de árvores + argmax
    y_py = xgb_model.predict(X_amostras)
    y_es = []
    for x in X_amostras:
        s = base.copy()
        for t, nodes in enumerate(parsed):
            s[t % n_cls] += _avaliar_arvore(nodes, x)
        y_es.append(int(np.argmax(s)))
    verificar(rotulo, y_amostras, y_py, y_es)


# =============================================================================
# EXECUÇÃO
# =============================================================================
def salvar_teste_completo(model, class_names, X_test, y_test):
    """Teste inteiro para rodar no ESP32 pela serial (scripts/teste_serial_esp32.py):
    as features exatamente como o Python usou, rótulos, registros e as previsões
    do Python (KAN e XGBoost) para conferir a fidelidade amostra por amostra.
    Fica fora de data/, que é apagada no fim do run no Kaggle."""
    r_test = np.load(os.path.join(SPLIT_DIR, "r_test.npy")).astype(str)
    with torch.no_grad():
        pred_kan = model(torch.tensor(X_test)).argmax(1).numpy()
    extra = {}
    try:
        extra["pred_xgb"] = joblib.load(os.path.join(BENCH_DIR, "xgboost.pkl")).predict(X_test).astype(np.int16)
    except Exception as e:
        print(f"  AVISO: previsões do XGBoost não salvas ({type(e).__name__}: {e})")
    if os.path.exists(os.path.join(BENCH_DIR, "xgboost_pequeno.pkl")):   # E3
        extra["pred_xgb_pequeno"] = joblib.load(os.path.join(BENCH_DIR, "xgboost_pequeno.pkl")).predict(
            X_test).astype(np.int16)
    caminho = os.path.join(HEADERS_DIR, "teste_completo.npz")
    np.savez_compressed(caminho, X=X_test.astype(np.float32), y=y_test.astype(np.int16), r=r_test,
                        classes=np.array(class_names), pred_kan=pred_kan.astype(np.int16), **extra)
    print(f"  {caminho}: {len(y_test)} batimentos do teste, {X_test.shape[1]} features, "
          f"{os.path.getsize(caminho) / 1e6:.1f} MB (para o teste completo no ESP32 pela serial)")


def main():
    os.makedirs(HEADERS_DIR, exist_ok=True)
    encoder = joblib.load(os.path.join(HEADERS_DIR, "encoder.pkl"))
    scaler  = joblib.load(os.path.join(HEADERS_DIR, "scaler.pkl"))
    class_names = [str(c) for c in encoder.classes_]
    X_test = np.load(os.path.join(SPLIT_DIR, "X_test.npy")).astype(np.float32)
    y_test = np.load(os.path.join(SPLIT_DIR, "y_test.npy")).astype(np.int64)

    titulo("scaler.h e dataset.h")
    generate_scaler_h(scaler, encoder, os.path.join(HEADERS_DIR, "scaler.h"))
    X_ds, y_ds = generate_dataset_h(X_test, y_test, class_names, per_class=AMOSTRAS_POR_CLASSE,
                                    output=os.path.join(HEADERS_DIR, "dataset.h"))

    # ---- KAN (modelo principal do TCC: falha aqui interrompe o pipeline)
    titulo("Exportando KAN (B-splines numéricas, espelho exato do pykan)")
    from src.models.kan_config import build_kan
    model = build_kan(X_test.shape[1], len(class_names))
    model.load_state_dict(torch.load(KAN_STATE_PATH, map_location="cpu"))
    model.eval()
    export_kan_to_cpp(model, output_path=os.path.join(HEADERS_DIR, "kan_model.h"),
                      class_names=class_names, use_progmem=True)
    # Verifica nas MESMAS amostras que vão para o ESP32 (dataset.h)
    verify_export(model, torch.tensor(X_ds), y_ds, n_samples=len(y_ds))

    # ---- Modelos de comparação (falha só gera aviso)
    falhas = []
    for nome, arquivo, fn in [
        ("RandomForest", "random_forest.pkl",
         lambda m: exportar_random_forest(m, encoder, os.path.join(HEADERS_DIR, "rf_model.h"), X_ds, y_ds)),
        ("XGBoost", "xgboost.pkl",
         lambda m: exportar_xgboost(m, os.path.join(HEADERS_DIR, "xgboost_model.h"), X_ds, y_ds)),
        # E3: o XGBoost reduzido ao tamanho da KAN (src/models/xgb_pequeno.py), se existir
        ("XGBoost-pequeno", "xgboost_pequeno.pkl",
         lambda m: exportar_xgboost(m, os.path.join(HEADERS_DIR, "xgboost_pequeno_model.h"), X_ds, y_ds,
                                    guarda="XGBOOST_PEQUENO_MODEL_H", rotulo="XGBoost pequeno (E3)")),
    ]:
        caminho = os.path.join(BENCH_DIR, arquivo)
        if nome == "XGBoost-pequeno" and not os.path.exists(caminho):
            continue
        try:
            fn(joblib.load(caminho))
        except Exception as e:
            falhas.append(nome)
            print(f"  AVISO: {nome} não exportado ({type(e).__name__}: {e})")

    titulo("Teste completo para o ESP32 (pela serial)")
    salvar_teste_completo(model, class_names, X_test, y_test)

    print("\n  AVISO: CNN1D e LSTM não exportados — os exportadores originais foram escritos")
    print("  para arquiteturas diferentes das atuais em src/models/benchmark.py.")

    # ---- Resumo
    titulo("Resumo — tamanho dos headers (flash do ESP32)")
    for nome, arq in [("KAN", "kan_model.h"), ("RandomForest", "rf_model.h"),
                      ("XGBoost", "xgboost_model.h"), ("XGBoost peq.", "xgboost_pequeno_model.h"),
                      ("scaler", "scaler.h"), ("dataset", "dataset.h")]:
        p = os.path.join(HEADERS_DIR, arq)
        if os.path.exists(p):
            kb = os.path.getsize(p) / 1024
            print(f"  {nome:<13} {kb:>9.1f} KB (texto do .h)")
        else:
            print(f"  {nome:<13} {'não gerado':>12}")
    print(f"\nHeaders em {HEADERS_DIR}/ — copie para a pasta do sketch do ESP32.")
    if falhas:
        print(f"Modelos com falha na exportação: {falhas}")


if __name__ == "__main__":
    sys.exit(main())
