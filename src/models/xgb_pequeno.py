# =============================================================================
# src/models/xgb_pequeno.py — E3 do plano do orientador
# =============================================================================
# O XGBoost do benchmark (100 rounds, profundidade 5, 800 árvores) ocupa
# 362,6 KB de flash no ESP32 (sketch - base, medido na placa); a KAN ocupa
# 59,6 KB. Aqui o XGBoost é reduzido para caber no orçamento da KAN e escolhido
# pela MESMA validação cruzada por paciente da fase 1 da KAN (5 grupos de
# src/features/huang.grupos_de_pacientes, avaliação nos originais do MIT-BIH
# que estão no X_train, AAMI sem marcapasso, macro-F1 de N, S, V e F). O teste
# não entra na escolha.
#
# Grade: profundidade em PROFUNDIDADES e nº de rounds em ROUNDS (mesmos
# hiperparâmetros do benchmark no resto: tree_method hist, taxa padrão). Cada
# profundidade é treinada uma vez por grupo com 100 rounds; os rounds menores
# saem de iteration_range (o boosting é sequencial e determinístico, então é o
# mesmo que treinar com menos rounds).
#
# Tamanho: o header de cada candidata (o mesmo gerador do export) é compilado
# com g++ -Os neste computador, e a flash no ESP32 é estimada pela proporção:
#     flash_est = 362,6 KB x tamanho_x86(candidata) / tamanho_x86(XGBoost do benchmark)
# O tamanho real só sai na placa (firmware/medicao_esp32, MODELO 4).
#
# Regra (escrita antes do run, EXPERIMENTO.md): entre as candidatas com
# flash_est <= 59,6 KB, a de maior macro-F1 na validação cruzada; entre as que
# ficam a até TOLERANCIA ponto dela, a de menor flash_est. A escolhida é
# treinada nos 24 pacientes e salva em benchmark_resultados/xgboost_pequeno.pkl
# (o export gera xgboost_pequeno_model.h e põe as previsões no
# teste_completo.npz). O teste é só registro.
# =============================================================================
import os
import subprocess
import tempfile
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from xgboost import XGBClassifier

from src.analysis.aami import avaliar_aami
from src.export.export_all_esp32 import texto_header_xgboost
from src.features.huang import grupos_de_pacientes

SPLIT_DIR = os.environ.get("SPLIT_DIR", "data/processed/split")
HEADERS = "firmware/generated_headers"
BENCH = "benchmark_resultados"
N_GRUPOS = 5
PROFUNDIDADES = [2, 3, 4, 5, 6]
ROUNDS = [5, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100]
MAX_ROUNDS = max(ROUNDS)
FLASH_XGB_REF_KB = 362.6     # XGBoost do benchmark na placa (sketch - base), correcoes-consolidadas
FLASH_KAN_KB = 59.6          # KAN na placa, idem: o orçamento
TOLERANCIA = 0.5
COMPILAR_ATE = 2.0           # só compila candidatas com estimativa por nós até 2x o orçamento


def xgb(d, n):
    return XGBClassifier(n_estimators=n, max_depth=d, tree_method="hist", device="cpu", n_jobs=os.cpu_count())


def tamanho_x86(booster, n_cls, n_feat, pasta, nome):
    """Bytes de código + constantes do header compilado com g++ -Os (x86)."""
    texto, parsed, _ = texto_header_xgboost(booster, n_cls, n_feat, "XGB_E3_H", "e3.h")
    h = os.path.join(pasta, f"{nome}.h")
    cpp = os.path.join(pasta, f"{nome}.cpp")
    obj = os.path.join(pasta, f"{nome}.o")
    with open(h, "w") as f:
        f.write(texto)
    with open(cpp, "w") as f:
        f.write(f'#include "{nome}.h"\n')
    subprocess.run(["g++", "-Os", "-c", cpp, "-o", obj], check=True)
    saida = subprocess.run(["size", obj], check=True, capture_output=True, text=True).stdout
    text, data = saida.splitlines()[1].split()[:2]
    nos = sum(len(p) for p in parsed)
    return int(text) + int(data), nos, len(parsed)


def main():
    t_ini = time.time()
    nomes = np.array(joblib.load(f"{HEADERS}/encoder.pkl").classes_).astype(str)
    C = len(nomes)
    X = np.load(os.path.join(SPLIT_DIR, "X_train.npy"))
    y = np.load(os.path.join(SPLIT_DIR, "y_train.npy"))
    r = np.load(os.path.join(SPLIT_DIR, "r_train.npy"))
    grupo, g, orig, pac, lr = grupos_de_pacientes(nomes[y], r, N_GRUPOS)
    mitbih = np.array([p.isdigit() and int(p) < 300 for p in pac])
    idx = np.where(orig & mitbih)[0]
    print(f"E3 — XGBoost do tamanho da KAN | validação cruzada: {N_GRUPOS} grupos de pacientes, "
          f"{len(idx)} originais avaliados | profundidades {PROFUNDIDADES} x rounds {ROUNDS}", flush=True)

    # ---- validação cruzada (uma árvore de 100 rounds por profundidade e grupo)
    P = {(d, n): np.zeros((len(X), C), dtype=np.float32) for d in PROFUNDIDADES for n in ROUNDS}
    for d in PROFUNDIDADES:
        t0 = time.time()
        for k in range(N_GRUPOS):
            tr, te = g != k, np.intersect1d(np.where(g == k)[0], idx)
            presentes = np.unique(y[tr])
            mapa = {c: i for i, c in enumerate(presentes)}
            m = xgb(d, MAX_ROUNDS).fit(X[tr], np.array([mapa[c] for c in y[tr]]))
            for n in ROUNDS:
                P[(d, n)][np.ix_(te, presentes)] = m.predict_proba(X[te], iteration_range=(0, n))
        print(f"   profundidade {d}: {N_GRUPOS} grupos em {(time.time() - t0) / 60:.1f} min", flush=True)

    # ---- tamanho: modelos nos 24 pacientes, compilados com g++ -Os
    n_feat = X.shape[1]
    linhas = []
    with tempfile.TemporaryDirectory() as pasta:
        ref = joblib.load(os.path.join(BENCH, "xgboost.pkl"))   # o XGBoost do benchmark (100 x 5)
        b_ref, nos_ref, arv_ref = tamanho_x86(ref.get_booster(), C, n_feat, pasta, "ref")
        print(f"   referência (benchmark, 100 rounds, prof. 5): {arv_ref} árvores, {nos_ref} nós, "
              f"{b_ref / 1024:.1f} KB em x86 -Os -> {FLASH_XGB_REF_KB} KB medidos na placa", flush=True)
        for d in PROFUNDIDADES:
            completo = xgb(d, MAX_ROUNDS).fit(X, y).get_booster()
            for n in ROUNDS:
                bst = completo[:n]
                nos = sum(len(t.strip().split("\n")) for t in bst.get_dump(dump_format="text"))
                est_nos = FLASH_XGB_REF_KB * nos / nos_ref
                cv = avaliar_aami(nomes[y[idx]], nomes[P[(d, n)][idx].argmax(1)], r[idx])["sem_marcapasso"]
                lin = {"profundidade": d, "rounds": n, "arvores": n * C, "nos": nos,
                       "flash_est_nos_kb": est_nos, "macro_f1_cv": cv["macro_f1"], "acc_cv": cv["acc"],
                       **{f"{k}_{c}": cv["classes"][c][k] for c in "SVF" for k in ("Se", "+P")}}
                if est_nos <= COMPILAR_ATE * FLASH_KAN_KB:
                    b, _, _ = tamanho_x86(bst, C, n_feat, pasta, f"d{d}_n{n}")
                    lin["x86_kb"] = b / 1024
                    lin["flash_est_kb"] = FLASH_XGB_REF_KB * b / b_ref
                else:
                    lin["x86_kb"] = lin["flash_est_kb"] = np.nan
                linhas.append(lin)
    tab = pd.DataFrame(linhas)

    print("\n" + "=" * 112)
    print(f"E3 — GRADE (validação cruzada por paciente, AAMI sem marcapasso; flash estimada pelo g++ -Os; "
          f"orçamento {FLASH_KAN_KB} KB)")
    print("=" * 112)
    print(f"{'prof.':>6}{'rounds':>7}{'árvores':>8}{'nós':>8}{'flash est.':>11}{'F1 CV':>8}{'Se S':>7}{'+P S':>7}"
          f"{'Se V':>7}{'+P V':>7}{'Se F':>7}{'+P F':>7}  cabe?")
    for _, l in tab.iterrows():
        fl = "—" if np.isnan(l["flash_est_kb"]) else f"{l['flash_est_kb']:.1f} KB"
        cabe = "sim" if l["flash_est_kb"] <= FLASH_KAN_KB else ""
        print(f"{int(l['profundidade']):>6}{int(l['rounds']):>7}{int(l['arvores']):>8}{int(l['nos']):>8}{fl:>11}"
              f"{l['macro_f1_cv']:>7.1f}%{l['Se_S']:>7.1f}{l['+P_S']:>7.1f}{l['Se_V']:>7.1f}{l['+P_V']:>7.1f}"
              f"{l['Se_F']:>7.1f}{l['+P_F']:>7.1f}  {cabe}")
    ref_cv = tab[(tab.profundidade == 5) & (tab.rounds == 100)].iloc[0]
    print(f"XGBoost do benchmark (prof. 5, 100 rounds) na mesma validação cruzada: {ref_cv['macro_f1_cv']:.1f}%")

    # ---- regra
    cabem = tab[tab.flash_est_kb <= FLASH_KAN_KB]
    if cabem.empty:
        raise SystemExit("E3: nenhuma candidata cabe no orçamento; nada escolhido")
    melhor = cabem.macro_f1_cv.max()
    perto = cabem[cabem.macro_f1_cv >= melhor - TOLERANCIA].sort_values(["flash_est_kb", "macro_f1_cv"],
                                                                        ascending=[True, False])
    esc = perto.iloc[0]
    d, n = int(esc.profundidade), int(esc.rounds)
    print(f"\nEscolhida: profundidade {d}, {n} rounds ({n * C} árvores) | flash estimada {esc.flash_est_kb:.1f} KB "
          f"| macro-F1 na validação cruzada {esc.macro_f1_cv:.1f}% (a melhor que cabe: {melhor:.1f}%; "
          f"tolerância {TOLERANCIA})")

    # ---- treino nos 24 pacientes e teste (só registro)
    modelo = xgb(d, n).fit(X, y)
    os.makedirs(BENCH, exist_ok=True)
    joblib.dump(modelo, os.path.join(BENCH, "xgboost_pequeno.pkl"))
    X_te = np.load(os.path.join(SPLIT_DIR, "X_test.npy"))
    y_te = np.load(os.path.join(SPLIT_DIR, "y_test.npy"))
    r_te = np.load(os.path.join(SPLIT_DIR, "r_test.npy"))
    print("\nTeste (só registro), AAMI sem marcapasso | AAMI com todos os registros | 8 classes:")
    for rot, m in (("XGBoost do benchmark", ref), (f"XGBoost pequeno (prof. {d}, {n} rounds)", modelo)):
        p = m.predict(X_te)
        a = avaliar_aami(nomes[y_te], nomes[p], r_te)
        s = a["sem_marcapasso"]
        print(f"  {rot:<38} acc {s['acc']:.1f} | macro-F1 {s['macro_f1']:.1f} | "
              + " | ".join(f"{c} {s['classes'][c]['Se']:.1f}/{s['classes'][c]['+P']:.1f}" for c in "SVF")
              + f" || todos {a['todos']['macro_f1']:.1f} || 8 classes {accuracy_score(y_te, p) * 100:.1f} / "
              f"{f1_score(y_te, p, average='macro') * 100:.1f}")
    tab.round(3).to_csv(os.path.join(BENCH, "e3_grade_xgboost.csv"), index=False)
    print(f"\nGrade em {BENCH}/e3_grade_xgboost.csv; modelo em {BENCH}/xgboost_pequeno.pkl "
          f"({(time.time() - t_ini) / 60:.1f} min)")


if __name__ == "__main__":
    main()
