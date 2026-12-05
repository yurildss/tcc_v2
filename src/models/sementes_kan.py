# =============================================================================
# src/models/sementes_kan.py — variação do KAN entre sementes
# =============================================================================
# Quanto do resultado do KAN é o método e quanto é sorte? A fase 2 é refeita
# com SEMENTES diferentes (mesma configuração, mesmas épocas, mesmos dados) e
# cada modelo é avaliado no teste. A semente muda a inicialização do pykan e a
# ordem dos lotes. Nada é escolhido aqui: o modelo principal (exportado para o
# ESP32) continua sendo o da semente 0, que é o kan_best_state.pt da fase 2 e
# só é lido, não retreinado.
#
# Uso (run_pipeline.sh, depois do benchmark):  SEMENTES="0 1 2 3 4"
# Saída: tabela por semente + média e desvio padrão, e
#        benchmark_resultados/sementes_kan.csv
#
# O "KAN aj" (o que a fase 1 adotou: extrapolação constante, correção do
# prior e b_S/b_F; src/models/kan_extras.py) aparece ao lado.
#
# No fim, SÓ REGISTRO (REGISTRO_VARIANTES=0 desliga): cada opção que a fase 1
# testou, medida no teste (o modelo principal sem ajuste, com extrapolação
# constante e com cada tau; as outras configurações da validação cruzada,
# retreinadas com a semente 0 na melhor época delas; e o XGBoost do benchmark
# com cada tau). Serve para ver se a validação cruzada e o teste concordam.
#
# Comitê (só registro): logits médios de 3 sementes seguidas da lista (0+1+2,
# 3+4+5, ...). Se a fase 1 adotou o comitê ("comite": 3 no kan_config.json), os
# estados das sementes 1 e 2 são guardados para a exportação
# (kan_comite_1.pt e kan_comite_2.pt, ao lado do kan_best_state.pt).
#
# Com destilação na configuração, as sementes retreinadas usam as mesmas
# probabilidades do professor da fase 2 (src/models/professor.py).
#
# Para comparar a variação: o Random Forest do benchmark com random_state
# 42 + semente, e um XGBoost com subamostragem (subsample e colsample 0,8; o do
# benchmark não tem aleatoriedade e dá sempre o mesmo modelo) com a semente.
# SEMENTES_ARVORES=0 desliga essa parte (~3 min).
# =============================================================================
import os
import time

import joblib
import numpy as np
import pandas as pd
import torch

from src.analysis.aami import avaliar_aami
from src.models.kan_config import CONFIG_PADRAO, build_kan, carregar_config
from src.models.kan_extras import faixas_por_camada, logits_finais, logits_limitados, vetor_ajuste
from src.models.kan_treino import configurar_determinismo, treinar_kan
from src.models.professor import N_GRUPOS, probs_fase2

SPLIT_DIR  = "data/processed/split"
STATE_PATH = "firmware/generated_headers/kan_best_state.pt"
SAIDA_CSV  = "benchmark_resultados/sementes_kan.csv"


def metricas(nomes, y_test, logits, r_test):
    pred = nomes[logits.argmax(1)]
    res = avaliar_aami(nomes[y_test], pred, r_test)["sem_marcapasso"]
    c = res["classes"]
    acertos = {k: float(np.mean(pred[nomes[y_test] == k] == k)) * 100 for k in ("L", "R")}
    return {"acc": res["acc"], "macro_f1": res["macro_f1"],
            "Se_S": c["S"]["Se"], "+P_S": c["S"]["+P"], "Se_V": c["V"]["Se"], "+P_V": c["V"]["+P"],
            "Se_F": c["F"]["Se"], "+P_F": c["F"]["+P"],
            "falsos_F": int(res["cm"][:, 3].sum() - res["cm"][3, 3]),
            "Se_L": acertos["L"], "Se_R": acertos["R"]}


def main():
    sementes = [int(s) for s in os.environ.get("SEMENTES", "0").split()]
    if sementes == [0]:
        print("SEMENTES=0: só o modelo principal (nada a fazer aqui).")
        return
    configurar_determinismo()
    r_train = np.load(os.path.join(SPLIT_DIR, "r_train.npy"))
    nomes = np.array(joblib.load("firmware/generated_headers/encoder.pkl").classes_).astype(str)
    X = torch.tensor(np.load(os.path.join(SPLIT_DIR, "X_train.npy")), dtype=torch.float32)
    y = torch.tensor(np.load(os.path.join(SPLIT_DIR, "y_train.npy")), dtype=torch.long)
    X_test = torch.tensor(np.load(os.path.join(SPLIT_DIR, "X_test.npy")), dtype=torch.float32)
    y_test = np.load(os.path.join(SPLIT_DIR, "y_test.npy"))
    r_test = np.load(os.path.join(SPLIT_DIR, "r_test.npy"))
    cfg = carregar_config()
    comite = int(cfg.get("comite", 1))
    tem_aj = vetor_ajuste(cfg, nomes) is not None or bool(cfg.get("extrapolacao_constante"))
    print(f"Sementes {sementes} | configuração '{cfg['nome']}' | {cfg['epocas']} épocas | "
          f"destilação {cfg.get('destilacao_alfa', 0.0)} | comitê adotado: {comite} | "
          f"KAN aj: extrapolação constante {'sim' if cfg.get('extrapolacao_constante') else 'não'}, "
          f"tau do prior {float(cfg.get('tau_prior', 0.0)):.2f}, b_S {float(cfg.get('ajuste_logit_S', 0.0)):+.1f}, "
          f"b_F {float(cfg.get('ajuste_logit_F', 0.0)):+.1f}")
    p_prof = None
    if float(cfg.get("destilacao_alfa", 0.0)) > 0:
        p_prof = probs_fase2(X.numpy(), y.numpy(), nomes[y.numpy()], r_train, N_GRUPOS, len(nomes))

    linhas = []
    logits_de = {}
    for s in sementes:
        t0 = time.time()
        if s == 0:
            model = build_kan(X.shape[1], len(nomes), cfg)
            model.load_state_dict(torch.load(STATE_PATH, map_location="cpu"))
            origem = "kan_best_state.pt"
        else:
            print(f"\n[semente {s}] treino da fase 2")
            model = treinar_kan(X, y, cfg, list(nomes), cfg["epocas"], seed=s,
                                imprimir_cada=cfg["epocas"], prefixo="   ", p_prof=p_prof,
                                pacientes=r_train)["model"]
            origem = "retreinado"
            if comite > 1 and 1 <= s < comite:
                caminho = STATE_PATH.replace("kan_best_state.pt", f"kan_comite_{s}.pt")
                torch.save(model.state_dict(), caminho)
                print(f"[semente {s}] estado guardado para o comitê: {caminho}")
        model.eval()
        with torch.no_grad():
            logits = model(X_test).numpy()
        logits_de[s] = logits
        if s == 0:
            model0 = model
        m = metricas(nomes, y_test, logits, r_test)
        lg = logits_finais(model, X_test, cfg, nomes, X_treino=X).numpy() if tem_aj else logits
        m_aj = metricas(nomes, y_test, lg, r_test)
        linhas.append({"semente": s, "origem": origem, **m,
                       "macro_f1_aj": m_aj["macro_f1"], "Se_S_aj": m_aj["Se_S"], "+P_F_aj": m_aj["+P_F"],
                       "falsos_F_aj": m_aj["falsos_F"], "min": (time.time() - t0) / 60})
        print(f"[semente {s}] AAMI {m['acc']:.1f}% / {m['macro_f1']:.1f}% | KAN aj {m_aj['macro_f1']:.1f}% "
              f"| {(time.time() - t0) / 60:.1f} min")

    tab = pd.DataFrame(linhas)
    os.makedirs(os.path.dirname(SAIDA_CSV), exist_ok=True)
    tab.to_csv(SAIDA_CSV, index=False)

    col = [("acc", "Acc"), ("macro_f1", "F1-mac"), ("Se_S", "Se S"), ("+P_S", "+P S"),
           ("Se_V", "Se V"), ("+P_V", "+P V"), ("Se_F", "Se F"), ("+P_F", "+P F"),
           ("falsos_F", "falsos F"), ("Se_L", "Se L"), ("Se_R", "Se R"), ("macro_f1_aj", "F1 aj")]
    print("\n" + "=" * 118)
    print(f"KAN — VARIAÇÃO ENTRE SEMENTES ({len(sementes)} sementes) — teste, AAMI sem marcapasso "
          "(Se L e Se R: 8 classes)")
    print("=" * 118)
    print(f"{'semente':<10}" + "".join(f"{t:>9}" for _, t in col))
    for _, l in tab.iterrows():
        print(f"{int(l['semente']):<10}" + "".join(
            f"{l[c]:>9d}" if c == "falsos_F" else f"{l[c]:>9.1f}" for c, _ in col))
    print("-" * 118)
    print(f"{'média':<10}" + "".join(f"{tab[c].mean():>9.1f}" for c, _ in col))
    print(f"{'desvio':<10}" + "".join(f"{tab[c].std(ddof=1):>9.1f}" for c, _ in col))
    print(f"{'mín-máx':<10}" + "".join(f"{tab[c].min():>4.0f}-{tab[c].max():<4.0f}" for c, _ in col))
    print(f"\nA semente 0 é o modelo principal (exportado). Tabela salva em {SAIDA_CSV}")

    # ---- comitês de 3 sementes seguidas (só registro) ----
    trincas = [sementes[i:i + 3] for i in range(0, len(sementes) - 2, 3)]
    if trincas:
        print(f"\nKAN — COMITÊ DE 3 (logits médios) — teste, AAMI sem marcapasso "
              f"(comitê adotado na fase 1: {'sim' if comite == 3 else 'não'})")
        col_c = [("acc", "Acc"), ("macro_f1", "F1-mac"), ("Se_S", "Se S"), ("+P_S", "+P S"),
                 ("Se_V", "Se V"), ("+P_V", "+P V"), ("Se_F", "Se F"), ("+P_F", "+P F"),
                 ("falsos_F", "falsos F"), ("Se_L", "Se L"), ("Se_R", "Se R")]
        print(f"{'sementes':<12}" + "".join(f"{t:>9}" for _, t in col_c) + f"{'sozinhas':>10}")
        for t in trincas:
            m = metricas(nomes, y_test, np.mean([logits_de[s] for s in t], axis=0), r_test)
            soz = float(tab.loc[tab["semente"].isin(t), "macro_f1"].mean())
            print(f"{'+'.join(map(str, t)):<12}" + "".join(
                f"{m[c]:>9d}" if c == "falsos_F" else f"{m[c]:>9.1f}" for c, _ in col_c) + f"{soz:>9.1f}%")
        print("'sozinhas' = média do macro-F1 das 3 sementes do comitê, cada uma sozinha.")

    if os.environ.get("SEMENTES_ARVORES", "1") == "1":
        arvores(sementes, X.numpy(), y.numpy(), X_test.numpy(), y_test, r_test, nomes, tab)

    if os.environ.get("REGISTRO_VARIANTES", "1") == "1" and 0 in logits_de:
        registro_variantes(cfg, nomes, X, y, r_train, X_test, y_test, r_test, model0)


def registro_variantes(cfg, nomes, X, y, r_train, X_test, y_test, r_test, model0):
    """SÓ REGISTRO, no teste: o que cada opção testada na fase 1 daria aqui,
    para comparar com o que a validação cruzada mostrou. Nada é escolhido."""
    from src.models.cv_kan import CATALOGO, GRADE_TAU
    linhas = []

    def reg(modelo, variante, lg):
        linhas.append({"modelo": modelo, "variante": variante, **metricas(nomes, y_test, lg, r_test)})

    delta = cfg.get("delta_prior")
    delta = None if delta is None else np.asarray(delta)
    model0.eval()
    with torch.no_grad():
        base = model0(X_test).numpy()
    reg(f"KAN '{cfg['nome']}' (principal)", "sem ajuste", base)
    reg(f"KAN '{cfg['nome']}' (principal)", "extrapolação constante",
        logits_limitados(model0, X_test, faixas_por_camada(model0, X)).numpy())
    if delta is not None:
        for tau in GRADE_TAU[1:]:
            reg(f"KAN '{cfg['nome']}' (principal)", f"prior, tau {tau:.2f}", base + tau * delta)

    extra_de = {c["nome"]: c for c in CATALOGO}
    for nome, ep in (cfg.get("cv_melhores") or {}).items():
        if nome == cfg["nome"] or nome not in extra_de:
            continue
        cfg_v = {**CONFIG_PADRAO, **extra_de[nome], "epocas": int(ep)}
        t0 = time.time()
        print(f"\n[registro] '{nome}': fase 2 com a semente 0 e {ep} épocas (a melhor dela na validação cruzada)")
        m_v = treinar_kan(X, y, cfg_v, list(nomes), int(ep), seed=0, imprimir_cada=int(ep), prefixo="   ",
                          pacientes=r_train)["model"]
        m_v.eval()
        with torch.no_grad():
            lv = m_v(X_test).numpy()
        reg(f"KAN '{nome}'", f"sem ajuste ({ep} épocas)", lv)
        if delta is not None and float(cfg.get("tau_prior", 0.0)):
            reg(f"KAN '{nome}'", f"prior, tau {float(cfg['tau_prior']):.2f}", lv + float(cfg["tau_prior"]) * delta)
        print(f"[registro] '{nome}': {(time.time() - t0) / 60:.1f} min")

    from xgboost import XGBClassifier
    xgb = XGBClassifier(n_estimators=100, max_depth=5, tree_method="hist").fit(X.numpy(), y.numpy())
    lx = np.log(np.maximum(xgb.predict_proba(X_test.numpy()), 1e-12))
    reg("XGBoost (benchmark)", "sem ajuste", lx)
    if delta is not None:
        for tau in GRADE_TAU[1:]:
            reg("XGBoost (benchmark)", f"prior, tau {tau:.2f}", lx + tau * delta)

    col = [("acc", "Acc"), ("macro_f1", "F1-mac"), ("Se_S", "Se S"), ("+P_S", "+P S"), ("Se_V", "Se V"),
           ("+P_V", "+P V"), ("Se_F", "Se F"), ("+P_F", "+P F"), ("falsos_F", "falsos F"), ("Se_R", "Se R")]
    print("\n" + "=" * 132)
    print("SÓ REGISTRO — cada opção da fase 1 no TESTE (AAMI sem marcapasso; Se R: 8 classes). Nada é escolhido aqui.")
    print("=" * 132)
    print(f"{'modelo':<42}{'variante':<26}" + "".join(f"{t:>9}" for _, t in col))
    for l in linhas:
        print(f"{l['modelo'][:41]:<42}{l['variante'][:25]:<26}" + "".join(
            f"{l[c]:>9d}" if c == "falsos_F" else f"{l[c]:>9.1f}" for c, _ in col))
    pd.DataFrame(linhas).to_csv("benchmark_resultados/registro_variantes.csv", index=False)
    print("Tabela salva em benchmark_resultados/registro_variantes.csv")


def arvores(sementes, X, y, X_test, y_test, r_test, nomes, tab_kan):
    from sklearn.ensemble import RandomForestClassifier
    from xgboost import XGBClassifier
    modelos = {
        "RandomForest": lambda s: RandomForestClassifier(n_estimators=100, max_depth=10, n_jobs=-1,
                                                         random_state=42 + s),
        "XGBoost sub.": lambda s: XGBClassifier(n_estimators=100, max_depth=5, tree_method="hist",
                                                subsample=0.8, colsample_bytree=0.8, random_state=s),
    }
    res = {"KAN": tab_kan["macro_f1"].tolist()}
    for nome, fazer in modelos.items():
        res[nome] = []
        for s in sementes:
            m = fazer(s).fit(X, y)
            prob = m.predict_proba(X_test)
            res[nome].append(metricas(nomes, y_test, prob, r_test)["macro_f1"])
    print("\nVARIAÇÃO ENTRE SEMENTES — macro-F1 AAMI sem marcapasso no teste (mesmos dados de treino)")
    print(f"{'modelo':<16}{'média':>8}{'desvio':>8}{'mín':>7}{'máx':>7}   por semente")
    for nome, v in res.items():
        v = np.array(v)
        print(f"{nome:<16}{v.mean():>8.1f}{v.std(ddof=1):>8.1f}{v.min():>7.1f}{v.max():>7.1f}   "
              + " ".join(f"{x:.1f}" for x in v))
    print("XGBoost sub. = XGBoost com subamostragem (o do benchmark não tem aleatoriedade).")


if __name__ == "__main__":
    main()
