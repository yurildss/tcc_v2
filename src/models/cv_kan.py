# =============================================================================
# src/models/cv_kan.py — FASE 1 por validação cruzada por paciente
# =============================================================================
# Substitui selecao_kan.py (run_pipeline.sh: SELECAO=cv, o padrão). A fase 1
# antiga escolhia em 4 pacientes de validação (196 S, 16 F) com uma semente: as
# configurações ficavam todas a menos de 2 pontos umas das outras e o ajuste de
# F não podia ser medido. Aqui cada paciente de treino é avaliado por um modelo
# que não o viu, e a escolha usa as previsões dos 24 pacientes juntas.
#
# Dados: X_train.npy (24 pacientes + SVDB, com augment e escores de Huang fora
# da amostra). Os 5 grupos são os MESMOS dos escores de Huang
# (src/features/huang.grupos_de_pacientes): os escores de um grupo vieram de um
# projetor ajustado sem ele. O grupo de fora sai inteiro do treino (batimentos
# originais e sintéticos, MIT-BIH e SVDB). A avaliação usa só os batimentos
# ORIGINAIS dos pacientes do MIT-BIH do grupo, no protocolo AAMI sem marcapasso
# (104 e 107 ficam de fora). O scaler é reajustado sem o grupo de fora.
# Ressalva: os escores de Huang dos pacientes de TREINO de cada grupo vieram de
# projetores que incluíam o grupo de fora (efeito pequeno; refazer o projetor
# dentro de cada grupo custaria ~25 ajustes).
#
# Treino: o mesmo da fase 2 (sem validação e sem agendador), CV_EPOCAS épocas;
# as previsões fora da amostra são guardadas a cada 5 épocas (a partir da 10).
#
# Escolha (definida antes do run): para cada configuração e época guardada,
# macro-F1 AAMI com N, S, V e F das previsões dos 5 grupos juntas (média das
# CV_SEMENTES). A melhor; entre as que ficam a até TOLERANCIA pontos dela, a de
# menos parâmetros (e, nela, a melhor época). Destilação (XGBoost como
# professor, src/models/professor.py) vem antes dessa regra: as linhas com
# destilação só concorrem se a melhor delas superar a melhor sem destilação em
# GANHO_MIN_DESTILACAO ponto; senão concorrem só as sem destilação (e
# vice-versa).
#
# Comitê (com 2 ou mais CV_SEMENTES): na configuração e época escolhidas, os
# logits médios das sementes (comitê) contra a média das sementes sozinhas. Se o
# comitê subir pelo menos GANHO_MIN_COMITE ponto, kan_config.json recebe
# "comite": 3 (o modelo final passa a ser a média de 3 KANs; a exportação do
# comitê para o ESP32 fica para o patch seguinte). Senão, "comite": 1.
#
# Ponto de operação: nas mesmas previsões (do modelo adotado: média do macro-F1
# das sementes sozinhas, ou os logits médios se o comitê for adotado), b_S e
# b_F somados aos logits de A (S na AAMI) e de F, escolhidos pelo maior
# macro-F1; empate: menor |b_S| + |b_F|. Só valem se subirem o macro-F1 em
# pelo menos GANHO_MIN_AJUSTE ponto; senão, 0. Vão para o kan_config.json; o
# benchmark e as sementes mostram o KAN com e sem o ajuste ("KAN aj").
# =============================================================================
import os
import time

import joblib
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from src.analysis.aami import REGISTROS_MARCAPASSO, avaliar_aami
from src.features.huang import grupos_de_pacientes
from src.models import professor
from src.models.kan_config import CONFIG_PADRAO, build_kan, salvar_config
from src.models.kan_treino import configurar_determinismo, n_parametros, treinar_kan

SPLIT_DIR   = os.environ.get("SPLIT_DIR", "data/processed/split")
HEADERS     = "firmware/generated_headers"
N_GRUPOS    = 5            # = N_GRUPOS_HUANG em src/models/pipeline_kan.py
EPOCAS      = int(os.environ.get("CV_EPOCAS", 40))
PASSO       = 5
# Época 5 entra desde b58785ca8: lá a 16-8 foi escolhida na época 10, a
# primeira da grade.
CHECKPOINTS = sorted({e for e in range(PASSO, EPOCAS + 1, PASSO)} | {EPOCAS})
SEMENTES    = [int(s) for s in os.environ.get("CV_SEMENTES", "0 1").split()]
TOLERANCIA  = 2.0
GANHO_MIN_AJUSTE     = 1.0
GANHO_MIN_DESTILACAO = 1.0
GANHO_MIN_COMITE     = 1.0
GRADE_S = [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0]
GRADE_F = [-4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0]

# Catálogo. "regularização forte", "sem termo de entropia" e "grid 3" saíram
# antes (repetiam a base ou eram as piores). Em b58785ca8 (1 semente) a base
# (32-16) e a "sem pesos de FN" (32-16) ficaram a até 2 pontos da melhor, e a
# regra escolheu a 16-8, que tem menos da metade dos parâmetros; por isso o
# padrão agora compara só variações da 16-8 (cabem igual no ESP32).
CATALOGO = [
    {"nome": "base"},
    {"nome": "sem pesos de FN",        "pesos_fn": False},
    {"nome": "menor (16-8)",           "hidden": [16, 8]},
    {"nome": "menor sem pesos de FN",  "hidden": [16, 8], "pesos_fn": False},
    {"nome": "menor + destilação 50%", "hidden": [16, 8], "destilacao_alfa": 0.5},
    {"nome": "menor + destilação 90%", "hidden": [16, 8], "destilacao_alfa": 0.9},
]
_PADRAO = "menor (16-8),menor sem pesos de FN,menor + destilação 50%,menor + destilação 90%"
_so = [c.strip() for c in os.environ.get("CV_CONFIGS", _PADRAO).split(",")]
CANDIDATAS = [c for c in CATALOGO if c["nome"] in _so]


def destila(extra):
    return float(extra.get("destilacao_alfa", 0.0)) > 0


def resumo(nomes, y_nomes, r, idx, logits):
    pred = nomes[logits[idx].argmax(1)]
    return avaliar_aami(y_nomes[idx], pred, r[idx])["sem_marcapasso"]


def main():
    configurar_determinismo()
    nomes = np.array(joblib.load(f"{HEADERS}/encoder.pkl").classes_).astype(str)
    X = np.load(os.path.join(SPLIT_DIR, "X_train.npy"))
    y = np.load(os.path.join(SPLIT_DIR, "y_train.npy"))
    r = np.load(os.path.join(SPLIT_DIR, "r_train.npy"))
    scaler = joblib.load(f"{HEADERS}/scaler.pkl")
    if getattr(scaler, "clip_lo_", None) is not None:
        print("[aviso] corte das caudas ligado: os valores cortados não voltam ao original")
    X_raw = scaler.inverse_transform(X)
    y_nomes = nomes[y]
    _, g, orig, pac, lr = grupos_de_pacientes(y_nomes, r, N_GRUPOS)
    mitbih = np.array([p.isdigit() and int(p) < 300 for p in pac])
    avaliar = orig & mitbih
    idx_av = np.where(avaliar)[0]
    sem_mp = avaliar & ~np.isin(pac, list(REGISTROS_MARCAPASSO))

    print(f"Fase 1 por validação cruzada: {N_GRUPOS} grupos de pacientes (os mesmos dos escores de Huang) "
          f"| {len(CANDIDATAS)} configurações x {len(SEMENTES)} semente(s) x {EPOCAS} épocas "
          f"| previsões guardadas nas épocas {CHECKPOINTS}")
    print("Avaliação: batimentos originais do MIT-BIH do grupo de fora (AAMI sem marcapasso)")
    print(f"{'grupo':<7}{'pacientes do MIT-BIH':<44}{'N':>7}{'S':>6}{'V':>6}{'F':>5}  treino")
    for k in range(N_GRUPOS):
        pk = sorted({p for p in pac[(g == k) & avaliar]}, key=int)
        cont = {c: int(np.sum((g == k) & sem_mp & (y_nomes == c))) for c in ("N", "A", "V", "F")}
        print(f"{k:<7}{' '.join(pk):<44}{cont['N']:>7}{cont['A']:>6}{cont['V']:>6}{cont['F']:>5}  "
              f"{int(np.sum(g != k))}")
    tot = {c: int(np.sum(sem_mp & (y_nomes == c))) for c in ("N", "A", "V", "F")}
    print(f"{'total':<51}{tot['N']:>7}{tot['A']:>6}{tot['V']:>6}{tot['F']:>5}")

    # ---- professor (XGBoost) fora da amostra, se alguma candidata destila ----
    P_cv = None
    if any(destila(c) for c in CANDIDATAS):
        prof = professor.calcular(X, y, g, N_GRUPOS, len(nomes), com_cv=True)
        P_cv = prof["cv"]
        rp = resumo(nomes, y_nomes, r, idx_av, np.log(prof["fase2"]))
        c = rp["classes"]
        print(f"Professor na validação cruzada (mesmos grupos e protocolo do KAN, só registro): "
              f"macro-F1 AAMI {rp['macro_f1']:.1f}% | S {c['S']['Se']:.1f}/{c['S']['+P']:.1f} "
              f"| V {c['V']['Se']:.1f}/{c['V']['+P']:.1f} | F {c['F']['Se']:.1f}/{c['F']['+P']:.1f}", flush=True)

    logits = {}       # (config, semente, época) -> logits fora da amostra (linhas de idx_av)
    params = {}
    for extra in CANDIDATAS:
        cfg = {**CONFIG_PADRAO, **extra}
        params[cfg["nome"]] = n_parametros(build_kan(X.shape[1], len(nomes), cfg))
        print(f"\n[{cfg['nome']}] hidden={cfg['hidden']} grid={cfg['grid']} pesos_fn={cfg.get('pesos_fn', True)} "
              f"destilação={cfg.get('destilacao_alfa', 0.0)} | {params[cfg['nome']]} parâmetros")
        for s in SEMENTES:
            L = {e: np.full((len(X), len(nomes)), np.nan, dtype=np.float32) for e in CHECKPOINTS}
            for k in range(N_GRUPOS):
                tr, te = g != k, (g == k) & avaliar
                sc = StandardScaler().fit(X_raw[tr])
                Xtr = torch.tensor(sc.transform(X_raw[tr]), dtype=torch.float32)
                ytr = torch.tensor(y[tr], dtype=torch.long)
                Xte = torch.tensor(sc.transform(X_raw[te]), dtype=torch.float32)

                def guardar(ep, model, Xte=Xte, te=te, L=L):
                    if ep in L:
                        with torch.no_grad():
                            L[ep][te] = model(Xte).numpy()

                t0 = time.time()
                treinar_kan(Xtr, ytr, cfg, list(nomes), EPOCAS, seed=s, imprimir_cada=0,
                            prefixo=f"   grupo {k} semente {s}", ao_fim_da_epoca=guardar,
                            p_prof=P_cv[k][tr] if destila(extra) else None)
                res = resumo(nomes, y_nomes, r, np.where(te)[0], L[EPOCAS])
                print(f"   grupo {k} semente {s}: {int(tr.sum())} treino, {int(te.sum())} avaliados | "
                      f"época {EPOCAS}: macro-F1 AAMI {res['macro_f1']:.1f}% | {(time.time() - t0) / 60:.1f} min",
                      flush=True)
            for e in CHECKPOINTS:
                logits[(cfg["nome"], s, e)] = L[e][idx_av]

    # ---- tabela: configuração x época (média das sementes) ----
    r_av, y_av = r[idx_av], y_nomes[idx_av]

    def metr(lg):
        return avaliar_aami(y_av, nomes[lg.argmax(1)], r_av)["sem_marcapasso"]

    linhas = []
    for extra in CANDIDATAS:
        nome = extra["nome"]
        for e in CHECKPOINTS:
            rs = [metr(logits[(nome, s, e)]) for s in SEMENTES]
            c = lambda cl, k: float(np.mean([x["classes"][cl][k] for x in rs]))
            linhas.append({"config": nome, "epoca": e, "params": params[nome],
                           "f1": float(np.mean([x["macro_f1"] for x in rs])),
                           "f1_dp": float(np.std([x["macro_f1"] for x in rs], ddof=1)) if len(rs) > 1 else float("nan"),
                           "SeS": c("S", "Se"), "PS": c("S", "+P"), "SeV": c("V", "Se"), "PV": c("V", "+P"),
                           "SeF": c("F", "Se"), "PF": c("F", "+P"), "acc": float(np.mean([x["acc"] for x in rs]))})
    print("\n" + "=" * 112)
    print(f"FASE 1 — VALIDAÇÃO CRUZADA ({N_GRUPOS} grupos, {len(idx_av)} batimentos originais; teste não usado)")
    print(f"macro-F1 AAMI com N, S, V e F, sem marcapasso; média de {len(SEMENTES)} semente(s)")
    print("=" * 112)
    print(f"{'configuração':<26}{'parâm.':>8}{'época':>7}{'F1-AAMI':>9}{'Se S':>7}{'+P S':>7}{'Se V':>7}{'+P V':>7}"
          f"{'Se F':>7}{'+P F':>7}{'Acc':>7}")
    for l in linhas:
        print(f"{l['config']:<26}{l['params']:>8}{l['epoca']:>7}{l['f1']:>8.1f}%{l['SeS']:>7.1f}{l['PS']:>7.1f}"
              f"{l['SeV']:>7.1f}{l['PV']:>7.1f}{l['SeF']:>7.1f}{l['PF']:>7.1f}{l['acc']:>7.1f}")

    # Destilação primeiro: a melhor linha com destilação contra a melhor sem.
    extra_de = {c["nome"]: c for c in CANDIDATAS}
    sem = [l for l in linhas if not destila(extra_de[l["config"]])]
    com = [l for l in linhas if destila(extra_de[l["config"]])]
    pool = sem or com
    if sem and com:
        m_sem = max(sem, key=lambda l: l["f1"])
        m_com = max(com, key=lambda l: l["f1"])
        ganho_d = m_com["f1"] - m_sem["f1"]
        pool = com if ganho_d >= GANHO_MIN_DESTILACAO else sem
        print(f"\nDestilação: melhor com = '{m_com['config']}' época {m_com['epoca']} ({m_com['f1']:.1f}%); "
              f"melhor sem = '{m_sem['config']}' época {m_sem['epoca']} ({m_sem['f1']:.1f}%) -> "
              f"{ganho_d:+.1f} ponto(s): {'ADOTADA' if pool is com else 'NÃO adotada'} "
              f"(regra: >= {GANHO_MIN_DESTILACAO:.0f})")
    # Depois, como antes: a melhor; entre as que ficam a até TOLERANCIA pontos
    # dela, a de menos parâmetros (e, nela, a melhor época).
    melhor = max(l["f1"] for l in pool)
    empatadas = [l for l in pool if l["f1"] >= melhor - TOLERANCIA]
    menos = min(l["params"] for l in empatadas)
    esc = max((l for l in empatadas if l["params"] == menos), key=lambda l: l["f1"])
    print(f"Melhor: {melhor:.1f}%. A até {TOLERANCIA:.0f} pontos: "
          + ", ".join(sorted({f"{l['config']} ({l['params']} parâm.)" for l in empatadas})))
    print(f"Escolhida: '{esc['config']}' com {esc['epoca']} épocas "
          f"(macro-F1 AAMI na validação cruzada = {esc['f1']:.1f}%, média de {len(SEMENTES)} semente(s))")

    # ---- comitê: média dos logits das sementes ----
    comite, f1_comite = 1, None
    if len(SEMENTES) >= 2:
        print(f"\nComitê ({len(SEMENTES)} KANs, média dos logits) na melhor época de cada configuração:")
        print(f"{'configuração':<26}{'época':>7}{'sozinhos':>10}{'comitê':>9}{'ganho':>8}")
        for extra in CANDIDATAS:
            lb = max((l for l in linhas if l["config"] == extra["nome"]), key=lambda l: l["f1"])
            lc = metr(np.mean([logits[(lb["config"], s, lb["epoca"])] for s in SEMENTES], axis=0))
            print(f"{lb['config']:<26}{lb['epoca']:>7}{lb['f1']:>9.1f}%{lc['macro_f1']:>8.1f}%"
                  f"{lc['macro_f1'] - lb['f1']:>+8.1f}")
        f1_comite = metr(np.mean([logits[(esc["config"], s, esc["epoca"])] for s in SEMENTES],
                                 axis=0))["macro_f1"]
        ganho_c = f1_comite - esc["f1"]
        comite = 3 if ganho_c >= GANHO_MIN_COMITE else 1
        print(f"Na escolhida: comitê {f1_comite:.1f}% contra {esc['f1']:.1f}% sozinhos ({ganho_c:+.1f}) -> "
              + ("comitê de 3 ADOTADO" if comite == 3 else "comitê NÃO adotado")
              + f" (regra: >= {GANHO_MIN_COMITE:.0f})")

    # ---- ponto de operação de S e F (no modelo adotado: sozinho = média das
    #      sementes; comitê = logits médios) ----
    lgs = [logits[(esc["config"], s, esc["epoca"])] for s in SEMENTES]
    if comite > 1:
        lgs = [np.mean(lgs, axis=0)]
    iA, iF = int(np.where(nomes == "A")[0][0]), int(np.where(nomes == "F")[0][0])

    def aval(bS, bF):
        ms = []
        for lg in lgs:
            l2 = lg.copy()
            l2[:, iA] += bS
            l2[:, iF] += bF
            ms.append(metr(l2))
        med = lambda f: float(np.mean([f(m) for m in ms]))
        return {"bS": bS, "bF": bF, "f1": med(lambda m: m["macro_f1"]),
                "SeS": med(lambda m: m["classes"]["S"]["Se"]), "PS": med(lambda m: m["classes"]["S"]["+P"]),
                "SeF": med(lambda m: m["classes"]["F"]["Se"]), "PF": med(lambda m: m["classes"]["F"]["+P"]),
                "fS": med(lambda m: m["cm"][:, 1].sum() - m["cm"][1, 1]),
                "fF": med(lambda m: m["cm"][:, 3].sum() - m["cm"][3, 3])}

    grade = [aval(bS, bF) for bS in GRADE_S for bF in GRADE_F]
    zero = next(d for d in grade if d["bS"] == 0.0 and d["bF"] == 0.0)
    top = max(grade, key=lambda d: (round(d["f1"], 6), -(abs(d["bS"]) + abs(d["bF"]))))
    print(f"\nPonto de operação (logits de S e F) nas previsões da validação cruzada, '{esc['config']}' "
          f"época {esc['epoca']} ({'comitê' if comite > 1 else 'média das sementes'}):")
    print(f"{'b_S':>6}{'b_F':>6}{'F1-AAMI':>9}{'Se S':>7}{'+P S':>7}{'Se F':>7}{'+P F':>7}{'falsos S':>10}{'falsos F':>10}")
    vistos = sorted(grade, key=lambda d: -d["f1"])[:8]
    for d in ([zero] + [v for v in vistos if v is not zero]):
        print(f"{d['bS']:>6.1f}{d['bF']:>6.1f}{d['f1']:>8.1f}%{d['SeS']:>7.1f}{d['PS']:>7.1f}"
              f"{d['SeF']:>7.1f}{d['PF']:>7.1f}{d['fS']:>10.0f}{d['fF']:>10.0f}")
    ganho = top["f1"] - zero["f1"]
    if ganho >= GANHO_MIN_AJUSTE:
        bS, bF = top["bS"], top["bF"]
        print(f"ajuste ADOTADO: b_S = {bS:+.1f}, b_F = {bF:+.1f} (+{ganho:.1f} pontos; regra: >= {GANHO_MIN_AJUSTE:.0f})")
    else:
        bS = bF = 0.0
        print(f"ajuste NÃO adotado: o melhor (b_S = {top['bS']:+.1f}, b_F = {top['bF']:+.1f}) sobe só "
              f"{ganho:+.1f} ponto(s) (regra: >= {GANHO_MIN_AJUSTE:.0f})")

    extra = extra_de[esc["config"]]
    cfg = {**CONFIG_PADRAO, **extra, "epocas": int(esc["epoca"]),
           "selecao": f"validação cruzada ({N_GRUPOS} grupos, sementes {SEMENTES})",
           "macro_f1_aami_cv": round(esc["f1"], 2),
           "comite": comite,
           "macro_f1_aami_cv_comite": None if f1_comite is None else round(f1_comite, 2),
           "ajuste_logit_S": bS, "ajuste_logit_F": bF,
           "macro_f1_aami_cv_ajuste": {"sem_ajuste": round(zero["f1"], 2), "com_ajuste": round(top["f1"], 2)}}
    salvar_config(cfg)
    print(f"Salva em {HEADERS}/kan_config.json — a fase 2 retreina com os 24 pacientes.")


if __name__ == "__main__":
    main()
