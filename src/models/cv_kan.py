# =============================================================================
# src/models/cv_kan.py — FASE 1 por validação cruzada por paciente
# =============================================================================
# Substitui selecao_kan.py (run_pipeline.sh: SELECAO=cv, o padrão). Cada
# paciente de treino é avaliado por um modelo que não o viu, e a escolha usa as
# previsões dos 24 pacientes juntas.
#
# Dados de treino: X_train.npy (24 pacientes + SVDB, com augment e escores de
# Huang fora da amostra). Os 5 grupos são os MESMOS dos escores de Huang
# (src/features/huang.grupos_de_pacientes): os escores de um grupo vieram de um
# projetor ajustado sem ele. O grupo de fora sai inteiro do treino (batimentos
# originais e sintéticos, MIT-BIH e SVDB). O scaler é reajustado sem ele.
#
# AVALIAÇÃO COM A PREVALÊNCIA REAL (branch kan-prevalencia-real). Até o run
# d40550363 a avaliação usava os batimentos originais que estão no X_train.
# Só que o augment corta o N para 10 mil (METAS em src/data/augment.py): no
# grupo 4 (101, 112, 122, 209), por exemplo, ficavam 1.254 dos ~9.500 N. No
# teste entram todos os batimentos. Um alarme falso vindo de um N pesava ~7
# vezes menos na validação cruzada do que no teste, e 1.388 dos ~1.900 falsos
# F do KAN no teste vêm de N. Agora cada grupo de fora é avaliado em TODOS os
# seus batimentos originais (cv_orig: X_cvorig.npy, gerado pelo
# pipeline_kan.py), como o teste. A avaliação antiga continua impressa, só
# como registro e para conferir que a 16-8 repete os números de antes.
# Protocolo: AAMI sem marcapasso (104 e 107 fora), macro-F1 de N, S, V e F.
#
# Treino: o mesmo da fase 2 (sem validação e sem agendador), CV_EPOCAS
# épocas; as previsões fora da amostra são guardadas a cada 5 épocas.
#
# Decisões, nesta ordem (definidas antes do run; todas na avaliação nova):
#  1. Configuração e época: macro-F1 médio das CV_SEMENTES. A melhor; entre as
#     que ficam a até TOLERANCIA pontos dela, a de menos parâmetros (e, nela,
#     a melhor época). Uma configuração diferente da REFERENCIA só substitui a
#     melhor linha da referência se a superar em GANHO_MIN_CONFIG ponto.
#     (Destilação, se estiver nas candidatas, vem antes, como antes.)
#  2. Extrapolação constante (src/models/kan_extras.py): entrada de cada
#     camada presa à faixa do treino do grupo; adotada se subir GANHO_MIN_EXTRAP.
#  3. Comitê (média dos logits das sementes): adotado se subir GANHO_MIN_COMITE.
#  4. Correção do prior (kan_extras.delta_prior): tau em GRADE_TAU, com o delta
#     de cada grupo calculado sem ele (pi_real dos originais do MIT-BIH dos
#     outros grupos, pi_treino do treino do grupo). Adotada (o melhor tau) se
#     subir GANHO_MIN_PRIOR; empate: o menor tau.
#  5. Ponto de operação de S e F (b_S e b_F somados aos logits de A e F), em
#     cima do que foi adotado: só se subir GANHO_MIN_AJUSTE.
#
# Só registro: o XGBoost do benchmark (mesmos hiperparâmetros) na mesma
# validação cruzada, nas duas avaliações, com e sem a correção do prior.
# Serve para ver se a validação cruzada nova reproduz a distância entre KAN e
# XGBoost que aparece no teste (na antiga eles empatavam).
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
from src.models.kan_extras import delta_prior, faixas_por_camada, logits_limitados
from src.models.kan_treino import configurar_determinismo, n_parametros, treinar_kan

SPLIT_DIR   = os.environ.get("SPLIT_DIR", "data/processed/split")
HEADERS     = "firmware/generated_headers"
N_GRUPOS    = 5            # = N_GRUPOS_HUANG em src/models/pipeline_kan.py
EPOCAS      = int(os.environ.get("CV_EPOCAS", 40))
PASSO       = 5
CHECKPOINTS = sorted({e for e in range(PASSO, EPOCAS + 1, PASSO)} | {EPOCAS})
SEMENTES    = [int(s) for s in os.environ.get("CV_SEMENTES", "0 1").split()]
TOLERANCIA  = 2.0
GANHO_MIN_CONFIG     = 1.0
GANHO_MIN_EXTRAP     = 1.0
GANHO_MIN_COMITE     = 1.0
GANHO_MIN_PRIOR      = 1.0
GANHO_MIN_AJUSTE     = 1.0
GANHO_MIN_DESTILACAO = 1.0
GRADE_TAU = [0.0, 0.25, 0.5, 0.75, 1.0]
GRADE_S = [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0]
GRADE_F = [-4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0]

# Catálogo. As duas últimas entraram na branch kan-prevalencia-real:
#   entropia cruzada: perda sem F-beta, focal, pesos e label smoothing (e sem o
#     termo de entropia), para testar se a perda orientada à sensibilidade é o
#     que gera os alarmes falsos;
#   pacientes equilibrados: sorteio dos lotes com peso n(paciente, classe)^-0,5
#     (src/models/kan_treino.pesos_por_paciente), para o modelo depender menos
#     dos pacientes que dominam uma classe (208 no F, por exemplo).
CATALOGO = [
    {"nome": "base"},
    {"nome": "sem pesos de FN",        "pesos_fn": False},
    {"nome": "menor (16-8)",           "hidden": [16, 8]},
    {"nome": "menor sem pesos de FN",  "hidden": [16, 8], "pesos_fn": False},
    {"nome": "menor + destilação 50%", "hidden": [16, 8], "destilacao_alfa": 0.5},
    {"nome": "menor + destilação 90%", "hidden": [16, 8], "destilacao_alfa": 0.9},
    {"nome": "menor + entropia cruzada",       "hidden": [16, 8], "perda": "ce", "lambda_ent": 0.0},
    {"nome": "menor + pacientes equilibrados", "hidden": [16, 8], "equilibrio_pacientes": 0.5},
]
REFERENCIA = "menor (16-8)"
_PADRAO = "menor (16-8),menor + entropia cruzada,menor + pacientes equilibrados"
_so = [c.strip() for c in os.environ.get("CV_CONFIGS", _PADRAO).split(",")]
CANDIDATAS = [c for c in CATALOGO if c["nome"] in _so]


def destila(extra):
    return float(extra.get("destilacao_alfa", 0.0)) > 0


def main():
    configurar_determinismo()
    nomes = np.array(joblib.load(f"{HEADERS}/encoder.pkl").classes_).astype(str)
    C = len(nomes)
    X = np.load(os.path.join(SPLIT_DIR, "X_train.npy"))
    y = np.load(os.path.join(SPLIT_DIR, "y_train.npy"))
    r = np.load(os.path.join(SPLIT_DIR, "r_train.npy"))
    scaler = joblib.load(f"{HEADERS}/scaler.pkl")
    if getattr(scaler, "clip_lo_", None) is not None:
        print("[aviso] corte das caudas ligado: os valores cortados não voltam ao original")
    X_raw = scaler.inverse_transform(X)
    y_nomes = nomes[y]
    grupo, g, orig, pac, lr = grupos_de_pacientes(y_nomes, r, N_GRUPOS)
    mitbih = np.array([p.isdigit() and int(p) < 300 for p in pac])
    avaliar = orig & mitbih
    idx_av = np.where(avaliar)[0]
    sem_mp = avaliar & ~np.isin(pac, list(REGISTROS_MARCAPASSO))
    r_av, y_av = r[idx_av], y_nomes[idx_av]

    # ---- avaliação com a prevalência real: todos os originais (cv_orig) ----
    caminho_o = os.path.join(SPLIT_DIR, "X_cvorig.npy")
    if os.path.exists(caminho_o):
        Xo = np.load(caminho_o)
        yo = np.load(os.path.join(SPLIT_DIR, "y_cvorig.npy"))
        ro = np.load(os.path.join(SPLIT_DIR, "r_cvorig.npy"))
        Xo_raw = scaler.inverse_transform(Xo)
        pac_o = np.array([str(x).split("_")[0] for x in ro])
        g_o = np.array([grupo[p] for p in pac_o])
    else:
        print("[AVISO] sem X_cvorig.npy: a avaliação 'real' usa os originais do X_train "
              "(prevalência do augment), como antes")
        Xo, yo, ro, Xo_raw, g_o = X[idx_av], y[idx_av], r_av, X_raw[idx_av], g[idx_av]
        pac_o = pac[idx_av]
    yo_nomes = nomes[yo]
    sem_mp_o = ~np.isin(pac_o, list(REGISTROS_MARCAPASSO))

    # Correção do prior: delta de cada grupo de fora calculado SEM ele.
    deltas = [delta_prior(yo[g_o != k], y[g != k], C) for k in range(N_GRUPOS)]
    D_o = np.stack([deltas[k] for k in g_o])            # (linhas de cv_orig, C)
    delta_full = delta_prior(yo, y, C)                   # fase 2: os 24 pacientes

    print(f"Fase 1 por validação cruzada: {N_GRUPOS} grupos de pacientes (os mesmos dos escores de Huang) "
          f"| {len(CANDIDATAS)} configurações x {len(SEMENTES)} semente(s) x {EPOCAS} épocas "
          f"| previsões guardadas nas épocas {CHECKPOINTS}")
    print("Avaliação (decide): TODOS os batimentos originais do MIT-BIH do grupo de fora, AAMI sem marcapasso")
    print("Avaliação antiga (só registro): os originais que estão no X_train (N cortado pelo augment)")
    print(f"{'grupo':<7}{'pacientes do MIT-BIH':<38}{'N antes':>9}{'N real':>8}{'S':>6}{'V':>6}{'F':>5}"
          f"{'L+R real':>10}  treino")
    for k in range(N_GRUPOS):
        pk = sorted({p for p in pac_o[g_o == k]}, key=int)
        n_antes = int(np.sum((g == k) & sem_mp & (y_nomes == "N")))
        cont = {c: int(np.sum((g_o == k) & sem_mp_o & (yo_nomes == c))) for c in ("N", "A", "V", "F", "L", "R")}
        print(f"{k:<7}{' '.join(pk):<38}{n_antes:>9}{cont['N']:>8}{cont['A']:>6}{cont['V']:>6}{cont['F']:>5}"
              f"{cont['L'] + cont['R']:>10}  {int(np.sum(g != k))}")
    print(f"total: {len(idx_av)} batimentos na avaliação antiga, {len(Xo)} na nova "
          f"({int(sem_mp_o.sum())} sem marcapasso)")
    print("Prior: log pi_real - log pi_treino (fase 2, 24 pacientes): "
          + " ".join(f"{c} {d:+.2f}" for c, d in zip(nomes, delta_full)), flush=True)

    def metr(lg, conj="real"):
        if conj == "real":
            return avaliar_aami(yo_nomes, nomes[lg.argmax(1)], ro)["sem_marcapasso"]
        return avaliar_aami(y_av, nomes[lg.argmax(1)], r_av)["sem_marcapasso"]

    def linha_metr(rs):
        c = lambda cl, k: float(np.mean([x["classes"][cl][k] for x in rs]))
        return {"f1": float(np.mean([x["macro_f1"] for x in rs])),
                "f1_dp": float(np.std([x["macro_f1"] for x in rs], ddof=1)) if len(rs) > 1 else float("nan"),
                "SeS": c("S", "Se"), "PS": c("S", "+P"), "SeV": c("V", "Se"), "PV": c("V", "+P"),
                "SeF": c("F", "Se"), "PF": c("F", "+P"), "acc": float(np.mean([x["acc"] for x in rs])),
                "fS": float(np.mean([x["cm"][:, 1].sum() - x["cm"][1, 1] for x in rs])),
                "fF": float(np.mean([x["cm"][:, 3].sum() - x["cm"][3, 3] for x in rs]))}

    def txt(m):
        return (f"macro-F1 {m['f1']:.1f}% | S {m['SeS']:.1f}/{m['PS']:.1f} | V {m['SeV']:.1f}/{m['PV']:.1f} "
                f"| F {m['SeF']:.1f}/{m['PF']:.1f} | falsos S {m['fS']:.0f}, falsos F {m['fF']:.0f}")

    # ---- XGBoost do benchmark na mesma validação cruzada (só registro) ----
    t0 = time.time()
    P_xgb_o = np.full((len(Xo), C), np.nan, dtype=np.float32)
    P_xgb_a = np.full((len(X), C), np.nan, dtype=np.float32)
    for k in range(N_GRUPOS):
        tr, te, ev = g != k, (g == k) & avaliar, g_o == k
        P = professor._ajustar_prever(X_raw[tr], y[tr], np.vstack([X_raw[te], Xo_raw[ev]]), C)
        P_xgb_a[te], P_xgb_o[ev] = P[:int(te.sum())], P[int(te.sum()):]
    lx_o, lx_a = np.log(P_xgb_o), np.log(P_xgb_a[idx_av])
    print(f"\nXGBoost ({professor.PARAMS_XGB}) na validação cruzada, só registro "
          f"({(time.time() - t0) / 60:.1f} min):")
    print(f"  avaliação antiga         : {txt(linha_metr([metr(lx_a, 'aug')]))}")
    print(f"  prevalência real         : {txt(linha_metr([metr(lx_o)]))}")
    for tau in GRADE_TAU[1:]:
        print(f"  prevalência real, tau {tau:.2f}: {txt(linha_metr([metr(lx_o + tau * D_o)]))}")

    # ---- professor (XGBoost) fora da amostra, se alguma candidata destila ----
    P_cv = None
    if any(destila(c) for c in CANDIDATAS):
        P_cv = professor.calcular(X, y, g, N_GRUPOS, C, com_cv=True)["cv"]

    L_aug, L_real, L_lim = {}, {}, {}     # (config, semente, época) -> logits fora da amostra
    params = {}
    for extra in CANDIDATAS:
        cfg = {**CONFIG_PADRAO, **extra}
        params[cfg["nome"]] = n_parametros(build_kan(X.shape[1], C, cfg))
        print(f"\n[{cfg['nome']}] hidden={cfg['hidden']} grid={cfg['grid']} pesos_fn={cfg.get('pesos_fn', True)} "
              f"perda={cfg.get('perda', 'combinada')} equilíbrio por paciente={cfg.get('equilibrio_pacientes', 0.0)} "
              f"destilação={cfg.get('destilacao_alfa', 0.0)} | {params[cfg['nome']]} parâmetros")
        for s in SEMENTES:
            La = {e: np.full((len(X), C), np.nan, dtype=np.float32) for e in CHECKPOINTS}
            Lr = {e: np.full((len(Xo), C), np.nan, dtype=np.float32) for e in CHECKPOINTS}
            Ll = {e: np.full((len(Xo), C), np.nan, dtype=np.float32) for e in CHECKPOINTS}
            for k in range(N_GRUPOS):
                tr, te, ev = g != k, (g == k) & avaliar, g_o == k
                sc = StandardScaler().fit(X_raw[tr])
                Xtr = torch.tensor(sc.transform(X_raw[tr]), dtype=torch.float32)
                ytr = torch.tensor(y[tr], dtype=torch.long)
                Xte = torch.tensor(sc.transform(X_raw[te]), dtype=torch.float32)
                Xev = torch.tensor(sc.transform(Xo_raw[ev]), dtype=torch.float32)

                def guardar(ep, model, Xtr=Xtr, Xte=Xte, Xev=Xev, te=te, ev=ev, La=La, Lr=Lr, Ll=Ll):
                    if ep in La:
                        with torch.no_grad():
                            La[ep][te] = model(Xte).numpy()
                            Lr[ep][ev] = model(Xev).numpy()
                        Ll[ep][ev] = logits_limitados(model, Xev, faixas_por_camada(model, Xtr)).numpy()

                t0 = time.time()
                treinar_kan(Xtr, ytr, cfg, list(nomes), EPOCAS, seed=s, imprimir_cada=0,
                            prefixo=f"   grupo {k} semente {s}", ao_fim_da_epoca=guardar,
                            p_prof=P_cv[k][tr] if destila(extra) else None, pacientes=pac[tr])
                ix = np.where(ev)[0]
                res = avaliar_aami(yo_nomes[ix], nomes[Lr[EPOCAS][ix].argmax(1)], ro[ix])["sem_marcapasso"]
                print(f"   grupo {k} semente {s}: {int(tr.sum())} treino, {int(ev.sum())} avaliados | "
                      f"época {EPOCAS}: macro-F1 AAMI {res['macro_f1']:.1f}% (prevalência real) | "
                      f"{(time.time() - t0) / 60:.1f} min", flush=True)
            for e in CHECKPOINTS:
                L_aug[(cfg["nome"], s, e)] = La[e][idx_av]
                L_real[(cfg["nome"], s, e)] = Lr[e]
                L_lim[(cfg["nome"], s, e)] = Ll[e]

    # ---- tabelas: configuração x época (média das sementes), nas duas avaliações ----
    def tabela(L, conj, titulo):
        linhas = []
        for extra in CANDIDATAS:
            nome = extra["nome"]
            for e in CHECKPOINTS:
                linhas.append({"config": nome, "epoca": e, "params": params[nome],
                               **linha_metr([metr(L[(nome, s, e)], conj) for s in SEMENTES])})
        print("\n" + "=" * 124)
        print(titulo)
        print(f"macro-F1 AAMI com N, S, V e F, sem marcapasso; média de {len(SEMENTES)} semente(s)")
        print("=" * 124)
        print(f"{'configuração':<32}{'parâm.':>8}{'época':>7}{'F1-AAMI':>9}{'Se S':>7}{'+P S':>7}{'Se V':>7}"
              f"{'+P V':>7}{'Se F':>7}{'+P F':>7}{'Acc':>7}{'falsos S':>10}{'falsos F':>10}")
        for l in linhas:
            print(f"{l['config']:<32}{l['params']:>8}{l['epoca']:>7}{l['f1']:>8.1f}%{l['SeS']:>7.1f}{l['PS']:>7.1f}"
                  f"{l['SeV']:>7.1f}{l['PV']:>7.1f}{l['SeF']:>7.1f}{l['PF']:>7.1f}{l['acc']:>7.1f}"
                  f"{l['fS']:>10.0f}{l['fF']:>10.0f}")
        return linhas

    tabela(L_aug, "aug", f"FASE 1 — AVALIAÇÃO ANTIGA, SÓ REGISTRO ({len(idx_av)} originais do X_train, N cortado)")
    linhas = tabela(L_real, "real", f"FASE 1 — VALIDAÇÃO CRUZADA COM A PREVALÊNCIA REAL ({len(Xo)} batimentos "
                                    f"originais; teste não usado) — DECIDE")
    tabela(L_lim, "real", "FASE 1 — PREVALÊNCIA REAL, COM EXTRAPOLAÇÃO CONSTANTE (só para a decisão 2)")

    # ---- 1. configuração e época ----
    extra_de = {c["nome"]: c for c in CANDIDATAS}
    sem = [l for l in linhas if not destila(extra_de[l["config"]])]
    com = [l for l in linhas if destila(extra_de[l["config"]])]
    pool = sem or com
    if sem and com:
        m_sem, m_com = max(sem, key=lambda l: l["f1"]), max(com, key=lambda l: l["f1"])
        ganho_d = m_com["f1"] - m_sem["f1"]
        pool = com if ganho_d >= GANHO_MIN_DESTILACAO else sem
        print(f"\nDestilação: {ganho_d:+.1f} ponto(s) -> {'ADOTADA' if pool is com else 'NÃO adotada'} "
              f"(regra: >= {GANHO_MIN_DESTILACAO:.0f})")
    melhor = max(l["f1"] for l in pool)
    empatadas = [l for l in pool if l["f1"] >= melhor - TOLERANCIA]
    menos = min(l["params"] for l in empatadas)
    esc = max((l for l in empatadas if l["params"] == menos), key=lambda l: l["f1"])
    ref = [l for l in pool if l["config"] == REFERENCIA]
    if ref and esc["config"] != REFERENCIA:
        ref_m = max(ref, key=lambda l: l["f1"])
        ganho_cfg = esc["f1"] - ref_m["f1"]
        print(f"\n'{esc['config']}' (época {esc['epoca']}, {esc['f1']:.1f}%) contra a referência "
              f"'{REFERENCIA}' (época {ref_m['epoca']}, {ref_m['f1']:.1f}%): {ganho_cfg:+.1f} -> "
              + ("SUBSTITUI a referência" if ganho_cfg >= GANHO_MIN_CONFIG else "fica a referência")
              + f" (regra: >= {GANHO_MIN_CONFIG:.0f})")
        if ganho_cfg < GANHO_MIN_CONFIG:
            esc = ref_m
    print(f"1. Configuração: '{esc['config']}' com {esc['epoca']} épocas "
          f"(macro-F1 AAMI com prevalência real = {esc['f1']:.1f}%, média de {len(SEMENTES)} semente(s))")
    chave = lambda s: (esc["config"], s, esc["epoca"])

    # ---- 2. extrapolação constante ----
    m_lim = linha_metr([metr(L_lim[chave(s)]) for s in SEMENTES])
    ganho_lim = m_lim["f1"] - esc["f1"]
    extrap = ganho_lim >= GANHO_MIN_EXTRAP
    print(f"2. Extrapolação constante: {m_lim['f1']:.1f}% contra {esc['f1']:.1f}% ({ganho_lim:+.1f}) -> "
          + ("ADOTADA" if extrap else "NÃO adotada") + f" (regra: >= {GANHO_MIN_EXTRAP:.0f})")
    print(f"   sem: {txt(linha_metr([metr(L_real[chave(s)]) for s in SEMENTES]))}")
    print(f"   com: {txt(m_lim)}")
    BASE = L_lim if extrap else L_real

    # ---- 3. comitê ----
    comite, f1_comite = 1, None
    f1_soz = float(np.mean([metr(BASE[chave(s)])["macro_f1"] for s in SEMENTES]))
    if len(SEMENTES) >= 2:
        print(f"\nComitê ({len(SEMENTES)} KANs, média dos logits) na melhor época de cada configuração "
              f"(prevalência real, sem extrapolação constante):")
        print(f"{'configuração':<32}{'época':>7}{'sozinhos':>10}{'comitê':>9}{'ganho':>8}")
        for extra in CANDIDATAS:
            lb = max((l for l in linhas if l["config"] == extra["nome"]), key=lambda l: l["f1"])
            lc = metr(np.mean([L_real[(lb["config"], s, lb["epoca"])] for s in SEMENTES], axis=0))
            print(f"{lb['config']:<32}{lb['epoca']:>7}{lb['f1']:>9.1f}%{lc['macro_f1']:>8.1f}%"
                  f"{lc['macro_f1'] - lb['f1']:>+8.1f}")
        f1_comite = metr(np.mean([BASE[chave(s)] for s in SEMENTES], axis=0))["macro_f1"]
        ganho_c = f1_comite - f1_soz
        comite = 3 if ganho_c >= GANHO_MIN_COMITE else 1
        print(f"3. Comitê na escolhida: {f1_comite:.1f}% contra {f1_soz:.1f}% sozinhos ({ganho_c:+.1f}) -> "
              + ("comitê de 3 ADOTADO" if comite == 3 else "NÃO adotado") + f" (regra: >= {GANHO_MIN_COMITE:.0f})")

    lgs = [BASE[chave(s)] for s in SEMENTES]
    if comite > 1:
        lgs = [np.mean(lgs, axis=0)]
    iA, iF = int(np.where(nomes == "A")[0][0]), int(np.where(nomes == "F")[0][0])

    def aval(tau, bS=0.0, bF=0.0):
        ms = []
        for lg in lgs:
            l2 = lg + tau * D_o
            l2[:, iA] += bS
            l2[:, iF] += bF
            ms.append(metr(l2))
        return {"tau": tau, "bS": bS, "bF": bF, **linha_metr(ms)}

    # ---- 4. correção do prior ----
    grade_t = [aval(t) for t in GRADE_TAU]
    print(f"\n4. Correção do prior (logits + tau * delta do grupo), "
          f"'{esc['config']}' época {esc['epoca']}, prevalência real:")
    print(f"{'tau':>6}{'F1-AAMI':>9}{'Se S':>7}{'+P S':>7}{'Se V':>7}{'+P V':>7}{'Se F':>7}{'+P F':>7}"
          f"{'falsos S':>10}{'falsos F':>10}")
    for d in grade_t:
        print(f"{d['tau']:>6.2f}{d['f1']:>8.1f}%{d['SeS']:>7.1f}{d['PS']:>7.1f}{d['SeV']:>7.1f}{d['PV']:>7.1f}"
              f"{d['SeF']:>7.1f}{d['PF']:>7.1f}{d['fS']:>10.0f}{d['fF']:>10.0f}")
    t0d = grade_t[0]
    top_t = max(grade_t, key=lambda d: (round(d["f1"], 6), -d["tau"]))
    ganho_t = top_t["f1"] - t0d["f1"]
    tau = top_t["tau"] if ganho_t >= GANHO_MIN_PRIOR else 0.0
    print(f"   tau = {tau:.2f} " + ("ADOTADO" if tau else f"(nenhum: o melhor, {top_t['tau']:.2f}, sobe "
                                                    f"{ganho_t:+.1f})") + f" (regra: >= {GANHO_MIN_PRIOR:.0f})")

    # ---- 5. ponto de operação de S e F, em cima do que foi adotado ----
    grade = [aval(tau, bS, bF) for bS in GRADE_S for bF in GRADE_F]
    zero = next(d for d in grade if d["bS"] == 0.0 and d["bF"] == 0.0)
    top = max(grade, key=lambda d: (round(d["f1"], 6), -(abs(d["bS"]) + abs(d["bF"]))))
    print(f"\n5. Ponto de operação (logits de S e F), com tau = {tau:.2f}:")
    print(f"{'b_S':>6}{'b_F':>6}{'F1-AAMI':>9}{'Se S':>7}{'+P S':>7}{'Se F':>7}{'+P F':>7}{'falsos S':>10}{'falsos F':>10}")
    vistos = sorted(grade, key=lambda d: -d["f1"])[:8]
    for d in ([zero] + [v for v in vistos if v is not zero]):
        print(f"{d['bS']:>6.1f}{d['bF']:>6.1f}{d['f1']:>8.1f}%{d['SeS']:>7.1f}{d['PS']:>7.1f}"
              f"{d['SeF']:>7.1f}{d['PF']:>7.1f}{d['fS']:>10.0f}{d['fF']:>10.0f}")
    ganho = top["f1"] - zero["f1"]
    if ganho >= GANHO_MIN_AJUSTE:
        bS, bF = top["bS"], top["bF"]
        print(f"   ajuste ADOTADO: b_S = {bS:+.1f}, b_F = {bF:+.1f} (+{ganho:.1f}; regra: >= {GANHO_MIN_AJUSTE:.0f})")
    else:
        bS = bF = 0.0
        print(f"   ajuste NÃO adotado: o melhor (b_S = {top['bS']:+.1f}, b_F = {top['bF']:+.1f}) sobe "
              f"{ganho:+.1f} (regra: >= {GANHO_MIN_AJUSTE:.0f})")

    final = aval(tau, bS, bF)
    print(f"\nKAN adotado na validação cruzada (prevalência real): {txt(final)}")
    print(f"XGBoost na mesma avaliação, tau = 0      : {txt(linha_metr([metr(lx_o)]))}")
    if tau:
        print(f"XGBoost na mesma avaliação, tau = {tau:.2f}   : {txt(linha_metr([metr(lx_o + tau * D_o)]))}")

    melhores = {extra["nome"]: int(max((l for l in linhas if l["config"] == extra["nome"]),
                                       key=lambda l: l["f1"])["epoca"]) for extra in CANDIDATAS}
    cfg = {**CONFIG_PADRAO, **extra_de[esc["config"]], "epocas": int(esc["epoca"]),
           "selecao": f"validação cruzada com prevalência real ({N_GRUPOS} grupos, sementes {SEMENTES})",
           "macro_f1_aami_cv": round(esc["f1"], 2),
           "extrapolacao_constante": bool(extrap),
           "comite": comite,
           "macro_f1_aami_cv_comite": None if f1_comite is None else round(f1_comite, 2),
           "tau_prior": tau, "delta_prior": [float(v) for v in delta_full],
           "ajuste_logit_S": bS, "ajuste_logit_F": bF,
           "macro_f1_aami_cv_final": round(final["f1"], 2),
           "cv_melhores": melhores}
    salvar_config(cfg)
    print(f"Salva em {HEADERS}/kan_config.json — a fase 2 retreina com os 24 pacientes.")


if __name__ == "__main__":
    main()
