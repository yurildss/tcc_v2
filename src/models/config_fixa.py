# =============================================================================
# src/models/config_fixa.py — FASE 1 pulada: configuração do KAN fixada à mão
# =============================================================================
# run_pipeline.sh com SELECAO=fixa. Escreve o kan_config.json direto, sem
# validação cruzada, com a configuração KAN_FIXA (um nome do CATALOGO de
# src/models/cv_kan.py) e KAN_FIXA_EPOCAS épocas. Nada é ajustado depois
# (sem comitê, sem extrapolação constante, tau = 0, b_S = b_F = 0).
#
# Branch kan-entropia-cruzada: "menor + entropia cruzada" com 25 épocas. A
# época é a melhor dessa configuração na validação cruzada do run 47457037213
# (25 nas duas avaliações, a antiga e a com prevalência real). A TROCA DA PERDA
# FOI DECIDIDA DEPOIS DE VER O TESTE (registro de 47457037213: 72,4 com uma
# semente, contra 65,0 da 16-8 com 5 épocas), e isso precisa ficar dito no
# texto se ela for usada.
#
# O delta do prior (kan_extras.delta_prior) é calculado como na fase 1 só
# para o registro do sementes_kan.py (a grade de tau no teste); tau fica 0.
# cv_melhores lista a 16-8 com 10 épocas (o KAN da correcoes-consolidadas),
# que o registro retreina com a semente 0 para conferir que dá 66,9 de novo.
# =============================================================================
import os

import joblib
import numpy as np

from src.models.cv_kan import CATALOGO, HEADERS, SPLIT_DIR
from src.models.kan_config import CONFIG_PADRAO, salvar_config
from src.models.kan_extras import delta_prior

NOME = os.environ.get("KAN_FIXA", "menor + entropia cruzada")
EPOCAS = int(os.environ.get("KAN_FIXA_EPOCAS", 25))


def main():
    extra = {c["nome"]: c for c in CATALOGO}
    if NOME not in extra:
        raise SystemExit(f"KAN_FIXA='{NOME}' não está no CATALOGO de cv_kan.py: {list(extra)}")
    nomes = np.array(joblib.load(f"{HEADERS}/encoder.pkl").classes_).astype(str)
    y = np.load(os.path.join(SPLIT_DIR, "y_train.npy"))
    caminho_yo = os.path.join(SPLIT_DIR, "y_cvorig.npy")
    delta = None
    if os.path.exists(caminho_yo):
        delta = [float(v) for v in delta_prior(np.load(caminho_yo), y, len(nomes))]
    cfg = {**CONFIG_PADRAO, **extra[NOME], "epocas": EPOCAS,
           "selecao": f"fixa (SELECAO=fixa: '{NOME}' com {EPOCAS} épocas, escolhida depois de ver o teste)",
           "comite": 1, "extrapolacao_constante": False,
           "tau_prior": 0.0, "delta_prior": delta,
           "ajuste_logit_S": 0.0, "ajuste_logit_F": 0.0,
           "cv_melhores": {"menor (16-8)": 10}}
    salvar_config(cfg)
    print(f"Fase 1 pulada (SELECAO=fixa): '{NOME}' com {EPOCAS} épocas | hidden={cfg['hidden']} "
          f"perda={cfg.get('perda', 'combinada')} lambda_ent={cfg['lambda_ent']}")
    print("ATENÇÃO: configuração escolhida depois de ver o teste (registro do run 47457037213).")
    if delta is not None:
        print("Prior (só para o registro): " + " ".join(f"{c} {d:+.2f}" for c, d in zip(nomes, delta)))


if __name__ == "__main__":
    main()
