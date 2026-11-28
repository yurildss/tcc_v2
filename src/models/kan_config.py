# =============================================================================
# src/models/kan_config.py — configuração única do KAN
# =============================================================================
# A configuração (arquitetura + hiperparâmetros de treino) é escolhida na
# fase 1 (src/models/selecao_kan.py) com os pacientes de validação e salva em
# CONFIG_PATH. O treino final, o benchmark e a exportação leem dali, então
# todos usam exatamente o mesmo modelo.
# =============================================================================
import json
import os

from kan import KAN

CONFIG_PATH = "firmware/generated_headers/kan_config.json"

# Configuração original do TCC (usada se a fase 1 não tiver rodado)
CONFIG_PADRAO = {
    "nome": "base",
    "hidden": [32, 16],         # 46 -> 32 -> 16 -> 8
    "grid": 5,
    "k": 3,
    "lr": 1e-3,
    "batch_size": 512,
    "lambda_l1": 1e-4,
    "lambda_l2": 1e-4,
    "lambda_ent": 5e-3,         # soma a entropia das previsões (incentiva confiança)
    "pesos_fn": True,           # pesos de classe derivados de falsos negativos observados
    "epocas": 50,               # na fase final: nº de épocas escolhido na fase 1
}

# Mantidos por compatibilidade com código que ainda importa estes nomes
KAN_HIDDEN = CONFIG_PADRAO["hidden"]
KAN_GRID   = CONFIG_PADRAO["grid"]
KAN_K      = CONFIG_PADRAO["k"]


def carregar_config(path=CONFIG_PATH):
    cfg = dict(CONFIG_PADRAO)
    if os.path.exists(path):
        with open(path) as f:
            cfg.update(json.load(f))
    return cfg


def salvar_config(cfg, path=CONFIG_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(cfg, f, indent=2)


def build_kan(n_in, n_out, cfg=None, fast=True, seed=1):
    """Cria o KAN com a configuração escolhida (ou a padrão).

    fast=True liga model.speed() do pykan: desativa o ramo simbólico (que fica
    zerado e não contribui para a saída) e o salvamento das ativações a cada
    forward. A saída é idêntica e o treino fica ~35x mais rápido.
    auto_save=False evita checkpoints em ./model a cada operação.
    """
    cfg = cfg or carregar_config()
    model = KAN(width=[n_in] + list(cfg["hidden"]) + [n_out], grid=cfg["grid"], k=cfg["k"],
                auto_save=False, seed=seed)
    if fast:
        model.speed()
    return model
