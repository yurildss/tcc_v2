# =============================================================================
# src/models/kan_extras.py — pós-processamentos do KAN testados na fase 1
# =============================================================================
# Nenhum deles muda o treino: atuam sobre um KAN já treinado. Por isso a
# validação cruzada (src/models/cv_kan.py) mede os dois sem treinar de novo.
#
# 1) Correção do prior das classes (Saerens, Latinne e Decaestecker, 2002;
#    Menon et al., 2021). O treino tem as proporções do augment (METAS em
#    src/data/augment.py: N, L e R somam 46%, F 7%); um registro real do MIT-BIH
#    tem ~89% de N (com L e R) e menos de 1% de F. Um classificador treinado
#    nas proporções do augment "espera" F e S muito mais vezes do que eles
#    aparecem, o que vira alarme falso. A correção soma aos logits
#        tau * [log pi_real(c) - log pi_treino(c)]
#    com pi_real = proporção das classes nos batimentos ORIGINAIS dos
#    pacientes de treino do MIT-BIH (cv_orig) e pi_treino = proporção no
#    X_train (com augment). tau = 0 não muda nada; tau = 1 é a correção
#    completa da teoria (a decisão de Bayes sob o prior real, se o modelo fosse
#    calibrado). Contagens com +1 (classe ausente não vira log 0). No ESP32 é
#    só um vetor de 8 números somado à saída (ou ao bias da última camada).
#
# 2) Extrapolação constante. Fora da grade, a parte spline de cada aresta vale
#    0 e sobra o termo base, silu(x), que cresce sem limite: um valor que o
#    treino nunca mostrou empurra o logit para longe (o KAN extrapola). Uma
#    árvore não faz isso: fora da faixa vista ela repete a última folha. Aqui a
#    entrada de cada camada é presa ao mínimo e ao máximo que ela teve nos
#    dados de treino; dentro dessa faixa nada muda (as previsões do treino são
#    idênticas). No ESP32 seriam 2 comparações por entrada de cada camada.
# =============================================================================
import numpy as np
import torch


# ---------------------------------------------------------------- prior
def delta_prior(y_real, y_treino, n_classes):
    """log pi_real - log pi_treino, por classe (vetor de n_classes)."""
    cr = np.bincount(np.asarray(y_real), minlength=n_classes).astype(float) + 1.0
    ct = np.bincount(np.asarray(y_treino), minlength=n_classes).astype(float) + 1.0
    return np.log(cr / cr.sum()) - np.log(ct / ct.sum())


def vetor_ajuste(cfg, nomes):
    """Vetor somado aos logits do KAN final pelo que a fase 1 adotou: tau * delta
    do prior + b_S no logit de A + b_F no de F. None se nada foi adotado."""
    nomes = [str(c) for c in nomes]
    v = np.zeros(len(nomes))
    tau = float(cfg.get("tau_prior", 0.0))
    if tau and cfg.get("delta_prior") is not None:
        v += tau * np.asarray(cfg["delta_prior"], dtype=float)
    v[nomes.index("A")] += float(cfg.get("ajuste_logit_S", 0.0))
    v[nomes.index("F")] += float(cfg.get("ajuste_logit_F", 0.0))
    return v if np.any(v != 0) else None


# ---------------------------------------------------------------- extrapolação
def faixas_por_camada(model, X):
    """[(mín, máx)] da entrada de cada camada do KAN nos dados X (o treino)."""
    faixas = []

    def guardar(mod, inp):
        x = inp[0]
        faixas.append((x.min(0).values.detach().clone(), x.max(0).values.detach().clone()))

    ganchos = [camada.register_forward_pre_hook(guardar) for camada in model.act_fun]
    try:
        with torch.no_grad():
            model(X)
    finally:
        for h in ganchos:
            h.remove()
    return faixas


def logits_limitados(model, X, faixas):
    """Forward do KAN com a entrada de cada camada presa à faixa do treino."""
    def prender(lo, hi):
        return lambda mod, inp: (torch.maximum(torch.minimum(inp[0], hi), lo),) + tuple(inp[1:])

    ganchos = [camada.register_forward_pre_hook(prender(lo, hi))
               for camada, (lo, hi) in zip(model.act_fun, faixas)]
    try:
        with torch.no_grad():
            return model(X)
    finally:
        for h in ganchos:
            h.remove()


def logits_finais(model, X, cfg, nomes, X_treino=None):
    """Logits do KAN com o que a fase 1 adotou (extrapolação constante e/ou o
    vetor de ajuste). X_treino é necessário com a extrapolação constante."""
    model.eval()
    if cfg.get("extrapolacao_constante"):
        assert X_treino is not None, "extrapolação constante sem os dados de treino"
        out = logits_limitados(model, X, faixas_por_camada(model, X_treino))
    else:
        with torch.no_grad():
            out = model(X)
    v = vetor_ajuste(cfg, nomes)
    if v is not None:
        out = out + torch.as_tensor(v, dtype=out.dtype)
    return out
