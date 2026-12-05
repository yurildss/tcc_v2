# =============================================================================
# src/models/kan_treino.py — treino do KAN (usado nas duas fases)
# =============================================================================
#   Fase 1 (selecao_kan.py): treina cada configuração nos 20 pacientes de
#     treino e escolhe a época pelo macro-F1 AAMI nos 4 pacientes de validação.
#   Fase 2 (train_custom.py): retreina a configuração escolhida, do zero, com
#     os 24 pacientes (treino + validação) pelo nº de épocas escolhido.
# As funções de perda são as do treino original (F-beta + focal + BCE, com
# pesos de classe derivados de falsos negativos observados num piloto).
# Destilação (cfg["destilacao_alfa"] > 0): a perda vira
#   (1 - alfa) * perda original + alfa * T² * KL(professor || KAN) + regularização,
# com as probabilidades do XGBoost fora da amostra (src/models/professor.py).
# Com alfa = 0 (ou ausente) a perda e a ordem dos lotes são as de sempre.
# =============================================================================
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.analysis.aami import macro_f1_aami
from src.models.kan_config import build_kan

BETA             = 2.0
LABEL_SMOOTH     = 0.1
W_FBETA          = 0.34
W_FOCAL          = 0.33
W_BCE            = 0.33
# Grade das B-splines. O pykan cria a grade em [-1, 1]; fora dela a spline
# fica incompleta (e é zero além de ±2,2 com grid=5, k=3), sobrando só o termo
# base (SiLU). Antes a grade só era atualizada quando a época era múltipla de
# 50, ou seja, nunca nos treinos de 10 a 40 épocas. Agora ela é ajustada aos
# dados (quantis das ativações de cada camada) no início das épocas listadas
# em GRID_EPOCAS, como o fit() do pykan faz no começo do treino. A mesma
# agenda vale nas fases 1 e 2 (a época escolhida é sempre >= 10).
#   GRID_EPOCAS=""  -> nunca atualiza (para comparar com o comportamento antigo
#                      nos treinos curtos)
GRID_EPOCAS = {int(e) for e in os.environ.get("GRID_EPOCAS", "1,2,3,4,5").split(",") if e.strip()}

# Escolha da época na validação (fase 1). Com só 4 pacientes de validação a
# curva oscila; o máximo bruto caía num pico isolado logo no início (época 3)
# e gerava um modelo subtreinado. Agora:
#   - a curva é suavizada por média móvel centrada de JANELA_SUAVE épocas;
#   - só épocas >= EPOCA_MINIMA podem ser escolhidas;
#   - classes com menos de MIN_BAT_VAL batimentos na validação ficam fora do
#     macro-F1 (F tem só 16 nos pacientes de validação: ruído puro).
JANELA_SUAVE = 5
EPOCA_MINIMA = 10
MIN_BAT_VAL  = 50
LR_PATIENCE      = 30
LR_FACTOR        = 0.5
LR_MIN           = 1e-5

# ---- Reprodutibilidade. Com a mesma entrada, dois runs do KAN divergiram já
#      na 3ª casa decimal da época 1 (soma em ponto flutuante com várias
#      threads), e a seleção escolheu outra época (24 x 38): ~3 pontos de
#      macro-F1 AAMI de diferença. Fixa o nº de threads, liga os algoritmos
#      determinísticos do PyTorch e registra a CPU no log. MKL_CBWR e
#      OMP/MKL_NUM_THREADS são exportados em scripts/run_pipeline.sh (precisam
#      existir antes de importar o torch).
KAN_THREADS = int(os.environ.get("KAN_THREADS", "4"))


def configurar_determinismo(prefixo=""):
    torch.set_num_threads(KAN_THREADS)
    torch.use_deterministic_algorithms(True)
    cpu = "?"
    try:
        with open("/proc/cpuinfo") as f:
            cpu = next((l.split(":", 1)[1].strip() for l in f if l.startswith("model name")), "?")
    except OSError:
        pass
    print(f"{prefixo}determinismo: threads={torch.get_num_threads()} (cpu_count={os.cpu_count()}) "
          f"| MKL_CBWR={os.environ.get('MKL_CBWR', '-')} | torch {torch.__version__} | CPU: {cpu}",
          flush=True)


FN_OBSERVADOS = {
    0: 26, 1:21, 2:13, 3:11, 4:4, 5:12, 6:8, 7:14
}

GAMMA_POR_CLASSE = [3.0,2.5,2.0,2.0,1.0,2.0,1.5,2.5]

def weights_from_fn(fn_dict, num_classes):
    w = np.ones(num_classes, dtype=np.float32)
    for cls_idx, fn in fn_dict.items():
        w[cls_idx] = 1.0 + fn / 100.0
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)



class FBetaLoss(nn.Module):
    def __init__(self, num_classes, beta=2.0, smoothing=0.1, weight=None):
        super().__init__()
        self.num_classes = num_classes
        self.beta2       = beta ** 2
        self.smoothing   = smoothing
        self.register_buffer('weight', weight)

    def forward(self, logits, targets):
        B, C = logits.shape
        prob = F.softmax(logits, dim=1)
        y = torch.zeros_like(prob)
        y.scatter_(1, targets.unsqueeze(1), 1.0)
        y = y * (1.0 - self.smoothing) + self.smoothing / C
        tp = (prob * y).sum(dim=0)
        fp = (prob * (1.0 - y)).sum(dim=0)
        fn = ((1.0 - prob) * y).sum(dim=0)
        num   = (1.0 + self.beta2) * tp
        denom = (1.0 + self.beta2) * tp + self.beta2 * fn + fp + 1e-8
        f_beta = num / denom
        if self.weight is not None:
            f_beta = f_beta * self.weight
        return 1.0 - f_beta.mean()


class FocalLossPerClass(nn.Module):
    def __init__(self, num_classes, gamma_per_class, smoothing=0.1, weight=None):
        super().__init__()
        self.num_classes = num_classes
        self.smoothing   = smoothing
        self.register_buffer('gamma',  torch.tensor(gamma_per_class, dtype=torch.float32))
        self.register_buffer('weight', weight)

    def forward(self, logits, targets):
        B, C = logits.shape
        y_smooth = torch.full((B, C), self.smoothing / C, device=logits.device)
        y_smooth.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing + self.smoothing / C)
        log_prob = F.log_softmax(logits, dim=1)
        prob     = torch.exp(log_prob)
        p_t = prob.gather(1, targets.unsqueeze(1)).squeeze(1)
        gamma_t = self.gamma[targets]
        focal_factor = (1.0 - p_t) ** gamma_t
        ce           = -(y_smooth * log_prob).sum(dim=1)
        loss         = focal_factor * ce
        if self.weight is not None:
            loss = loss * self.weight[targets]
        return loss.mean()


class BCEMulticlassLoss(nn.Module):
    def __init__(self, num_classes, smoothing=0.1, weight=None):
        super().__init__()
        self.num_classes = num_classes
        self.smoothing   = smoothing
        self.register_buffer('weight', weight)

    def forward(self, logits, targets):
        B, C = logits.shape
        y_onehot = torch.zeros(B, C, device=logits.device)
        y_onehot.scatter_(1, targets.unsqueeze(1), 1.0)
        y_smooth = y_onehot * (1.0 - self.smoothing) + self.smoothing / C
        bce_per_sample_class = F.binary_cross_entropy_with_logits(
            logits,
            y_smooth,
            reduction='none',
        )
        if self.weight is not None:
            bce_per_sample_class = bce_per_sample_class * self.weight.unsqueeze(0)
        return bce_per_sample_class.mean()


def spline_l1_loss(model):
    l1 = torch.tensor(0.0)
    for layer in model.act_fun:
        l1 = l1 + layer.coef.abs().mean()
    return l1

def spline_l2_loss(model):
    l2 = torch.tensor(0.0)
    for layer in model.act_fun:
        l2 = l2 + (layer.coef ** 2).mean()
    return l2

def entropy_reg_loss(logits):
    prob     = F.softmax(logits, dim=1)
    log_prob = F.log_softmax(logits, dim=1)
    return -(prob * log_prob).sum(dim=1).mean()


def destilacao_loss(logits, p_prof, T):
    """KL(professor || KAN) com temperatura T, escalada por T² (Hinton et al.,
    2015). p_prof: probabilidades do professor (já com piso, somando 1)."""
    alvo = p_prof ** (1.0 / T) if T != 1.0 else p_prof
    alvo = alvo / alvo.sum(dim=1, keepdim=True)
    return F.kl_div(F.log_softmax(logits / T, dim=1), alvo, reduction="batchmean") * (T * T)


def construir_perda(cfg, num_classes):
    if cfg.get("perda") == "ce":
        # Entropia cruzada simples, sem pesos, sem label smoothing e sem F-beta
        # ou focal: testa se a perda orientada à sensibilidade é o que gera os
        # alarmes falsos (a regularização das splines continua a mesma).
        def perda_ce(logits, targets, model, p_prof=None):
            assert p_prof is None, "perda 'ce' sem destilação"
            l_reg = (spline_l1_loss(model) * cfg["lambda_l1"] + spline_l2_loss(model) * cfg["lambda_l2"]
                     + entropy_reg_loss(logits) * cfg["lambda_ent"])
            return F.cross_entropy(logits, targets) + l_reg
        return perda_ce
    w = weights_from_fn(FN_OBSERVADOS, num_classes) if cfg.get("pesos_fn", True) else None
    fbeta = FBetaLoss(num_classes, beta=BETA, smoothing=LABEL_SMOOTH, weight=w)
    focal = FocalLossPerClass(num_classes, gamma_per_class=GAMMA_POR_CLASSE,
                              smoothing=LABEL_SMOOTH, weight=w)
    bce   = BCEMulticlassLoss(num_classes, smoothing=LABEL_SMOOTH, weight=w)
    alfa  = float(cfg.get("destilacao_alfa", 0.0))
    T     = float(cfg.get("destilacao_T", 1.0))

    def total_loss(logits, targets, model, p_prof=None):
        l_main = (W_FBETA * fbeta(logits, targets) + W_FOCAL * focal(logits, targets)
                  + W_BCE * bce(logits, targets))
        l_reg  = (spline_l1_loss(model) * cfg["lambda_l1"] + spline_l2_loss(model) * cfg["lambda_l2"]
                  + entropy_reg_loss(logits) * cfg["lambda_ent"])
        if p_prof is None:          # sem destilação: exatamente a perda de sempre
            return l_main + l_reg
        return (1.0 - alfa) * l_main + alfa * destilacao_loss(logits, p_prof, T) + l_reg
    return total_loss


def pesos_por_paciente(y, pacientes, alfa):
    """Peso de amostragem de cada linha: n(paciente, classe) ** -alfa, depois
    normalizado para que cada classe mantenha o seu total (o equilíbrio entre
    classes do augment não muda). alfa = 0: igual ao sorteio de sempre;
    alfa = 1: dentro de cada classe, todos os pacientes pesam o mesmo;
    alfa = 0,5: o peso de um paciente cresce com a raiz do nº de batimentos
    dele (o 208, com 374 dos 414 F originais e os sintéticos derivados deles,
    deixa de dominar a classe)."""
    y = np.asarray(y)
    pac = np.array([str(p).split("_")[0] for p in pacientes])
    chave = np.char.add(np.char.add(y.astype(str), "|"), pac)
    _, inv, cont = np.unique(chave, return_inverse=True, return_counts=True)
    w = cont[inv].astype(np.float64) ** (-alfa)
    for c in np.unique(y):
        m = y == c
        w[m] *= m.sum() / w[m].sum()
    return w


def treinar_kan(X_tr, y_tr, cfg, class_names, epocas, X_val=None, y_val=None,
                seed=0, imprimir_cada=10, prefixo="", ao_fim_da_epoca=None, p_prof=None,
                pacientes=None):
    """Treina um KAN. Com X_val: guarda o estado da época de maior macro-F1
    AAMI na validação. Sem X_val: devolve o estado da última época.
    ao_fim_da_epoca(ep, model): chamada no fim de cada época, com o modelo em
    modo de avaliação (a validação cruzada guarda as previsões fora da amostra
    aqui); não muda o treino.
    p_prof: probabilidades do professor para cada linha de X_tr (obrigatórias
    quando cfg["destilacao_alfa"] > 0; ver src/models/professor.py).

    Retorna dict com model (no estado escolhido), best_epoch, best_f1, history.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    nomes = np.array(class_names).astype(str)
    num_classes = len(class_names)

    # seed muda a ordem dos lotes e, com 1 + seed, a inicialização do pykan
    # (seed=0 dá o mesmo modelo de sempre: build_kan usava seed=1 fixo).
    model = build_kan(X_tr.shape[1], num_classes, cfg, seed=1 + seed)
    perda = construir_perda(cfg, num_classes)
    opt   = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    usa_val = X_val is not None
    sched = (torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", patience=LR_PATIENCE,
                                                        factor=LR_FACTOR, min_lr=LR_MIN)
             if usa_val else None)
    destila = float(cfg.get("destilacao_alfa", 0.0)) > 0
    if destila:
        assert p_prof is not None and len(p_prof) == len(X_tr), "destilação sem probabilidades do professor"
        p_prof = torch.as_tensor(np.asarray(p_prof), dtype=torch.float32)
        tensores = (X_tr, y_tr, p_prof)
    else:
        tensores = (X_tr, y_tr)     # a ordem dos lotes é a mesma nos dois casos
    alfa_pac = float(cfg.get("equilibrio_pacientes", 0.0))
    if alfa_pac > 0:
        # Sorteio com reposição pelos pesos por paciente (pesos_por_paciente);
        # cada época tem o mesmo nº de linhas que o treino.
        assert pacientes is not None and len(pacientes) == len(X_tr), "equilíbrio sem os pacientes"
        w = pesos_por_paciente(y_tr.numpy(), pacientes, alfa_pac)
        amostrador = torch.utils.data.WeightedRandomSampler(
            torch.as_tensor(w, dtype=torch.double), num_samples=len(X_tr), replacement=True,
            generator=torch.Generator().manual_seed(seed))
        loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(*tensores),
                                             batch_size=cfg["batch_size"], sampler=amostrador)
    else:
        loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(*tensores),
                                             batch_size=cfg["batch_size"], shuffle=True,
                                             generator=torch.Generator().manual_seed(seed))
    y_val_nomes = nomes[y_val.numpy()] if usa_val else None

    hist = {"epoch": [], "train_loss": [], "train_acc": [], "val_acc": [], "val_f1_aami": [],
            "val_se_S": [], "val_se_V": [], "val_falsos_F": []}
    estados = []          # estado de cada época (fase 1), para restaurar a escolhida

    for ep in range(1, epocas + 1):
        if ep in GRID_EPOCAS:
            model.train()
            with torch.no_grad():
                model.update_grid(X_tr)
                # O pykan monta a grade nova como fatia (view) de tensores do
                # tamanho do treino: sem cópia, o state_dict salvo arrasta esses
                # tensores inteiros (o .pt ia de 72 KB para ~188 MB). As
                # ativações guardadas pelo get_act também não são necessárias.
                for t in list(model.parameters()) + list(model.buffers()):
                    t.data = t.data.clone()
                model.cache_data = None
                model.acts = []
        model.train()
        soma, nb = 0.0, 0
        for lote in loader:
            xb, yb = lote[0], lote[1]
            opt.zero_grad()
            loss = (perda(model(xb), yb, model, p_prof=lote[2]) if destila
                    else perda(model(xb), yb, model))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            soma += loss.item(); nb += 1

        model.eval()
        with torch.no_grad():
            tr_acc = (torch.argmax(model(X_tr), 1) == y_tr).float().mean().item()
            if usa_val:
                pv = torch.argmax(model(X_val), 1)
                v_acc = (pv == y_val).float().mean().item()
                v_f1, v_aami = macro_f1_aami(y_val_nomes, nomes[pv.numpy()],
                                             min_batimentos=MIN_BAT_VAL)
        hist["epoch"].append(ep); hist["train_loss"].append(soma / nb); hist["train_acc"].append(tr_acc)
        if usa_val:
            hist["val_acc"].append(v_acc); hist["val_f1_aami"].append(v_f1)
            hist["val_se_S"].append(v_aami.get("S", {}).get("Se", float("nan")))
            hist["val_se_V"].append(v_aami.get("V", {}).get("Se", float("nan")))
            # Só registro: a validação tem 16 F, então o macro-F1 da seleção deixa
            # o F de fora e não vê os alarmes falsos de F (N, S, V previstos como F).
            hist["val_falsos_F"].append(int(np.sum((nomes[pv.numpy()] == "F") & (y_val_nomes != "F"))))
            sched.step(v_f1)
            estados.append({k: v.detach().clone() for k, v in model.state_dict().items()})
        if ao_fim_da_epoca is not None:
            ao_fim_da_epoca(ep, model)
        if ep == 1:
            print(f"{prefixo}      [impressão digital] loss época 1 = {soma / nb:.10f}", flush=True)
        if imprimir_cada and (ep == 1 or ep % imprimir_cada == 0 or ep == epocas):
            linha = f"{prefixo}{ep:>5} | loss {soma / nb:.4f} | acc treino {tr_acc * 100:6.2f}%"
            if usa_val:
                linha += (f" | acc val {v_acc * 100:6.2f}% | F1-AAMI val {v_f1:5.1f}%"
                          f" | Se S {hist['val_se_S'][-1]:5.1f}% | Se V {hist['val_se_V'][-1]:5.1f}%"
                          f" | falsos F {hist['val_falsos_F'][-1]:4d}")
            print(linha, flush=True)

    if not usa_val:
        return {"model": model, "best_epoch": epocas, "best_f1": None, "history": hist}

    suave = curva_suavizada(hist["val_f1_aami"], JANELA_SUAVE)
    hist["val_f1_suave"] = suave
    candidatas = [i for i in range(len(suave)) if i + 1 >= min(EPOCA_MINIMA, epocas)]
    i_best = max(candidatas, key=lambda i: suave[i])
    model.load_state_dict(estados[i_best])
    print(f"{prefixo}época escolhida: {i_best + 1} | macro-F1 AAMI suavizado {suave[i_best]:.1f}% "
          f"(bruto nessa época {hist['val_f1_aami'][i_best]:.1f}%; máximo bruto "
          f"{max(hist['val_f1_aami']):.1f}% na época {int(np.argmax(hist['val_f1_aami'])) + 1})")
    return {"model": model, "best_epoch": i_best + 1, "best_f1": suave[i_best], "history": hist}


def curva_suavizada(valores, janela):
    """Média móvel centrada; nas bordas usa só os vizinhos disponíveis."""
    v = np.asarray(valores, dtype=float)
    meia = janela // 2
    return [float(np.mean(v[max(0, i - meia): i + meia + 1])) for i in range(len(v))]


def n_parametros(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))
