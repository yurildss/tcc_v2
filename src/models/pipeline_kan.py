# =============================================================================
# kolmo_corrigido.py (moved to src/models/pipeline_kan.py)
# =============================================================================

import os
import numpy as np
import joblib
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import confusion_matrix, classification_report

from concurrent.futures import ProcessPoolExecutor

from src.models.kan_config import build_kan
from src.features.extract import (
    extract_from_file_com_janela,
    record_from_filename,
    extract_features,
    load_signal_with_structure,
    FS,
    IDX_V1,
    N_FEATURES as N_EXTRAIDAS,
)
from src.features.huang import ProjetorHuang, NOMES as NOMES_HUANG

# 63 extraídas do batimento + 3 escores de Huang (N×L, N×R, L×R)
N_FEATURES = N_EXTRAIDAS + 3


N_PROCESSOS = os.cpu_count() or 1


def build_dataset(root_dir, fs=FS):
    """Extrai as features de todos os batimentos de root_dir/<classe>/*.csv.

    Usa todos os núcleos da CPU (ProcessPoolExecutor). A ordem é determinística
    (classes e arquivos ordenados), então o resultado é igual ao sequencial.
    """
    X, y, recs, J = [], [], [], []
    skipped = 0
    erros = []

    with ProcessPoolExecutor(max_workers=N_PROCESSOS) as pool:
        for class_name in sorted(os.listdir(root_dir)):
            class_path = os.path.join(root_dir, class_name)
            if not os.path.isdir(class_path):
                continue
            arquivos = sorted(f for f in os.listdir(class_path) if f.endswith(".csv"))
            tarefas  = [(os.path.join(class_path, f), fs) for f in arquivos]

            loaded = 0
            resultados = pool.map(extract_from_file_com_janela, tarefas, chunksize=64)
            for nome, (feat, erro, jan) in zip(arquivos, resultados):
                if feat is None:
                    skipped += 1
                    if len(erros) < 5:
                        erros.append(erro)
                    continue
                X.append(feat)
                J.append(jan)
                y.append(class_name)
                # paciente de origem; "aug" marca batimentos sintéticos
                recs.append(record_from_filename(nome) + ("_aug" if "_aug_" in nome else ""))
                loaded += 1
            print(f"  {class_name}: {loaded} amostras")

    if skipped > 0:
        print(f"  (ignorados: {skipped} arquivos)")
        for e in erros:
            print(f"    ex.: {e}")

    X = np.array(X, dtype=np.float32)
    # Uma única linha com NaN/inf contamina todos os pesos do KAN no 1º batch.
    # Só as features de V1 podem ser NaN (registro sem V1), e sempre todas juntas.
    assert np.isfinite(X[:, :IDX_V1]).all(), (
        f"{(~np.isfinite(X[:, :IDX_V1])).any(axis=1).sum()} amostras com features não finitas em {root_dir}"
    )
    sem_v1 = ~np.isfinite(X[:, IDX_V1:])
    assert (sem_v1.all(axis=1) == sem_v1.any(axis=1)).all(), "features de V1 parcialmente NaN"
    return X, np.array(y), np.array(recs), np.array(J, dtype=np.float32)


# ---- Registros sem V1 (V2/V4/V5 no canal 1 e toda a SVDB): as features de
#      V1 recebem a mediana do treino, um valor "neutro" (≈ 0 depois do
#      StandardScaler). Sem coluna indicadora de propósito: na prática ela
#      diria "é da SVDB", um atalho de base de dados, não de fisiologia.
#      Os escores de Huang (últimas 3 colunas) usam o canal 1 de qualquer
#      derivação e só faltam na SVDB; recebem a mediana da mesma forma.
def mediana_v1(X_ref):
    return np.nanmedian(X_ref[:, IDX_V1:], axis=0)


def preencher_v1(X, mediana):
    X = X.copy()
    cols = X[:, IDX_V1:]
    falta = ~np.isfinite(cols)
    cols[falta] = np.broadcast_to(mediana, cols.shape)[falta]
    X[:, IDX_V1:] = cols
    return X


def tem_v1(X):
    return np.isfinite(X[:, IDX_V1]).astype(np.int8)


DATASET_ROOT = "data/processed/split"

print("=" * 60)
print("Carregando datasets...")
print("=" * 60)

print("Train (fase 1 — 20 pacientes):")
X_train, y_train, r_train, J_train = build_dataset(os.path.join(DATASET_ROOT, "train"))
print("Train final (fase 2 — 24 pacientes):")
X_full,  y_full,  r_full,  J_full  = build_dataset(os.path.join(DATASET_ROOT, "train_full"))
print("Val:")
X_val,   y_val,   r_val,   J_val   = build_dataset(os.path.join(DATASET_ROOT, "val"))
print("Test:")
X_test,  y_test,  r_test,  J_test  = build_dataset(os.path.join(DATASET_ROOT, "test"))

# ---- Escores de Huang: um projetor por fase, ajustado só nos batimentos
#      ORIGINAIS (sem sintéticos) dos pacientes de treino daquela fase.
def ajustar_huang(J, y, r, nome):
    orig = np.array([not str(x).endswith("_aug") for x in r])
    pac  = np.array([str(x).split("_")[0] for x in r])
    proj = ProjetorHuang().fit(J[orig], y[orig], pac[orig])
    print(f"  projetor de Huang ({nome}): ajustado em N {proj.n_fit['N']}, "
          f"L {proj.n_fit['L']}, R {proj.n_fit['R']} batimentos originais com canal 1")
    return proj

# ---- Escores do TREINO fora da amostra (empilhamento sem vazamento). O
#      projetor é ajustado nos batimentos de treino; se os escores desses
#      mesmos batimentos vierem dele, ficam otimistas (o LDA e o SVM já viram
#      aqueles batimentos) e o classificador aprende limiares que validação e
#      teste, vindos de pacientes que o projetor não viu, não alcançam. Aqui
#      cada paciente de treino recebe o escore de um projetor ajustado SEM
#      ele (grupos de pacientes); os sintéticos vão junto com o paciente de
#      origem. Validação e teste continuam com o projetor de todos os
#      pacientes de treino da fase, que é também o que vai para o ESP32.
N_GRUPOS_HUANG = 5


def escores_fora_da_amostra(J, y, r, proj_todos, nome):
    orig = np.array([not str(x).endswith("_aug") for x in r])
    pac  = np.array([str(x).split("_")[0] for x in r])
    # pacientes de L/R primeiro, um por grupo, para que o complemento de cada
    # grupo ainda tenha L e R; os demais em rodízio
    lr = sorted(set(pac[orig & np.isin(y, ["L", "R"])]))
    resto = sorted(set(pac) - set(lr))
    grupo = {p: i % N_GRUPOS_HUANG for i, p in enumerate(lr + resto)}
    g = np.array([grupo[p] for p in pac])
    out = np.full((len(J), 3), np.nan)
    for k in range(N_GRUPOS_HUANG):
        dentro = g == k
        fora = orig & ~dentro
        if not all(np.any(fora & (y == c) & np.isfinite(J).all(axis=1)) for c in "NLR"):
            print(f"  [aviso] grupo {k}: sem N, L ou R fora dele; usa o projetor de todos")
            out[dentro] = proj_todos.escores(J[dentro])
            continue
        proj_k = ProjetorHuang().fit(J[fora], y[fora], pac[fora])
        out[dentro] = proj_k.escores(J[dentro])
    pac_lr = ", ".join(f"{p}→{grupo[p]}" for p in lr)
    print(f"  {nome}: escores do treino fora da amostra em {N_GRUPOS_HUANG} grupos de pacientes "
          f"(L/R: {pac_lr})")
    return out


def relatar_escores(S_in, S_oof, y_tr, S_te, y_te):
    """Mediana por classe: treino dentro da amostra × fora da amostra × teste."""
    print("  mediana por classe        treino (dentro)        treino (fora)          teste")
    for j, nome_c in enumerate(NOMES_HUANG):
        def med(S, yy):
            return " ".join(f"{c}{np.nanmedian(S[yy == c, j]):+7.2f}" for c in ("N", "L", "R"))
        print(f"  {nome_c:<26}{med(S_in, y_tr)} | {med(S_oof, y_tr)} | {med(S_te, y_te)}")


print("\nEscores de Huang (N×L, N×R, L×R):")
huang_sel  = ajustar_huang(J_train, y_train, r_train, "fase 1, 20 pacientes")
huang_full = ajustar_huang(J_full,  y_full,  r_full,  "fase 2, 24 pacientes")
S_train = escores_fora_da_amostra(J_train, y_train, r_train, huang_sel,  "fase 1")
S_full  = escores_fora_da_amostra(J_full,  y_full,  r_full,  huang_full, "fase 2")
S_test  = huang_full.escores(J_test)
relatar_escores(huang_full.escores(J_full), S_full, y_full, S_test, y_test)
X_val_h1   = np.hstack([X_val, huang_sel.escores(J_val)])      # validação da fase 1
X_train    = np.hstack([X_train, S_train])
X_full     = np.hstack([X_full,  S_full])
X_val      = np.hstack([X_val,   huang_full.escores(J_val)])
X_test     = np.hstack([X_test,  S_test])
print(f"  sem canal 1 (escores = mediana do treino): treino {np.mean(~np.isfinite(X_full[:, -1])):.1%}"
      f" | teste {np.mean(~np.isfinite(X_test[:, -1])):.1%}")
os.makedirs("firmware/generated_headers", exist_ok=True)
np.savez("firmware/generated_headers/huang_proj.npz", W=huang_full.W, b=huang_full.b)

print(f"\nTreino fase 1 : {X_train.shape[0]:>6} amostras | {X_train.shape[1]} features")
print(f"Treino final  : {X_full.shape[0]:>6} amostras")
print(f"Validacao     : {X_val.shape[0]:>6} amostras")
print(f"Teste         : {X_test.shape[0]:>6} amostras")

assert X_train.shape[1] == N_FEATURES, (
    f"Esperado {N_FEATURES} features, obtido {X_train.shape[1]}."
)

v1_train, v1_full, v1_val, v1_test = map(tem_v1, (X_train, X_full, X_val, X_test))
print("\nBatimentos COM V1 (os demais recebem a mediana do treino nas features de V1):")
for nome, ys, v in (("treino fase 1", y_train, v1_train), ("treino final", y_full, v1_full),
                    ("validação", y_val, v1_val), ("teste", y_test, v1_test)):
    por_classe = "  ".join(f"{c} {100 * v[ys == c].mean():.0f}%" for c in sorted(set(ys)))
    print(f"  {nome:<14}: {100 * v.mean():5.1f}% | {por_classe}")

mediana_sel  = mediana_v1(X_train)      # fase 1: só os 20 pacientes de treino
mediana_full = mediana_v1(X_full)       # final : os 24 pacientes
X_train_p1 = preencher_v1(X_train,  mediana_sel)
X_val_p1   = preencher_v1(X_val_h1, mediana_sel)
X_full     = preencher_v1(X_full,  mediana_full)
X_val      = preencher_v1(X_val,   mediana_full)
X_test     = preencher_v1(X_test,  mediana_full)

encoder      = LabelEncoder().fit(sorted(set(y_full) | set(y_test)))
class_names  = list(encoder.classes_)
num_classes  = len(class_names)
enc = encoder.transform

npy_dir = DATASET_ROOT
os.makedirs(npy_dir, exist_ok=True)
salvar = lambda nome, arr: np.save(os.path.join(npy_dir, f"{nome}.npy"), arr)

# ---- Corte das caudas depois do StandardScaler (percentis 0,5 e 99,5 do
#      TREINO de cada fase). A grade das splines do KAN é posta nos quantis do
#      treino, mas sempre vai até o mínimo e o máximo: com grid 5, o último
#      intervalo cobre do percentil 80 ao maior valor. Um valor extremo estica
#      esse intervalo e tudo o que fica na cauda (ex.: os R nos escores de
#      Huang) cai num trecho só, sem resolução. No run c999743 o XGBoost achou
#      57,6% dos R com esses escores e o KAN 7,3%. Árvores não mudam com o
#      corte; no ESP32 são 2 comparações por feature (SCALER_CLIP_* no scaler.h).
#      Run 6987e3b: os escores de Huang NÃO estavam entre as features de cauda
#      longa (as maiores são energias de wavelet e variâncias), L/R não
#      melhoraram e o KAN caiu (71,4 -> 65,4%, com outra configuração
#      escolhida). Por isso fica DESLIGADO por padrão; CORTE_PCT=0.5 liga.
CORTE_PCT = float(os.environ.get("CORTE_PCT", "0"))


def limites_corte(Xs):
    if CORTE_PCT <= 0:
        return None
    return (np.percentile(Xs, CORTE_PCT, axis=0).astype(np.float64),
            np.percentile(Xs, 100 - CORTE_PCT, axis=0).astype(np.float64))


def cortar(Xs, lim):
    return Xs if lim is None else np.clip(Xs, lim[0], lim[1])


def relatar_caudas(Xs):
    """Quanto o valor extremo estica o intervalo da ponta da grade, por feature:
    (max - p99,5) / (p99,5 - p0,5), e o mesmo para o mínimo."""
    from src.export.generate_scaler_h import FEATURE_NAMES
    p_lo, p_hi = np.percentile(Xs, 0.5, axis=0), np.percentile(Xs, 99.5, axis=0)
    miolo = np.maximum(p_hi - p_lo, 1e-9)
    est = np.maximum(Xs.max(0) - p_hi, p_lo - Xs.min(0)) / miolo
    ordem = np.argsort(-est)
    print(f"\nCaudas no treino escalonado (extremo além do percentil 0,5/99,5, em múltiplos "
          f"da faixa central): {int(np.sum(est > 1))} de {len(est)} features passam de 1x")
    for k in ordem[:10]:
        print(f"  [{k:2d}] {FEATURE_NAMES[k]:<44} {est[k]:7.1f}x  (min {Xs[:, k].min():8.1f} | "
              f"p0,5 {p_lo[k]:6.2f} | p99,5 {p_hi[k]:6.2f} | max {Xs[:, k].max():8.1f})")
    print(f"  corte aplicado: {'percentis %.1f e %.1f do treino' % (CORTE_PCT, 100 - CORTE_PCT) if CORTE_PCT > 0 else 'nenhum (CORTE_PCT=0)'}")


# ---- FASE 1 (escolha da configuração): StandardScaler ajustado só nos 20
#      pacientes de treino; a validação é escalonada com ele.
scaler_sel = StandardScaler().fit(X_train_p1)
Xs_train_sel = scaler_sel.transform(X_train_p1)
lim_sel = limites_corte(Xs_train_sel)
salvar("X_train_sel", cortar(Xs_train_sel, lim_sel));                  salvar("y_train_sel", enc(y_train))
salvar("X_val_sel",   cortar(scaler_sel.transform(X_val_p1), lim_sel)); salvar("y_val_sel",   enc(y_val))

# ---- FINAL (treino com 24 pacientes, benchmark, teste e ESP32): scaler
#      ajustado nos 24 pacientes. É este scaler.pkl que vai para o firmware.
scaler = StandardScaler().fit(X_full)
X_train_scaled = scaler.transform(X_full)
relatar_caudas(X_train_scaled)
lim_full = limites_corte(X_train_scaled)
X_train_scaled = cortar(X_train_scaled, lim_full)
X_val_scaled   = cortar(scaler.transform(X_val),  lim_full)
X_test_scaled  = cortar(scaler.transform(X_test), lim_full)
if lim_full is not None:      # vão para o scaler.h junto com média e desvio
    scaler.clip_lo_, scaler.clip_hi_ = lim_full
y_train_enc, y_val_enc, y_test_enc = enc(y_full), enc(y_val), enc(y_test)

os.makedirs("firmware/generated_headers", exist_ok=True)
joblib.dump(scaler,  "firmware/generated_headers/scaler.pkl")
joblib.dump(encoder, "firmware/generated_headers/encoder.pkl")
# valor usado nas features de V1 quando o registro não tem V1 (antes do scaler)
import json
with open("firmware/generated_headers/v1_mediana.json", "w") as f:
    json.dump([float(v) for v in mediana_full], f, indent=1)
print("Scaler (24 pacientes) e encoder salvos em firmware/generated_headers/")

salvar("X_train", X_train_scaled); salvar("y_train", y_train_enc)
salvar("X_val",   X_val_scaled);   salvar("y_val",   y_val_enc)
salvar("X_test",  X_test_scaled);  salvar("y_test",  y_test_enc)
# Paciente de origem de cada linha (para diagnósticos por paciente)
salvar("r_train", r_full); salvar("r_val", r_val); salvar("r_test", r_test)
salvar("r_train_sel", r_train)
# 1 = batimento com V1 real; 0 = features de V1 preenchidas com a mediana
salvar("v1_train", v1_full); salvar("v1_val", v1_val); salvar("v1_test", v1_test)
salvar("v1_train_sel", v1_train)

print(f"\nArrays .npy salvos em {npy_dir}/")
print(f"  fase 1 : X_train_sel {X_train.shape} | X_val_sel {X_val.shape}")
print(f"  final  : X_train {X_train_scaled.shape} | X_val {X_val_scaled.shape} | X_test {X_test_scaled.shape}")

X_train_t = torch.tensor(X_train_scaled, dtype=torch.float32)
X_val_t   = torch.tensor(X_val_scaled,   dtype=torch.float32)
X_test_t  = torch.tensor(X_test_scaled,  dtype=torch.float32)
y_train_t = torch.tensor(y_train_enc,    dtype=torch.long)
y_val_t   = torch.tensor(y_val_enc,      dtype=torch.long)
y_test_t  = torch.tensor(y_test_enc,     dtype=torch.long)
n_features = X_train_t.shape[1]
model = build_kan(n_features, num_classes)
dataset = {'train_input': X_train_t, 'train_label': y_train_t,
           'test_input': X_val_t, 'test_label': y_val_t}

print("\nModelo criado. Execute src/models/train_custom.py para treinar.")
print("Variaveis disponiveis no escopo:")
print("  model, dataset, encoder, scaler, class_names, num_classes")


def avaliar(model, X_t, y_enc, y_labels, split_name="val"):
    model.eval()
    with torch.no_grad():
        y_pred_idx    = torch.argmax(model(X_t), dim=1).numpy()
    y_pred_labels = encoder.inverse_transform(y_pred_idx)

    print(f"\n{'='*60}")
    print(f"AVALIACAO — {split_name.upper()}")
    print(f"{'='*60}")
    print(classification_report(y_labels, y_pred_labels,
                                 target_names=class_names, digits=4))

    cm = confusion_matrix(y_labels, y_pred_labels, labels=class_names)
    plt.figure(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt="d",
                xticklabels=class_names, yticklabels=class_names,
                cmap="Blues")
    plt.xlabel("Predito")
    plt.ylabel("Real")
    plt.title(f"Matriz de Confusao — {split_name.upper()}")
    plt.tight_layout()
    path = f"firmware/generated_headers/confusion_matrix_{split_name}.png"
    plt.savefig(path, dpi=150)
    plt.show()
    print(f"Salvo em {path}")

    return y_pred_labels


def exportar_para_esp32():
    print("\nExportando modelo para C++...")
    best_state = torch.load("firmware/generated_headers/kan_best_state.pt")
    model.load_state_dict(best_state)
    from src.export.export_kan_cpp import export_kan_to_cpp, verify_export
    export_kan_to_cpp(
        model,
        output_path="firmware/generated_headers/kan_model.h",
        class_names=class_names,
        use_progmem=True,
    )
    verify_export(model, X_val_t, y_val_enc, n_samples=200)


def gerar_dataset_h(split="test", samples_per_class=50):
    from src.export.generate_dataset_h import generate_dataset_h

    generate_dataset_h(
        dataset_path=os.path.join(DATASET_ROOT, split),
        scaler=scaler,
        encoder=encoder,
        samples_per_class=samples_per_class,
        output="firmware/generated_headers/dataset.h",
        fs=FS,
    )
