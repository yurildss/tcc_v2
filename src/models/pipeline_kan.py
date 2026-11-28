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
    extract_from_file,
    record_from_filename,
    extract_features,
    load_signal_with_structure,
    FS,
)

N_FEATURES = 46


N_PROCESSOS = os.cpu_count() or 1


def build_dataset(root_dir, fs=FS):
    """Extrai as features de todos os batimentos de root_dir/<classe>/*.csv.

    Usa todos os núcleos da CPU (ProcessPoolExecutor). A ordem é determinística
    (classes e arquivos ordenados), então o resultado é igual ao sequencial.
    """
    X, y, recs = [], [], []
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
            resultados = pool.map(extract_from_file, tarefas, chunksize=64)
            for nome, (feat, erro) in zip(arquivos, resultados):
                if feat is None:
                    skipped += 1
                    if len(erros) < 5:
                        erros.append(erro)
                    continue
                X.append(feat)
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
    # Uma única linha com NaN/inf contamina todos os pesos do KAN no 1º batch
    assert np.isfinite(X).all(), (
        f"{(~np.isfinite(X)).any(axis=1).sum()} amostras com features não finitas em {root_dir}"
    )
    return X, np.array(y), np.array(recs)


DATASET_ROOT = "data/processed/split"

print("=" * 60)
print("Carregando datasets...")
print("=" * 60)

print("Train (fase 1 — 20 pacientes):")
X_train, y_train, r_train = build_dataset(os.path.join(DATASET_ROOT, "train"))
print("Train final (fase 2 — 24 pacientes):")
X_full,  y_full,  r_full  = build_dataset(os.path.join(DATASET_ROOT, "train_full"))
print("Val:")
X_val,   y_val,   r_val   = build_dataset(os.path.join(DATASET_ROOT, "val"))
print("Test:")
X_test,  y_test,  r_test  = build_dataset(os.path.join(DATASET_ROOT, "test"))

print(f"\nTreino fase 1 : {X_train.shape[0]:>6} amostras | {X_train.shape[1]} features")
print(f"Treino final  : {X_full.shape[0]:>6} amostras")
print(f"Validacao     : {X_val.shape[0]:>6} amostras")
print(f"Teste         : {X_test.shape[0]:>6} amostras")

assert X_train.shape[1] == N_FEATURES, (
    f"Esperado {N_FEATURES} features, obtido {X_train.shape[1]}."
)

encoder      = LabelEncoder().fit(sorted(set(y_full) | set(y_test)))
class_names  = list(encoder.classes_)
num_classes  = len(class_names)
enc = encoder.transform

npy_dir = DATASET_ROOT
os.makedirs(npy_dir, exist_ok=True)
salvar = lambda nome, arr: np.save(os.path.join(npy_dir, f"{nome}.npy"), arr)

# ---- FASE 1 (escolha da configuração): StandardScaler ajustado só nos 20
#      pacientes de treino; a validação é escalonada com ele.
scaler_sel = StandardScaler().fit(X_train)
salvar("X_train_sel", scaler_sel.transform(X_train)); salvar("y_train_sel", enc(y_train))
salvar("X_val_sel",   scaler_sel.transform(X_val));   salvar("y_val_sel",   enc(y_val))

# ---- FINAL (treino com 24 pacientes, benchmark, teste e ESP32): scaler
#      ajustado nos 24 pacientes. É este scaler.pkl que vai para o firmware.
scaler = StandardScaler().fit(X_full)
X_train_scaled = scaler.transform(X_full)
X_val_scaled   = scaler.transform(X_val)
X_test_scaled  = scaler.transform(X_test)
y_train_enc, y_val_enc, y_test_enc = enc(y_full), enc(y_val), enc(y_test)

os.makedirs("firmware/generated_headers", exist_ok=True)
joblib.dump(scaler,  "firmware/generated_headers/scaler.pkl")
joblib.dump(encoder, "firmware/generated_headers/encoder.pkl")
print("Scaler (24 pacientes) e encoder salvos em firmware/generated_headers/")

salvar("X_train", X_train_scaled); salvar("y_train", y_train_enc)
salvar("X_val",   X_val_scaled);   salvar("y_val",   y_val_enc)
salvar("X_test",  X_test_scaled);  salvar("y_test",  y_test_enc)
# Paciente de origem de cada linha (para diagnósticos por paciente)
salvar("r_train", r_full); salvar("r_val", r_val); salvar("r_test", r_test)
salvar("r_train_sel", r_train)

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
