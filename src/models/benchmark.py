# =============================================================================
# benchmark.py
# =============================================================================
# Compara KAN, CNN1D, LSTM, XGBoost e Random Forest no mesmo dataset.
# Avalia Acurácia, F1-Score, Recall por classe, Tamanho (KB) e Latência (ms).
# =============================================================================

import os
import time
import yaml
import warnings
import numpy as np
from src.analysis.aami import (avaliar_aami, relatorio_aami,
                               analise_por_paciente, relatorio_por_paciente)
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score, recall_score
from xgboost import XGBClassifier

# Tenta importar KAN da biblioteca pykan
try:
    from kan import KAN
    HAS_KAN = True
except ImportError:
    HAS_KAN = False

# =============================================================================
# 1. CONFIGURAÇÕES E DIREÇÃO DE PASTAS
# =============================================================================
CONFIG_PATH = "config.yaml"
if os.path.exists(CONFIG_PATH):
    with open(CONFIG_PATH, "r") as f:
        config = yaml.safe_load(f)
    SPLIT_DIR = config.get('data', {}).get('processed', {}).get('split', 'data/processed/split')
    OUTPUT_DIR = "benchmark_resultados"
    KAN_STATE_PATH = config.get('models', {}).get('kan_state', 'firmware/generated_headers/kan_best_state.pt')
else:
    SPLIT_DIR = "data/processed/split"
    OUTPUT_DIR = "benchmark_resultados"
    KAN_STATE_PATH = "firmware/generated_headers/kan_best_state.pt"

os.makedirs(OUTPUT_DIR, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 65)
print(f"Benchmark de Modelos ECG — TinyML (Device: {device})")
print("=" * 65)

# =============================================================================
# 2. DEFINIÇÃO DAS ARQUITETURAS DE DEEP LEARNING (PyTorch)
# =============================================================================

class CNN1D(nn.Module):
    def __init__(self, num_classes, input_length):
        super(CNN1D, self).__init__()
        self.conv1 = nn.Conv1d(1, 16, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(16)
        self.pool1 = nn.MaxPool1d(2)
        
        self.conv2 = nn.Conv1d(16, 32, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(32)
        self.pool2 = nn.MaxPool1d(2)
        
        final_len = input_length // 4
        self.fc1 = nn.Linear(32 * max(1, final_len), 64)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

class SimpleLSTM(nn.Module):
    def __init__(self, num_classes, input_length, hidden_size=64, num_layers=1):
        super(SimpleLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden_size, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(-1)
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.fc(out)
        return out

# =============================================================================
# 3. FUNÇÃO DE TREINO DEEP LEARNING
# =============================================================================

def train_pytorch_model(model, X_train, y_train, X_val, y_val, model_name, epochs=30, batch_size=64):
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    train_data = torch.utils.data.TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, shuffle=True)
    
    val_x_t = torch.tensor(X_val, dtype=torch.float32).to(device)
    val_y_t = torch.tensor(y_val, dtype=torch.long).to(device)
    
    print(f"\n[{model_name}] A treinar...")
    best_loss = float('inf')
    best_state = None
    
    t0 = time.time()
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        model.eval()
        with torch.no_grad():
            vloss_total = 0
            n_batches_val = 0
            for i in range(0, len(val_x_t), batch_size):
                vxb = val_x_t[i:i+batch_size].to(device)
                vyb = val_y_t[i:i+batch_size].to(device)
                vloss_total += criterion(model(vxb), vyb).item()
                n_batches_val += 1
            vloss = vloss_total / n_batches_val
            if vloss < best_loss:
                best_loss = vloss
                # state_dict() devolve referências aos pesos, que continuam
                # mudando nas épocas seguintes: sem a cópia, "best" era a última época
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                
        if (epoch+1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:02d}/{epochs} | Train Loss: {total_loss/len(train_loader):.4f} | Val Loss: {vloss:.4f}")
            
    t_train = time.time() - t0
    
    if best_state is not None:
        model.load_state_dict(best_state)
    
    save_path = os.path.join(OUTPUT_DIR, f"{model_name.lower()}.pt")
    torch.save(model.state_dict(), save_path)
    return model, t_train, save_path

def inferencia_batches(model, X, batch_size=128):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            batch = torch.tensor(X[i:i+batch_size], dtype=torch.float32).to(device)
            preds.append(torch.argmax(model(batch), dim=1).cpu())
    return torch.cat(preds).numpy()

# =============================================================================
# 4. EXECUÇÃO PRINCIPAL
# =============================================================================

def main():
    print("A carregar matrizes de dados pré-processadas...")
    X_train_path = os.path.join(SPLIT_DIR, "X_train.npy")
    y_train_path = os.path.join(SPLIT_DIR, "y_train.npy")
    X_val_path   = os.path.join(SPLIT_DIR, "X_val.npy")
    y_val_path   = os.path.join(SPLIT_DIR, "y_val.npy")
    X_test_path  = os.path.join(SPLIT_DIR, "X_test.npy")
    y_test_path  = os.path.join(SPLIT_DIR, "y_test.npy")

    if not os.path.exists(X_train_path):
        print(f"ERRO: Ficheiros não encontrados em '{SPLIT_DIR}'. Executa a etapa de split/pipeline primeiro.")
        return

    X_train = np.load(X_train_path)
    y_train = np.load(y_train_path)
    X_val   = np.load(X_val_path)
    y_val   = np.load(y_val_path)
    X_test  = np.load(X_test_path)
    y_test  = np.load(y_test_path)

    class_names = ['A', 'B', 'F', 'L', 'N', 'R', 'V', 'f']
    num_classes = len(np.unique(y_train))
    input_length = X_train.shape[1]

    # Paciente de cada batimento do teste (para o protocolo AAMI sem marcapasso)
    r_test_path = os.path.join(SPLIT_DIR, "r_test.npy")
    r_test = np.load(r_test_path) if os.path.exists(r_test_path) else None
    if r_test is None:
        print("AVISO: r_test.npy não encontrado — AAMI só no protocolo com todos os registros.")

    results = {}
    results_aami = {}
    results_sem202 = {}
    results_pac = {}
    linhas_pac_csv = []

    def registrar_modelo(nome, y_true, y_pred, t_inf_total, file_path):
        acc = accuracy_score(y_true, y_pred) * 100
        f1 = f1_score(y_true, y_pred, average='macro') * 100
        rec_cls = recall_score(y_true, y_pred, average=None) * 100
        inf_ms = (t_inf_total / len(y_true)) * 1000
        tam_kb = os.path.getsize(file_path) / 1024.0 if (file_path and os.path.exists(file_path)) else 0.0

        results[nome] = {
            'acc': acc,
            'f1': f1,
            'recall_cls': rec_cls,
            'inf_ms': inf_ms,
            'tam_kb': tam_kb
        }

        # Relatório de Classificação e Matriz de Confusão
        rep = classification_report(y_true, y_pred, target_names=class_names, digits=4)
        with open(os.path.join(OUTPUT_DIR, f"{nome}_report.txt"), "w") as f:
            f.write(rep)
            f.write(f"\nInferencia: {inf_ms:.4f} ms/amostra | Tamanho: {tam_kb:.2f} KB\n")

        # Também no log: é o resultado inter-paciente (pacientes nunca vistos no treino)
        print(f"\n{'-' * 65}\n{nome} — CONJUNTO DE TESTE (inter-paciente, {len(y_true)} batimentos)\n{'-' * 65}")
        print(rep)
        print(f"Inferência: {inf_ms:.4f} ms/amostra | Tamanho: {tam_kb:.2f} KB")

        # Para onde vão L e R (e quem é confundido com eles): matriz 8 classes
        cm8 = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
        print("\nMatriz de confusão 8 classes (linhas = verdadeiro, colunas = previsto):")
        print("      " + "".join(f"{c:>7}" for c in class_names))
        for i, c in enumerate(class_names):
            print(f"  {c:<4}" + "".join(f"{v:>7}" for v in cm8[i]))

        # Avaliação no padrão AAMI (previsões das 8 classes reagrupadas)
        nomes = np.array(class_names)
        res_aami = avaliar_aami(nomes[np.asarray(y_true)], nomes[np.asarray(y_pred)], r_test)
        results_aami[nome] = res_aami

        # E4 (plano do orientador): os registros 201 (treino, DS1) e 202
        # (teste, DS2) são do mesmo paciente. Mesmas previsões, sem o 202.
        if r_test is not None:
            fora = np.array([str(x).split("_")[0] != "202" for x in r_test])
            yt, yp = np.asarray(y_true)[fora], np.asarray(y_pred)[fora]
            results_sem202[nome] = {
                "aami": avaliar_aami(nomes[yt], nomes[yp], np.asarray(r_test)[fora]),
                "acc8": accuracy_score(yt, yp) * 100,
                "f1_8": f1_score(yt, yp, average='macro') * 100,
                "n": int(fora.sum()), "n_202": int((~fora).sum())}

        # Por paciente: separa o paciente dominante de cada classe (ex.: 232 em S)
        if r_test is not None:
            linhas_pac, resumo_pac, alarmes_pac = analise_por_paciente(
                nomes[np.asarray(y_true)], nomes[np.asarray(y_pred)], r_test)
            results_pac[nome] = resumo_pac
            for ln in linhas_pac:
                linhas_pac_csv.append({'modelo': nome, **ln})
            rel_pac = relatorio_por_paciente(nome, linhas_pac, resumo_pac, alarmes_pac)
            with open(os.path.join(OUTPUT_DIR, f"{nome}_aami_por_paciente.txt"), "w") as f:
                f.write(rel_pac)
            print("\n" + rel_pac)
        rel_aami = relatorio_aami(nome, res_aami)
        with open(os.path.join(OUTPUT_DIR, f"{nome}_aami_report.txt"), "w") as f:
            f.write(rel_aami)
        print("\n" + rel_aami)

        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(7,5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
        plt.title(f'Matriz de Confusão - {nome}')
        plt.ylabel('Classe Verdadeira')
        plt.xlabel('Classe Prevista')
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, f"{nome}_confusion.png"))
        plt.close()

    # --- 4.1 Avaliar KAN (se os pesos salvos existirem) ---
    if HAS_KAN and os.path.exists(KAN_STATE_PATH):
        print("\n[KAN] A carregar modelo treinado...")
        try:
            # Modo rápido (model.speed()): mede a inferência do modelo em si,
            # sem o custo extra do ramo simbólico e do salvamento de ativações
            from src.models.kan_config import build_kan
            kan_model = build_kan(input_length, num_classes)
            kan_model = kan_model.to(device)
            kan_model.load_state_dict(torch.load(KAN_STATE_PATH, map_location=device))
            kan_model.eval()

            X_test_t = torch.tensor(X_test, dtype=torch.float32).to(device)
            t0 = time.time()
            with torch.no_grad():
                out_kan = kan_model(X_test_t)
                preds_kan = torch.argmax(out_kan, dim=1).cpu().numpy()
            t_inf_kan = time.time() - t0

            registrar_modelo("KAN", y_test, preds_kan, t_inf_kan, KAN_STATE_PATH)
            print("✅ KAN avaliada com sucesso.")

            # O mesmo KAN com os logits de S (A) e F deslocados por b_S e b_F,
            # escolhidos na fase 1 (validação cruzada: src/models/cv_kan.py; ou
            # só b_F na validação antiga: selecao_kan.py). O teste não entra na
            # escolha; o modelo exportado continua sem o ajuste.
            from src.models.kan_config import carregar_config
            _cfg = carregar_config()
            b_S = float(_cfg.get("ajuste_logit_S", 0.0))
            b_F = float(_cfg.get("ajuste_logit_F", 0.0))
            if b_S != 0.0 or b_F != 0.0:
                out_aj = out_kan.clone()
                out_aj[:, class_names.index("A")] += b_S
                out_aj[:, class_names.index("F")] += b_F
                preds_aj = torch.argmax(out_aj, dim=1).cpu().numpy()
                print(f"\n[KAN aj] mesmo KAN com os logits de S {b_S:+.1f} e de F {b_F:+.1f} "
                      f"(escolhidos na fase 1, sem o teste)")
                registrar_modelo("KAN aj", y_test, preds_aj, t_inf_kan, KAN_STATE_PATH)
            else:
                print("\n[KAN aj] a fase 1 não adotou ajuste dos logits de S e F")
        except Exception as e:
            print(f"⚠️ Não foi possível avaliar a KAN: {e}")
    else:
        print("\n⚠️ Ficheiro de pesos da KAN não encontrado ou pykan ausente. A saltar KAN...")

    # --- 4.2 XGBoost ---
    print("\n[XGBoost] A treinar...")
    xgb_path = os.path.join(OUTPUT_DIR, "xgboost.pkl")
    xgb = XGBClassifier(n_estimators=100, max_depth=5, tree_method='hist', device='cuda' if torch.cuda.is_available() else 'cpu')
    xgb.fit(X_train, y_train)
    joblib.dump(xgb, xgb_path)

    t0 = time.time()
    preds_xgb = xgb.predict(X_test)
    t_inf_xgb = time.time() - t0
    registrar_modelo("XGBoost", y_test, preds_xgb, t_inf_xgb, xgb_path)

    # --- 4.3 Random Forest ---
    print("\n[RandomForest] A treinar...")
    rf_path = os.path.join(OUTPUT_DIR, "random_forest.pkl")
    rf = RandomForestClassifier(n_estimators=100, max_depth=10, n_jobs=-1, random_state=42)
    rf.fit(X_train, y_train)
    joblib.dump(rf, rf_path)

    t0 = time.time()
    preds_rf = rf.predict(X_test)
    t_inf_rf = time.time() - t0
    registrar_modelo("RandomForest", y_test, preds_rf, t_inf_rf, rf_path)

    # CNN1D e LSTM são a parte lenta do benchmark e só servem de referência
    # na comparação final (não entram nas decisões de ajuste). BENCH_DL=1
    # (runs finais: "[final]" na mensagem do commit) treina os dois; com 0 a
    # comparação fica com KAN, XGBoost e Random Forest. Os modelos que rodam
    # dão os mesmos números nos dois casos (CNN1D e LSTM vêm depois deles).
    if os.environ.get("BENCH_DL", "1") == "1":
        # --- 4.4 CNN1D ---
        cnn = CNN1D(num_classes, input_length)
        cnn, _, cnn_path = train_pytorch_model(cnn, X_train, y_train, X_val, y_val, "CNN1D")
    
        t0 = time.time()
        cnn.eval()
        with torch.no_grad():
            preds_cnn = inferencia_batches(cnn, X_test)
        t_inf_cnn = time.time() - t0
        registrar_modelo("CNN1D", y_test, preds_cnn, t_inf_cnn, cnn_path)

        # --- 4.5 LSTM ---
        lstm = SimpleLSTM(num_classes, input_length)
        lstm, _, lstm_path = train_pytorch_model(lstm, X_train, y_train, X_val, y_val, "LSTM")

        t0 = time.time()
        lstm.eval()
        with torch.no_grad():
            preds_lstm = inferencia_batches(lstm, X_test)
        t_inf_lstm = time.time() - t0
        registrar_modelo("LSTM", y_test, preds_lstm, t_inf_lstm, lstm_path)

    else:
        print("\n[CNN1D/LSTM] pulados (BENCH_DL=0); rodam nos runs finais.")

    # =============================================================================
    # 5. GERAÇÃO DOS PAINÉIS COMPARATIVOS (IDÊNTICO AO TEU CÓDIGO ORIGINAL)
    # =============================================================================
    print("\n[Gráficos] A gerar painéis comparativos finais...")
    modelos = list(results.keys())
    cores = sns.color_palette("Set2", len(modelos))

    # --- 5.1 Painel Principal: Acurácia, F1-Score e Tamanho vs Inferência ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for ax, metric_key, title in zip(
        axes[:2],
        ['acc', 'f1'],
        ['Acuracia (%)', 'F1-Score Macro (%)']
    ):
        vals = [results[m][metric_key] for m in modelos]
        bars = ax.bar(modelos, vals, color=cores)
        ax.set_title(title)
        ax.set_ylim(0, 105)
        ax.grid(axis='y', alpha=0.3)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, v + 0.5, f"{v:.1f}%", ha='center', va='bottom', fontsize=9)

    ax_scatter = axes[2]
    for nome, cor in zip(modelos, cores):
        r = results[nome]
        ax_scatter.scatter(r['tam_kb'], r['inf_ms'], s=200, color=cor, label=nome, zorder=3)
        ax_scatter.annotate(nome, (r['tam_kb'], r['inf_ms']), textcoords="offset points", xytext=(6,4), fontsize=9)
    
    ax_scatter.set_title("Tamanho vs Inferência (TinyML)")
    ax_scatter.set_xlabel("Tamanho (KB)")
    ax_scatter.set_ylabel("Latência (ms/amostra)")
    ax_scatter.legend()
    ax_scatter.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "comparacao_final.png"), dpi=130)
    plt.close()

    # --- 5.2 Gráfico de Recall por Classe ---
    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(class_names))
    width = 0.8 / len(modelos)

    for i, (nome, cor) in enumerate(zip(modelos, cores)):
        recalls = results[nome]['recall_cls']
        ax.bar(x + i*width, recalls, width, label=nome, color=cor)

    ax.set_title("Recall por Classe de Arritmia (%)")
    ax.set_xticks(x + width * (len(modelos)-1) / 2)
    ax.set_xticklabels(class_names)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Recall (%)")
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "comparacao_recall.png"), dpi=130)
    plt.close()

    # Tabela Sumário em CSV
    df_summary = pd.DataFrame(results).T.drop(columns=['recall_cls'])
    df_summary.to_csv(os.path.join(OUTPUT_DIR, "comparacao_final.csv"))

    # Tabela comparativa no log: recall por classe, macro-F1 e acurácia no TESTE
    print(f"\n{'=' * 65}\nCOMPARAÇÃO NO TESTE INTER-PACIENTE — recall por classe (%)\n{'=' * 65}")
    print(f"{'Modelo':<13}" + "".join(f"{c:>7}" for c in class_names) + f"{'F1-mac':>8}{'Acc':>7}")
    for nome, r in results.items():
        print(f"{nome:<13}" + "".join(f"{v:>7.1f}" for v in r['recall_cls'])
              + f"{r['f1']:>8.1f}{r['acc']:>7.1f}")

    # Tabelas AAMI comparativas (log + CSV para as tabelas do TCC)
    linhas_csv = []
    for chave, titulo, cls in [('sem_marcapasso', 'AAMI SEM MARCAPASSO (protocolo principal)', ['N', 'S', 'V', 'F']),
                               ('todos', 'AAMI COM TODOS OS REGISTROS (5 classes)', ['N', 'S', 'V', 'F', 'Q'])]:
        if not all(chave in r for r in results_aami.values()):
            continue
        print(f"\n{'=' * 78}\nCOMPARAÇÃO NO TESTE — {titulo}\n{'=' * 78}")
        print(f"{'Modelo':<13}{'Acc':>6}{'F1-mac':>8}" + "".join(f"{'Se ' + c:>7}{'+P ' + c:>7}" for c in cls))
        for nome, res in results_aami.items():
            r = res[chave]
            print(f"{nome:<13}{r['acc']:>6.1f}{r['macro_f1']:>8.1f}"
                  + "".join(f"{r['classes'][c]['Se']:>7.1f}{r['classes'][c]['+P']:>7.1f}" for c in cls))
            linha = {'protocolo': chave, 'modelo': nome, 'acuracia': r['acc'], 'macro_f1': r['macro_f1']}
            for c in cls:
                for k in ('Se', '+P', 'FPR', 'F1'):
                    linha[f"{k}_{c}"] = r['classes'][c][k]
            linhas_csv.append(linha)
    if linhas_csv:
        pd.DataFrame(linhas_csv).round(2).to_csv(os.path.join(OUTPUT_DIR, "comparacao_aami.csv"), index=False)

    # Tabela por paciente: Se de cada classe no paciente dominante vs. nos demais
    if results_pac:
        print(f"\n{'=' * 78}\nCOMPARAÇÃO NO TESTE — AAMI POR PACIENTE (sem marcapasso)\n{'=' * 78}")
        linhas_res = []
        for c in ('S', 'V', 'F'):
            exemplo = next((r[c] for r in results_pac.values() if c in r), None)
            if exemplo is None:
                continue
            print(f"\nClasse {c}: paciente dominante {exemplo['dominante']} com "
                  f"{exemplo['n_dominante']} de {exemplo['n_total']} batimentos "
                  f"({exemplo['pct_dominante']:.0f}%)")
            print(f"  {'Modelo':<13}{'Se total':>10}{'Se ' + exemplo['dominante']:>10}"
                  f"{'Se demais':>11}{'+P demais':>11}")
            for nome, res in results_pac.items():
                r = res[c]
                print(f"  {nome:<13}{r['Se_total']:>10.1f}{r['Se_dominante']:>10.1f}"
                      f"{r['Se_outros']:>11.1f}{r['+P_outros']:>11.1f}")
                linhas_res.append({'modelo': nome, 'classe': c, **r})
        pd.DataFrame(linhas_res).round(2).to_csv(os.path.join(OUTPUT_DIR, "aami_dominante_vs_demais.csv"), index=False)
        pd.DataFrame(linhas_pac_csv).round(2).to_csv(os.path.join(OUTPUT_DIR, "aami_por_paciente.csv"), index=False)

    # E4: com e sem o registro 202 (mesmo paciente do 201, que está no treino)
    if results_sem202:
        n202 = next(iter(results_sem202.values()))["n_202"]
        print(f"\n{'=' * 104}\nE4 — TESTE COM E SEM O REGISTRO 202 ({n202} batimentos; 201 e 202 são do mesmo "
              f"paciente)\n{'=' * 104}")
        print(f"{'Modelo':<13}{'conjunto':<10}{'Acc':>6}{'F1-mac':>8}"
              + "".join(f"{'Se ' + c:>7}{'+P ' + c:>7}" for c in ('S', 'V', 'F'))
              + f"{'F1 todos':>10}{'Acc 8':>7}{'F1 8':>7}")
        linhas_e4 = []
        for nome, res in results_aami.items():
            if nome not in results_sem202:
                continue
            s202 = results_sem202[nome]
            for rot, aami, a8, f8 in (
                    ("com 202", res, results[nome]['acc'], results[nome]['f1']),
                    ("sem 202", s202["aami"], s202["acc8"], s202["f1_8"])):
                r, t = aami.get('sem_marcapasso'), aami['todos']
                if r is None:
                    continue
                print(f"{nome:<13}{rot:<10}{r['acc']:>6.1f}{r['macro_f1']:>8.1f}"
                      + "".join(f"{r['classes'][c]['Se']:>7.1f}{r['classes'][c]['+P']:>7.1f}" for c in ('S', 'V', 'F'))
                      + f"{t['macro_f1']:>10.1f}{a8:>7.1f}{f8:>7.1f}")
                linha = {'modelo': nome, 'conjunto': rot, 'acc_aami_sem_mp': r['acc'],
                         'macro_f1_aami_sem_mp': r['macro_f1'], 'macro_f1_aami_todos': t['macro_f1'],
                         'acc_8': a8, 'macro_f1_8': f8}
                for c in ('N', 'S', 'V', 'F'):
                    for k in ('Se', '+P', 'F1'):
                        linha[f"{k}_{c}"] = r['classes'][c][k]
                linhas_e4.append(linha)
        pd.DataFrame(linhas_e4).round(2).to_csv(os.path.join(OUTPUT_DIR, "e4_com_e_sem_202.csv"), index=False)
        print("(AAMI sem marcapasso, exceto 'F1 todos' = AAMI com todos os registros; 'Acc 8' e 'F1 8' = 8 classes)")

    print(f"\n✅ Benchmark concluído com sucesso! Resultados salvos na pasta '{OUTPUT_DIR}/'.")

if __name__ == "__main__":
    main()
