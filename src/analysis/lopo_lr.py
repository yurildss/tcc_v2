# =============================================================================
# src/analysis/lopo_lr.py — L e R generalizam para um paciente novo? (sem teste)
# =============================================================================
# Hipótese da revisão do código: quase todas as features são RELATIVAS ao
# próprio paciente (RR / rr_ref, amplitudes / amp_ref, FFT e wavelet do sinal
# dividido por amp_ref, RR local...). Num paciente com bloqueio de ramo, o
# batimento "típico" É o bloqueio, então essas features fazem o L/R parecer um
# N comum. O mesmo padrão aparece no log: falham justamente as classes que
# dominam o próprio paciente (L, R, B, e o S do 232); as ectópicas isoladas (V,
# o S dos outros pacientes, F do 213) funcionam.
#
# Teste, só com os pacientes de TREINO (o teste DS2 não é usado):
#   deixa um paciente de L/R de fora (109, 207, 118, 124), treina um XGBoost
#   com todo o resto (inclusive SVDB e os sintéticos dos outros pacientes) e
#   mede quanto do L/R desse paciente ele reconhece. Três conjuntos de features:
#     todas       — as do pipeline (66, ou 63 com USAR_HUANG=0)
#     absolutas   — só as que não dependem das referências do paciente
#                   (larguras em s, RR em s, razões e formas sem escala, V1 sem
#                   amplitude)
#     relativas   — só as normalizadas pelo paciente
#   Se "absolutas" reconhecer bem mais L/R que "todas", a normalização por
#   paciente (e as features relativas) é o que está escondendo L e R.
#
# Uso: python3 -m src.analysis.lopo_lr   (depois de src/models/pipeline_kan.py)
# =============================================================================
import os

import joblib
import numpy as np
from xgboost import XGBClassifier

SPLIT_DIR   = "data/processed/split"
HEADERS_DIR = "firmware/generated_headers"

# Índices (ver FEATURE_NAMES em src/export/generate_scaler_h.py)
RELATIVAS = [0, 1,                     # RR / rr_ref
             5, 6, 7, 8, 9, 10,        # amplitudes / amp_ref
             15, 16, 17, 20, 21, 22,   # pré/pós-QRS em mV / amp_ref
             25, 26, 27, 28, 29, 30,   # áreas e variâncias / amp_ref
             31, 32, 33, 34,           # FFT do sinal / amp_ref
             35, 36, 37, 38, 39,       # wavelet do sinal / amp_ref
             41, 42,                   # onda P relativa a amp_ref
             46, 47, 48,               # RR / RR local, RR local / RR médio
             52, 53, 54, 57,           # V1 / amp_ref_1
             63, 64, 65]               # escores de Huang (só com USAR_HUANG=1)


def conjuntos(n_total):
    """66 features com os escores de Huang, 63 sem (USAR_HUANG=0)."""
    assert n_total in (63, 66), f"esperado 63 ou 66 features, veio {n_total}"
    rel = [i for i in RELATIVAS if i < n_total]
    absol = [i for i in range(n_total) if i not in rel]
    return {"todas": list(range(n_total)), "absolutas": absol, "relativas": rel}

# paciente deixado de fora -> classes dele que interessam
DOBRAS = {"109": ["L"], "207": ["L", "R"], "118": ["R"], "124": ["R"]}


def main():
    classes = np.array(joblib.load(os.path.join(HEADERS_DIR, "encoder.pkl")).classes_).astype(str)
    X = np.load(os.path.join(SPLIT_DIR, "X_train.npy"))
    y = np.load(os.path.join(SPLIT_DIR, "y_train.npy"))
    r = np.load(os.path.join(SPLIT_DIR, "r_train.npy"))
    pac = np.array([str(s).split("_")[0] for s in r])     # sintético conta como o paciente de origem
    orig = np.array([not str(s).endswith("_aug") for s in r])
    CONJUNTOS = conjuntos(X.shape[1])

    print("=" * 92)
    print("LEAVE-ONE-PATIENT-OUT nos pacientes de TREINO com L/R (XGBoost; o teste não é usado)")
    print(f"{X.shape[1]} features | absolutas: {len(CONJUNTOS['absolutas'])} | "
          f"relativas ao paciente: {len(CONJUNTOS['relativas'])}")
    print("=" * 92)
    print(f"{'fora':<6}{'classe':<7}{'n':>6}  " + "".join(f"{k:>12}" for k in CONJUNTOS)
          + "   para onde vão (todas | absolutas)")
    resumo = {k: [] for k in CONJUNTOS}
    for fora, alvos in DOBRAS.items():
        tr = pac != fora
        preds = {}
        for nome, cols in CONJUNTOS.items():
            m = XGBClassifier(n_estimators=100, max_depth=5, tree_method="hist",
                              random_state=0, n_jobs=os.cpu_count() or 1)
            # XGBoost exige rótulos 0..k-1 contíguos no treino
            presentes = np.unique(y[tr])
            mapa = {c: i for i, c in enumerate(presentes)}
            m.fit(X[tr][:, cols], np.array([mapa[c] for c in y[tr]]))
            sel = (pac == fora) & orig
            preds[nome] = presentes[m.predict(X[sel][:, cols])]
        y_fora = y[(pac == fora) & orig]
        for alvo in alvos:
            k = int(np.where(classes == alvo)[0][0])
            s = y_fora == k
            if s.sum() == 0:
                continue
            linha = f"{fora:<6}{alvo:<7}{s.sum():>6}  "
            for nome in CONJUNTOS:
                rec = 100 * np.mean(preds[nome][s] == k)
                resumo[nome].append(rec)
                linha += f"{rec:>11.1f}%"
            destinos = []
            for nome in ("todas", "absolutas"):
                vals, cont = np.unique(preds[nome][s], return_counts=True)
                top = sorted(zip(cont, vals), reverse=True)[:3]
                destinos.append(" ".join(f"{classes[v]}:{100 * c / s.sum():.0f}%" for c, v in top))
            print(linha + "   " + " | ".join(destinos))
    print("-" * 92)
    print(f"{'média':<19}" + "".join(f"{np.mean(v):>11.1f}%" for v in resumo.values()))
    print("Leitura: 'absolutas' bem acima de 'todas' => as features relativas ao paciente")
    print("escondem L/R; as três baixas => falta informação (ou poucos pacientes).")


if __name__ == "__main__":
    main()
