# =============================================================================
# src/data/split.py — Split INTER-PACIENTE (DS1/DS2 de de Chazal + marcapassos)
# =============================================================================
# Ordem do pipeline:  prepare (cut_beats) -> SPLIT -> augment (só treino)
#
# - Cada REGISTRO (paciente) vai inteiro para um único conjunto: treino ou teste.
# - Treino = DS1 (22) + 2 marcapassos | Teste = DS2 (22) + 2 marcapassos.
#   Os marcapassos são divididos 2/2 para que as classes B (paced) e f
#   (fusão paced+normal), que só existem nesses registros, apareçam nos dois lados:
#     104 -> f + B no treino | 107 -> B no treino
#     102 -> f + B no teste  | 217 -> f + B no teste
# - Validação (VAL_MODE):
#     "pacientes"  (padrão) — 4 pacientes INTEIROS do DS1 ficam fora do treino
#                  e servem só para escolher a época/hiperparâmetros. Assim a
#                  validação mede o mesmo que o teste: desempenho em pacientes
#                  que o modelo nunca viu.
#     "batimentos" — modo antigo: 15% dos batimentos originais dos próprios
#                  pacientes de treino (intra-paciente; dava ~99% e não
#                  refletia o teste). Mantido para comparação no TCC.
# - O split roda ANTES do augmentation: nenhum batimento sintético pode
#   derivar de um batimento de teste.
#
# Saída:
#   data/processed/train_orig/<classe>/   -> entrada do augment.py
#   data/processed/split/val/<classe>/
#   data/processed/split/test/<classe>/
# =============================================================================

import os
import re
import shutil
import random
from collections import defaultdict

INPUT_DIR      = "data/processed/cut_beats"
TRAIN_ORIG_DIR = "data/processed/train_orig"
# Treino FINAL (fase 2): treino + validação = os 24 pacientes do DS1 + marcapassos
TRAIN_FULL_ORIG_DIR = "data/processed/train_full_orig"
SPLIT_DIR      = "data/processed/split"

SEED      = 42
VAL_MODE  = os.environ.get("VAL_MODE", "pacientes")   # "pacientes" ou "batimentos"
# SPLIT_MODO (E1 do plano do orientador, branch e1-divisao-batimento):
#   "paciente" (padrão): a divisão DS1/DS2 acima.
#   "batimento": os batimentos dos 48 registros vão para um conjunto só e são
#     sorteados (SEED) para treino e teste, classe por classe, com o MESMO
#     número de batimentos de cada classe que a divisão por paciente põe no
#     treino e no teste. Um mesmo paciente fica nos dois lados. A validação é
#     15% dos batimentos de treino (VAL_RATIO). A SVDB continua só no treino.
#     Serve para medir quanto a divisão por batimento infla os números (H1).
SPLIT_MODO = os.environ.get("SPLIT_MODO", "paciente")
assert SPLIT_MODO in ("paciente", "batimento"), f"SPLIT_MODO inválido: {SPLIT_MODO}"
VAL_RATIO = 0.15   # só no modo "batimentos": fração dos originais de treino por classe

# Pacientes de validação (modo "pacientes"). Escolhidos para ter N, S (A) e V
# sem tirar do treino a única fonte de nenhuma classe: 208 (F), 109/207 (L),
# 118/124 (R), 104/107 (marcapasso) e 209 (maior fonte de A) ficam no treino.
#   201: N, A, V | 220: N, A | 223: N, A, V, F | 106: N, V
RECORDS_VAL = ["201", "220", "223", "106"]

# de Chazal et al. (2004), IEEE TBME 51(7) — protocolo inter-paciente padrão
DS1 = ["101", "106", "108", "109", "112", "114", "115", "116", "118", "119", "122",
       "124", "201", "203", "205", "207", "208", "209", "215", "220", "223", "230"]
DS2 = ["100", "103", "105", "111", "113", "117", "121", "123", "200", "202", "210",
       "212", "213", "214", "219", "221", "222", "228", "231", "232", "233", "234"]
PACED_TRAIN = ["104", "107"]
PACED_TEST  = ["102", "217"]

RECORDS_TRAIN = set(DS1 + PACED_TRAIN)
RECORDS_TEST  = set(DS2 + PACED_TEST)

# Bases extras (EXTRA_DB no ingest.py, ex.: SVDB): os registros vão TODOS para o
# treino (fase 1 e fase 2). Validação e teste continuam só MIT-BIH, então os
# números seguem comparáveis com os experimentos anteriores.
EXTRA_JSON = "data/raw/extra_records.json"


def carregar_extras():
    if not os.path.exists(EXTRA_JSON):
        return set()
    import json
    with open(EXTRA_JSON) as f:
        return {str(r) for recs in json.load(f).values() for r in recs}


RECORDS_EXTRA = carregar_extras()

# Nome gerado pelo prepare.py: <classe>_beat_<N>_<record>_labeled.csv
REC_PAT = re.compile(r"_(\d{3})_labeled\.csv$")


def record_of(fname):
    m = REC_PAT.search(fname)
    if m is None:
        raise ValueError(f"Não foi possível extrair o registro de '{fname}'")
    return m.group(1)


def main():
    assert len(RECORDS_TRAIN) == 24 and len(RECORDS_TEST) == 24
    assert not (RECORDS_TRAIN & RECORDS_TEST), "Registro em treino E teste!"
    assert not (RECORDS_EXTRA & (RECORDS_TRAIN | RECORDS_TEST)), "Registro extra com nome do MIT-BIH!"

    random.seed(SEED)

    for d in [TRAIN_ORIG_DIR, TRAIN_FULL_ORIG_DIR, os.path.join(SPLIT_DIR, "val"), os.path.join(SPLIT_DIR, "test"),
              os.path.join(SPLIT_DIR, "train")]:
        if os.path.exists(d):
            shutil.rmtree(d)   # evita restos do split antigo misturados ao novo

    classes = sorted(c for c in os.listdir(INPUT_DIR)
                     if os.path.isdir(os.path.join(INPUT_DIR, c)))

    recs_vistos = {"train": set(), "val": set(), "test": set()}
    extra_por_classe = defaultdict(int)
    contagem = defaultdict(dict)
    desconhecidos = set()

    for cls in classes:
        files = sorted(f for f in os.listdir(os.path.join(INPUT_DIR, cls)) if f.endswith(".csv"))
        assert not any("_aug_" in f for f in files), \
            f"Aumentados em {INPUT_DIR}/{cls}: o split deve rodar ANTES do augment."

        train_files, test_files, extra_files = [], [], []
        for f in files:
            rec = record_of(f)
            if rec in RECORDS_EXTRA:
                extra_files.append(f)
            elif rec in RECORDS_TRAIN:
                train_files.append(f)
            elif rec in RECORDS_TEST:
                test_files.append(f)
            else:
                desconhecidos.add(rec)

        if SPLIT_MODO == "batimento":
            # Mesmo nº de batimentos por classe no teste que a divisão por
            # paciente, mas sorteados entre os 48 registros.
            n_teste = len(test_files)
            todos = sorted(train_files + test_files)
            random.shuffle(todos)
            test_files, train_files = sorted(todos[:n_teste]), sorted(todos[n_teste:])
            random.shuffle(train_files)
            n_val = round(len(train_files) * VAL_RATIO) if len(train_files) >= 2 else 0
            val_files, train_files = train_files[:n_val], train_files[n_val:]
        elif VAL_MODE == "pacientes":
            # Validação = pacientes inteiros, fora do treino
            val_files   = [f for f in train_files if record_of(f) in RECORDS_VAL]
            train_files = [f for f in train_files if record_of(f) not in RECORDS_VAL]
        else:
            # Modo antigo: hold-out de batimentos dos próprios pacientes de treino
            random.shuffle(train_files)
            n_val = round(len(train_files) * VAL_RATIO) if len(train_files) >= 2 else 0
            val_files, train_files = train_files[:n_val], train_files[n_val:]

        # Extras entram só no treino, depois da escolha da validação
        train_files = train_files + extra_files
        extra_por_classe[cls] = len(extra_files)

        for split, lista, dst_root in [
            ("train", train_files, TRAIN_ORIG_DIR),
            ("val",   val_files,   os.path.join(SPLIT_DIR, "val")),
            ("test",  test_files,  os.path.join(SPLIT_DIR, "test")),
        ]:
            dst = os.path.join(dst_root, cls)
            os.makedirs(dst, exist_ok=True)
            for f in lista:
                shutil.copy2(os.path.join(INPUT_DIR, cls, f), os.path.join(dst, f))
                recs_vistos[split].add(record_of(f))
            contagem[cls][split] = len(lista)

        # Fase 2: originais de treino + validação (24 pacientes), para o retreino final
        dst = os.path.join(TRAIN_FULL_ORIG_DIR, cls)
        os.makedirs(dst, exist_ok=True)
        for f in train_files + val_files:
            shutil.copy2(os.path.join(INPUT_DIR, cls, f), os.path.join(dst, f))

    # ------------------------------------------------------------------ checagens
    assert not desconhecidos, f"Registros fora de DS1/DS2/marcapasso: {sorted(desconhecidos)}"
    assert not (RECORDS_EXTRA & (recs_vistos["val"] | recs_vistos["test"])), "Base extra fora do treino!"
    if SPLIT_MODO == "batimento":
        # Aqui os pacientes ficam nos dois lados de propósito; o que não pode
        # é o mesmo ARQUIVO (batimento) em treino e teste.
        arqs = {s: set() for s in ("train", "val", "test")}
        for cls in classes:
            for s, raiz in (("train", TRAIN_ORIG_DIR), ("val", os.path.join(SPLIT_DIR, "val")),
                            ("test", os.path.join(SPLIT_DIR, "test"))):
                d = os.path.join(raiz, cls)
                if os.path.isdir(d):
                    arqs[s] |= {(cls, f) for f in os.listdir(d)}
        assert not (arqs["train"] & arqs["test"]) and not (arqs["val"] & arqs["test"]), \
            "Mesmo batimento em treino e teste!"
        comuns = (recs_vistos["train"] - RECORDS_EXTRA) & recs_vistos["test"]
        print(f"[SPLIT_MODO=batimento] {len(comuns)} registros do MIT-BIH têm batimentos no treino e no teste")
    else:
        assert not (recs_vistos["train"] & recs_vistos["test"]), "VAZAMENTO treino/teste"
        assert not (recs_vistos["val"] & recs_vistos["test"]),   "VAZAMENTO val/teste"
        assert recs_vistos["val"] <= RECORDS_TRAIN
    if SPLIT_MODO == "paciente" and VAL_MODE == "pacientes":
        assert not (recs_vistos["train"] & recs_vistos["val"]), "VAZAMENTO treino/validação"
        assert recs_vistos["val"] == set(RECORDS_VAL), f"Pacientes de validação: {recs_vistos['val']}"

    faltando = [c for c in classes
                if contagem[c]["train"] - extra_por_classe[c] == 0 or contagem[c]["test"] == 0]

    # ------------------------------------------------------------------ relatório
    print("=" * 60)
    print("Split inter-paciente (DS1/DS2 + marcapassos)" if SPLIT_MODO == "paciente" else
          "Split POR BATIMENTO (E1): mesmos números por classe, pacientes nos dois lados")
    print("=" * 60)
    recs_train_mit = sorted(recs_vistos['train'] - RECORDS_EXTRA)
    print(f"Registros treino ({len(recs_train_mit)}): {recs_train_mit}")
    if RECORDS_EXTRA:
        n_ext = len(recs_vistos['train'] & RECORDS_EXTRA)
        print(f"Registros extras no treino: {n_ext} (base extra, só treino)")
    print(f"Registros val    ({len(recs_vistos['val'])}): {sorted(recs_vistos['val'])}"
          f"  [modo: {VAL_MODE}]")
    print(f"Registros teste  ({len(recs_vistos['test'])}): {sorted(recs_vistos['test'])}")
    print(f"\n{'Classe':<7}{'Train':>9}{'(extra)':>9}{'Val':>8}{'Test':>9}")
    print("-" * 42)
    tot = defaultdict(int)
    for c in classes:
        r = contagem[c]
        print(f"{c:<7}{r['train']:>9,}{extra_por_classe[c]:>9,}{r['val']:>8,}{r['test']:>9,}")
        for k in r:
            tot[k] += r[k]
    print("-" * 42)
    print(f"{'TOTAL':<7}{tot['train']:>9,}{sum(extra_por_classe.values()):>9,}"
          f"{tot['val']:>8,}{tot['test']:>9,}")
    print("\nTreino ainda SEM augmentation — rode src/data/augment.py em seguida.")

    if faltando:
        raise SystemExit(f"\nATENÇÃO: classes ausentes no treino ou no teste: {faltando}")
    print("OK: nenhum registro compartilhado entre treino e teste." if SPLIT_MODO == "paciente" else
          "OK: nenhum batimento compartilhado entre treino e teste (os pacientes são compartilhados, de propósito).")


if __name__ == "__main__":
    main()
