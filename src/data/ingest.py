#!/usr/bin/env python3
import os
from pathlib import Path

import json
from math import gcd

import numpy as np
import pandas as pd
import wfdb

# Bases extras usadas SÓ NO TREINO (branch svdb-treino). Vazio = só MIT-BIH.
#   EXTRA_DB=svdb  -> MIT-BIH Supraventricular Arrhythmia Database (78 registros,
#                     128 Hz, rica em batimentos supraventriculares)
EXTRA_DB   = {b.strip() for b in os.environ.get("EXTRA_DB", "").lower().split(",") if b.strip()}
FS_ALVO    = 360                      # frequência do MIT-BIH e do firmware
EXTRA_JSON = "data/raw/extra_records.json"


def download_mitbih(target_folder="data/raw/mitbih"):
    os.makedirs(target_folder, exist_ok=True)
    if any(f.endswith(".dat") for f in os.listdir(target_folder)):
        print(f"Dados já presentes em {target_folder}. Pulando download.")
        return target_folder

    database = "mitdb"
    wfdb.dl_database(database, dl_dir=target_folder)
    print("Download concluído!")
    return target_folder


def annotate_records(data_folder="data/raw/mitbih", output_folder="data/raw/mit-bih-arrhythmia-database-1.0.0"):
    os.makedirs(output_folder, exist_ok=True)
    records = [os.path.splitext(f)[0] for f in os.listdir(data_folder) if f.endswith(".dat")]
    records = sorted(set(records))
    derivacoes = {}

    for rec_name in records:
        print(f"Processando registro {rec_name}...")
        record = wfdb.rdrecord(os.path.join(data_folder, rec_name))
        signal = record.p_signal
        derivacoes[rec_name] = list(record.sig_name)
        annotation = wfdb.rdann(os.path.join(data_folder, rec_name), 'atr')

        df = pd.DataFrame(signal, columns=[f"channel_{i}" for i in range(signal.shape[1])])
        df["sample #"] = range(len(df))
        df["type"] = "NC"

        for s, t in zip(annotation.sample, annotation.symbol):
            if s < len(df):
                df.loc[s, "type"] = t

        output_csv = os.path.join(output_folder, f"{rec_name}_labeled.csv")
        df.to_csv(output_csv, index=False)
        print(f"{rec_name}_labeled.csv criado!")

    registrar_derivacoes(derivacoes)
    return output_folder


# Pacientes com bloqueio de ramo (L e R) no split DS1/DS2; ver contexto L/R.
REGISTROS_LR = ["109", "207", "111", "214", "118", "124", "212", "231", "232"]
LEADS_JSON   = "data/raw/record_leads.json"


def registrar_derivacoes(derivacoes, output_json=LEADS_JSON):
    """Grava e imprime qual derivação é cada canal (record.sig_name).

    O CSV guarda os canais como channel_0/channel_1, sem o nome da derivação.
    Em alguns registros o canal 0 não é MLII, e o canal 1 nem sempre é V1.
    """
    os.makedirs(os.path.dirname(output_json) or ".", exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(derivacoes, f, indent=1, sort_keys=True)

    print("\n=== DERIVAÇÕES POR REGISTRO (channel_0, channel_1) ===")
    combos = {}
    for rec, nomes in sorted(derivacoes.items()):
        combos.setdefault(tuple(nomes), []).append(rec)
    for nomes, recs in sorted(combos.items(), key=lambda kv: -len(kv[1])):
        print(f"  {' / '.join(nomes):<12} {len(recs):2d} registros: {' '.join(recs)}")
    fora = [r for r, n in sorted(derivacoes.items()) if not n or n[0] != "MLII"]
    print(f"  channel_0 diferente de MLII: {' '.join(fora) if fora else 'nenhum'}")
    print("  Pacientes de L e R:")
    for rec in REGISTROS_LR:
        if rec in derivacoes:
            print(f"    {rec}: {' / '.join(derivacoes[rec])}")
    print(f"  Salvo em {output_json}\n")


def concat_records(csv_folder="data/raw/mit-bih-arrhythmia-database-1.0.0", output_csv="data/raw/mitbih_all_records.csv"):
    csv_files = sorted([os.path.join(csv_folder, f) for f in os.listdir(csv_folder) if f.endswith(".csv")])
    print(f"Concatenando {len(csv_files)} arquivos CSV...")

    df_list = []
    for file in csv_files:
        temp_df = pd.read_csv(file)
        record_name = os.path.splitext(os.path.basename(file))[0]
        temp_df["record"] = record_name
        df_list.append(temp_df)

    df_all = pd.concat(df_list, ignore_index=True)
    df_all.to_csv(output_csv, index=False)
    print(f"Arquivo único gerado: {output_csv}")
    return output_csv


def renumerate_samples(csv_path="data/raw/mitbih_all_records.csv", output_csv="data/raw/mitbih_all_records_renumerada.csv"):
    df = pd.read_csv(csv_path)
    df["sample #"] = range(len(df))
    df.to_csv(output_csv, index=False)
    print(f"Arquivo renumerado salvo em: {output_csv}")
    return output_csv


def filter_relevant(csv_path="data/raw/mitbih_all_records.csv", output_csv="data/raw/batimentos_filtrados.csv"):
    df = pd.read_csv(csv_path)
    tipos_relevantes = ["N", "L", "R", "V", "A", "F", "S", "Q", "/", "f", "NC"]
    df_filtrado = df[df["type"].isin(tipos_relevantes)]
    df_filtrado.to_csv(output_csv, index=False)
    print(f"Arquivo filtrado gerado: {output_csv}")
    return output_csv


# A SVDB só tem rótulos no estilo AAMI: todo batimento supraventricular é 'S',
# sem subtipo. No nosso esquema de 8 classes a classe supraventricular é 'A'.
# N, V e F têm o mesmo significado nas duas bases. Os demais símbolos de
# batimento (Q etc.) ficam como estão: servem de pico vizinho, mas não são
# classe-alvo no prepare.py.
SVDB_MAPA = {"S": "A"}


def _interpola_nan(x):
    """p_signal tem NaN onde a amostra digital é inválida: interpola linearmente."""
    ruim = ~np.isfinite(x)
    if ruim.any() and (~ruim).any():
        idx = np.arange(len(x))
        x = x.copy()
        x[ruim] = np.interp(idx[ruim], idx[~ruim], x[~ruim])
    return x


def ingest_svdb(target_folder="data/raw/svdb", output_csv="data/raw/svdb_all_records.csv"):
    """Baixa a SVDB, reamostra para 360 Hz e grava um CSV no mesmo formato do
    MIT-BIH (channel_0, sample #, type, record). Usa só o 1º canal (ECG1)."""
    from scipy.signal import resample_poly

    os.makedirs(target_folder, exist_ok=True)
    if not any(f.endswith(".dat") for f in os.listdir(target_folder)):
        wfdb.dl_database("svdb", dl_dir=target_folder)
        print("Download da SVDB concluído!")

    records = sorted({os.path.splitext(f)[0] for f in os.listdir(target_folder) if f.endswith(".dat")})
    contagem_orig, contagem_map = {}, {}
    if os.path.exists(output_csv):
        os.remove(output_csv)

    for i, rec in enumerate(records):
        caminho = os.path.join(target_folder, rec)
        record  = wfdb.rdrecord(caminho, channels=[0])
        ann     = wfdb.rdann(caminho, "atr")
        fs      = int(round(record.fs))
        g       = gcd(FS_ALVO, fs)
        up, down = FS_ALVO // g, fs // g          # 128 Hz -> 360 Hz: 45/16

        sig = _interpola_nan(record.p_signal[:, 0].astype(np.float64))
        if not np.isfinite(sig).all():
            print(f"  {rec}: canal 0 sem amostras válidas — ignorado")
            continue
        # resample_poly é polifásico e não desloca o sinal no tempo, então a
        # amostra s a 128 Hz corresponde à amostra s*45/16 a 360 Hz.
        sig360 = resample_poly(sig, up, down)

        tipos = np.full(len(sig360), "NC", dtype=object)
        pos   = np.rint(np.asarray(ann.sample) * up / down).astype(np.int64)
        for p, sym in zip(pos, ann.symbol):
            contagem_orig[sym] = contagem_orig.get(sym, 0) + 1
            if 0 <= p < len(tipos):
                novo = SVDB_MAPA.get(sym, sym)
                tipos[p] = novo
                contagem_map[novo] = contagem_map.get(novo, 0) + 1

        pd.DataFrame({
            "channel_0": sig360,
            "sample #":  np.arange(len(sig360)),
            "type":      tipos,
            "record":    f"{rec}_labeled",
        }).to_csv(output_csv, mode="a", header=(i == 0), index=False, float_format="%.6g")
        if (i + 1) % 10 == 0 or i == len(records) - 1:
            print(f"  [{i+1:2d}/{len(records)}] SVDB {rec} ({record.sig_name[0]}, {fs} Hz -> {FS_ALVO} Hz)")

    print("\nSVDB — anotações originais:", dict(sorted(contagem_orig.items(), key=lambda kv: -kv[1])))
    print("SVDB — após mapear S->A     :", dict(sorted(contagem_map.items(), key=lambda kv: -kv[1])))
    return output_csv, records


def salvar_extras(extras):
    os.makedirs(os.path.dirname(EXTRA_JSON), exist_ok=True)
    with open(EXTRA_JSON, "w") as f:
        json.dump(extras, f, indent=1)
    print(f"Registros extras (só treino) salvos em {EXTRA_JSON}: "
          + ", ".join(f"{k}={len(v)}" for k, v in extras.items()))


def main():
    download_folder = download_mitbih()
    annotate_folder = annotate_records(download_folder)
    concat_csv = concat_records(annotate_folder)
    renumerate_samples(concat_csv)
    filter_relevant(concat_csv)

    extras = {}
    if "svdb" in EXTRA_DB:
        if os.path.exists(EXTRA_JSON) and os.path.exists("data/raw/svdb_all_records.csv"):
            with open(EXTRA_JSON) as f:
                extras = json.load(f)
            print("SVDB já preparada. Pulando.")
        else:
            _, recs = ingest_svdb()
            extras["svdb"] = recs
    desconhecidas = EXTRA_DB - {"svdb"}
    if desconhecidas:
        raise SystemExit(f"EXTRA_DB desconhecida(s): {sorted(desconhecidas)}")
    salvar_extras(extras)   # sempre grava (vazio = só MIT-BIH) para não sobrar lista antiga


if __name__ == "__main__":
    main()
