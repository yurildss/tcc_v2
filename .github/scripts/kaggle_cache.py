#!/usr/bin/env python3
"""Guarda no dataset privado do Kaggle as features que o run acabou de extrair.

Uso: python3 kaggle_cache.py <pasta_da_saida_do_kaggle> <usuario/tcc-v2-cache>

O pipeline grava cache_out/feat_<chave>.npz quando precisa extrair as features
(chave = hash do código e dos parâmetros que as geram; ver
src/features/cache_features.py). Este script pega esse arquivo da saída do
notebook, junta com o que já está no dataset e publica uma versão nova. O CI
anexa o dataset aos próximos runs, que leem as features em vez de refazer
ingest, prepare, split, augment e extração.

Ficam as CACHE_MAX_CHAVES (padrão 3) chaves mais recentes, para alternar entre
branches com código de features diferente sem extrair de novo a cada push.
Sem arquivo novo (o run usou o cache ou parou antes da extração) não faz nada.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile

saida, ds = sys.argv[1], sys.argv[2]
MAX_CHAVES = int(os.environ.get("CACHE_MAX_CHAVES", "3"))
PASTA = "cache_ds"


def rodar(*args):
    print("$", " ".join(args), flush=True)
    subprocess.run(args, check=True)


def valido(caminho):
    """O .npz é um zip: confere CRC de tudo e a presença dos arrays."""
    try:
        with zipfile.ZipFile(caminho) as z:
            nomes = set(z.namelist())
            ruim = z.testzip()
    except (zipfile.BadZipFile, OSError) as e:
        print(f"::warning::{caminho} ilegível: {e}")
        return False
    faltam = {"meta.npy", "train_X.npy", "train_full_X.npy", "val_X.npy", "test_X.npy"} - nomes
    if ruim or faltam:
        print(f"::warning::{caminho} incompleto (corrompido: {ruim}, faltam: {sorted(faltam)})")
        return False
    return True


novos = sorted(glob.glob(os.path.join(saida, "**", "cache_out", "feat_*.npz"), recursive=True))
novos = [f for f in novos if valido(f)]
if not novos:
    print("Nenhuma feature nova para o cache (o run usou o cache ou parou antes da extração).")
    sys.exit(0)

shutil.rmtree(PASTA, ignore_errors=True)
os.makedirs(PASTA)
existe = subprocess.run(["kaggle", "datasets", "status", ds],
                        capture_output=True, text=True).returncode == 0
if existe:
    rodar("kaggle", "datasets", "download", "-d", ds, "-p", PASTA, "--unzip", "-q")

idx_path = os.path.join(PASTA, "index.json")
index = json.load(open(idx_path)) if os.path.exists(idx_path) else {}
for f in glob.glob(os.path.join(PASTA, "feat_*.npz")):
    index.setdefault(os.path.basename(f), {"adicionado": "?"})

agora = time.strftime("%Y-%m-%d %H:%M:%S")
origem = f"{os.environ.get('GITHUB_REF_NAME', '?')}@{os.environ.get('GITHUB_SHA', '?')[:7]}"
for f in novos:
    nome = os.path.basename(f)
    shutil.move(f, os.path.join(PASTA, nome))
    index[nome] = {"adicionado": agora, "origem": origem}
    print(f"Novo no cache: {nome} ({os.path.getsize(os.path.join(PASTA, nome)) / 2**20:.0f} MB)")

# Mantém as mais recentes ("?" = sem data, vai primeiro para a fila de saída)
ordem = sorted(index, key=lambda n: index[n]["adicionado"], reverse=True)
for nome in ordem[MAX_CHAVES:]:
    print(f"Saindo do cache: {nome}")
    index.pop(nome)
    try:
        os.remove(os.path.join(PASTA, nome))
    except FileNotFoundError:
        pass

json.dump(index, open(idx_path, "w"), indent=2)
json.dump({"title": ds.split("/")[1], "id": ds, "licenses": [{"name": "CC0-1.0"}]},
          open(os.path.join(PASTA, "dataset-metadata.json"), "w"), indent=2)

msg = f"features de {origem}"
if existe:
    rodar("kaggle", "datasets", "version", "-p", PASTA, "-m", msg, "-d", "-q")
else:
    rodar("kaggle", "datasets", "create", "-p", PASTA, "-q")
print(f"Cache atualizado: https://www.kaggle.com/datasets/{ds} ({len(index)} chave(s))")
