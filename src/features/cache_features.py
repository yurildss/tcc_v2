# =============================================================================
# src/features/cache_features.py — cache das features entre runs do Kaggle
# =============================================================================
# Ingest, prepare, split, augment e extração não mudam na maioria dos runs
# (que mexem no modelo ou no pós-processamento) e são determinísticos: com o
# mesmo código, os mesmos parâmetros e as mesmas versões das bibliotecas,
# produzem exatamente os mesmos arrays. A CHAVE do
# cache é o hash disso tudo; se um run anterior gravou as features com a
# mesma chave, o pipeline lê o arquivo e pula essas etapas. Qualquer mudança
# em um dos arquivos abaixo (ou num parâmetro, ou numa versão) muda a chave e
# a extração roda de novo. Os números do modelo não mudam: os arrays lidos
# são idênticos aos que a extração produziria.
#
# Onde fica o cache:
#   - leitura: CACHE_IN (pasta) ou /kaggle/input/**/feat_<chave>.npz (o CI
#     anexa o dataset privado <usuário>/tcc-v2-cache ao notebook);
#   - escrita: CACHE_OUT (padrão cache_out/), só quando a extração roda; o CI
#     manda o arquivo novo para o dataset depois do run.
#   USAR_CACHE=0 força a extração (o arquivo novo é gravado do mesmo jeito).
#
# Uso pelo run_pipeline.sh:  python3 -m src.features.cache_features
#   imprime a chave e sai com código 0 se o cache existe (e USAR_CACHE != 0).
# =============================================================================
import glob
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from importlib import metadata

import numpy as np

VERSAO_FORMATO = 1

# Todo código que influencia as features. Mudou um deles -> chave nova.
ARQUIVOS_CHAVE = [
    "src/data/ingest.py",
    "src/data/prepare.py",
    "src/data/split.py",
    "src/data/augment.py",
    "src/features/extract.py",
    "src/features/extracao.py",
    "scripts/wrap_ingest.py",
    "scripts/wrap_prepare.py",
    "scripts/wrap_split.py",
    "scripts/wrap_augment.py",
    "requirements.txt",
]
# Parâmetros lidos por essas etapas (AUG_INPUT/AUG_OUTPUT são fixos no
# run_pipeline.sh e mudam entre as duas chamadas do augment de propósito).
ENV_CHAVE = {
    "EXTRA_DB": "", "HARMONIZAR_BANDA": "0", "FRAC_EXTRA": "0.5",
    "SVDB_MAX_N": "500", "VAL_MODE": "pacientes", "SPLIT_MODO": "paciente",
    "RECORD_STATS_FILE": "data/processed/record_stats.json",
    "CANAL1_FILE": "data/processed/canal1_derivacao.json",
}
PACOTES_CHAVE = ["numpy", "scipy", "pandas", "PyWavelets", "wfdb"]

CONJUNTOS = [
    ("train",      "Train (fase 1 — 20 pacientes):"),
    ("train_full", "Train final (fase 2 — 24 pacientes):"),
    ("val",        "Val:"),
    ("test",       "Test:"),
]
RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _sha(caminho):
    with open(caminho, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _versao(pacote):
    try:
        return metadata.version(pacote)
    except metadata.PackageNotFoundError:
        return "ausente"


def descricao_chave():
    return {
        "formato": VERSAO_FORMATO,
        "arquivos": {a: _sha(os.path.join(RAIZ, a)) for a in ARQUIVOS_CHAVE},
        "env": {k: os.environ.get(k, v) for k, v in sorted(ENV_CHAVE.items())},
        "pacotes": {p: _versao(p) for p in PACOTES_CHAVE},
        "python": ".".join(platform.python_version_tuple()[:2]),
    }


def chave():
    d = json.dumps(descricao_chave(), sort_keys=True).encode()
    return hashlib.sha256(d).hexdigest()[:16]


def localizar(ch):
    """Caminho do cache com a chave ch, ou None. Aceita o .npz ou uma pasta com
    os .npy dele (se o Kaggle descompactar o arquivo ao montar o dataset)."""
    if os.environ.get("USAR_CACHE", "1") == "0":
        return None
    nomes = [f"feat_{ch}.npz", f"feat_{ch}"]
    candidatos = []
    if os.environ.get("CACHE_IN"):
        candidatos += [os.path.join(os.environ["CACHE_IN"], n) for n in nomes]
    for n in nomes:
        candidatos += sorted(glob.glob(f"/kaggle/input/**/{n}", recursive=True))
    for c in candidatos:
        if os.path.isfile(c) or os.path.isfile(os.path.join(c, "meta.npy")):
            return c
    return None


class _Pasta:
    """Mesma interface do np.load(.npz) para uma pasta de .npy."""
    def __init__(self, pasta):
        self.pasta = pasta
    def __getitem__(self, k):
        return np.load(os.path.join(self.pasta, f"{k}.npy"), allow_pickle=False)
    def __enter__(self):
        return self
    def __exit__(self, *a):
        return False


def _abrir(caminho):
    return np.load(caminho, allow_pickle=False) if os.path.isfile(caminho) else _Pasta(caminho)


def _git(*args):
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True,
                              cwd=RAIZ, timeout=10).stdout.strip()
    except Exception:
        return ""


def _resumo(y, classes):
    # mesmas linhas da extração, inclusive as classes sem amostras
    for c in classes:
        print(f"  {c}: {int(np.sum(y == c))} amostras")


def carregar_ou_extrair(dataset_root):
    """Devolve {conjunto: (X, y, r, J)} lendo do cache ou extraindo."""
    ch = chave()
    caminho = localizar(ch)
    if caminho:
        t0 = time.time()
        with _abrir(caminho) as z:
            meta = json.loads(str(z["meta"]))
            out = {}
            for nome, titulo in CONJUNTOS:
                X, y, r, J = (z[f"{nome}_{k}"] for k in ("X", "y", "r", "J"))
                print(titulo)
                _resumo(y, meta.get("classes", {}).get(nome) or sorted(set(y)))
                out[nome] = (X, y, r, J)
        print(f"\nFeatures LIDAS DO CACHE (chave {ch}, gravadas em {meta.get('criado') or '?'} "
              f"pelo commit {meta.get('commit') or '?'}) em {time.time() - t0:.0f} s: {caminho}")
        return out

    from src.features.extracao import build_dataset
    out = {}
    for nome, titulo in CONJUNTOS:
        print(titulo)
        out[nome] = build_dataset(os.path.join(dataset_root, nome))

    try:
        _gravar(out, ch, dataset_root)
    except Exception as e:   # sem cache o run continua igual, só não acelera o próximo
        print(f"\nAVISO: não foi possível gravar o cache de features ({e})")
    return out


def _gravar(out, ch, dataset_root):
    destino_dir = os.environ.get("CACHE_OUT", "cache_out")
    os.makedirs(destino_dir, exist_ok=True)
    destino = os.path.join(destino_dir, f"feat_{ch}.npz")
    classes = {nome: sorted(c for c in os.listdir(os.path.join(dataset_root, nome))
                            if os.path.isdir(os.path.join(dataset_root, nome, c)))
               for nome, _ in CONJUNTOS}
    meta = {"chave": ch, "descricao": descricao_chave(), "classes": classes,
            "criado": time.strftime("%Y-%m-%d %H:%M:%S"),
            "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
            "commit": _git("log", "-1", "--format=%h")}
    arrays = {"meta": np.array(json.dumps(meta))}
    for nome, (X, y, r, J) in out.items():
        arrays.update({f"{nome}_X": X, f"{nome}_y": y, f"{nome}_r": r, f"{nome}_J": J})
    t0 = time.time()
    np.savez_compressed(destino, **arrays)
    mb = os.path.getsize(destino) / 2**20
    print(f"\nFeatures gravadas no cache (chave {ch}, {mb:.0f} MB, {time.time() - t0:.0f} s): {destino}")


if __name__ == "__main__":
    ch = chave()
    caminho = localizar(ch)
    print(f"cache de features: chave {ch} -> {caminho or 'não encontrado'}")
    sys.exit(0 if caminho else 1)
